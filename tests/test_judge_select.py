"""Judge selection (anveshan.eval.judge_select): sentence labels, sampler, overlap rule, items,
blinding, report guard and metrics. No test calls a model API."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from anveshan.config import ROOT, load_settings
from anveshan.eval.judge_label_page import render_page
from anveshan.eval.judge_select import (
    agreement,
    build_items,
    cohen_kappa,
    confusion,
    exclusion_reason,
    labels_complete,
    overlapping_windows,
    sample_events,
)

TAGS = ("qwen3vl8b-fp8", "gemini-3.8-flash")
MODEL_WORDS = ("qwen", "gemini", "google", *TAGS)


def js(**kw):
    base = {"n_total": 10, "n_crime": 6, "n_normal": 4, "min_per_category": 2, "max_per_video": 3,
            "min_short": 2, "short_s": 2.0}
    return SimpleNamespace(**{**base, **kw})


def cand_rows(spec):
    """spec: list of (video, category, label, duration[, excluded])."""
    rows, idx = [], {}
    for v, cat, label, dur, *ex in spec:
        i = idx[v] = idx.get(v, -1) + 1
        rows.append({"event_id": f"{v}#{i}", "video_id": v, "event_idx": i, "category": cat, "label": label,
                     "start": 10.0 * i, "end": 10.0 * i + dur, "duration": dur, "sentence": f"s {v} {i}",
                     "excluded": ex[0] if ex else None})
    return pl.DataFrame(rows)


def default_spec():
    spec = []
    for c in ("Arson", "Robbery", "Vandalism"):
        for v in (1, 2):
            spec += [(f"{c}{v}", c, "crime", 5.0)] * 2 + [(f"{c}{v}", c, "other", 1.0)] * 2
    for v in range(4):
        spec += [(f"Normal{v}", "Normal", None, 1.5 if v == 0 else 6.0)] * 3
    return spec


# ---------------------------------------------------------------- Step 1a file (real data)


def test_sentence_labels_file_covers_every_dev_crime_sentence():
    s = load_settings()
    js_ = s.eval.judge_select
    if not js_.annotations.exists() or not js_.sentence_labels.exists():
        pytest.skip("UCA dev annotations or sentence labels not present")
    uca = json.loads(js_.annotations.read_text())
    cats = {Path(v["video"]).stem: v["category"]
            for v in json.loads((ROOT / "eval/videos_v1.json").read_text())["videos"]}
    df = pl.read_csv(js_.sentence_labels)
    keys = list(zip(df["video_id"], df["event_idx"]))
    assert len(keys) == len(set(keys)), "a sentence is labelled twice"
    expected = {(v, i) for v in uca if cats[v] != "Normal" for i in range(len(uca[v]["sentences"]))}
    assert set(keys) == expected
    assert set(df["label"]) <= {"crime", "other"}
    assert not any(cats[v] == "Normal" for v in df["video_id"])


# ---------------------------------------------------------------- overlap rule and exclusions


W = [{"window_idx": i, "start": 6.0 * i, "end": 6.0 * i + 8, "status": "ok"} for i in range(5)]


def test_overlap_rule_long_event_needs_one_second():
    # [13.5, 20]: w1 [6,14] overlaps 0.5 s (no), w2 [12,20] 6.5 s, w3 [18,26] 2 s
    assert [w["window_idx"] for w in overlapping_windows(W, 13.5, 20.0, 1.0)] == [2, 3]


def test_overlap_rule_short_event_must_be_fully_inside():
    # 0.4 s event [13.8, 14.2]: w1 [6,14] covers 0.2 s (no), w2 [12,20] covers it all
    assert [w["window_idx"] for w in overlapping_windows(W, 13.8, 14.2, 1.0)] == [2]
    # 0.5 s event exactly at a boundary is inside both overlapping windows
    assert [w["window_idx"] for w in overlapping_windows(W, 12.5, 13.0, 1.0)] == [1, 2]


def test_exclusion_reasons():
    ok, bad = {"status": "ok"}, {"status": "failed"}
    assert exclusion_reason({"a": [], "b": []}) == "no_window"
    assert exclusion_reason({"a": [bad, bad], "b": [ok]}) == "all_windows_failed"
    assert exclusion_reason({"a": [bad, ok], "b": [ok]}) is None


# ---------------------------------------------------------------- sampler


def test_sampler_deterministic_and_composition():
    cand = cand_rows(default_spec())
    a, notes = sample_events(cand, js(min_short=0), 7)
    b, _ = sample_events(cand, js(min_short=0), 7)
    assert [r["event_id"] for r in a] == [r["event_id"] for r in b]
    assert len(a) == 10
    crime = [r for r in a if r["category"] != "Normal"]
    assert len(crime) == 6 and all(r["label"] == "crime" for r in crime)
    assert all(sum(r["category"] == c for r in crime) >= 2 for c in ("Arson", "Robbery", "Vandalism"))
    per_video = pl.DataFrame(a)["video_id"].value_counts()
    assert per_video["count"].max() <= 3
    assert len({r["video_id"] for r in a if r["category"] == "Normal"}) == 4  # spread over normal videos
    assert notes["short_swaps"] == 0


def test_sampler_never_picks_other_or_excluded():
    spec = default_spec() + [("Arson1", "Arson", "crime", 1.0, "all_windows_failed")]
    a, _ = sample_events(cand_rows(spec), js(n_crime=12, n_normal=0, n_total=12, min_short=0), 1)
    assert all(r["label"] == "crime" and r["excluded"] is None for r in a)


def test_sampler_shortfall_fills_with_normal():
    # 3 crime events in one video, cap 2 -> 2 usable crime; normal fills up to n_total
    spec = [("Robbery1", "Robbery", "crime", 5.0)] * 3 + [(f"Normal{v}", "Normal", None, 6.0) for v in range(8)]
    _a, notes = sample_events(cand_rows(spec), js(n_total=6, n_crime=4, n_normal=2, max_per_video=2, min_short=0), 3)
    assert notes["crime_taken"] == 2 and notes["normal_taken"] == 4
    assert notes["crime_shortfall_filled_with_normal"] == 2


def test_sampler_stops_when_total_impossible():
    spec = [("Robbery1", "Robbery", "crime", 5.0)] * 2 + [("Normal0", "Normal", None, 6.0)]
    with pytest.raises(SystemExit):
        sample_events(cand_rows(spec), js(min_short=0), 3)


def test_sampler_short_swap():
    spec = [("Arson1", "Arson", "crime", 5.0)] * 2 + [("Arson2", "Arson", "crime", 1.0)] * 2 \
        + [("Normal0", "Normal", None, 6.0)] * 2
    _, notes = sample_events(cand_rows(spec), js(n_total=4, n_crime=2, n_normal=2, max_per_video=2, min_short=2), 5)
    assert notes["short_events"] == 2


# ---------------------------------------------------------------- items and blinding


def caps_for(sample):
    ev = {"who": "a man", "action": "walks", "objects": [], "where": "street", "phase": "early"}
    caps = {}
    for t in TAGS:
        caps[t] = {}
        for r in sample:
            caps[t][r["video_id"]] = [{"window_idx": i, "start": 6.0 * i, "end": 6.0 * i + 8, "status": "ok",
                                       "scene": f"scene {t[:3]}", "events": [ev]} for i in range(8)]
    return caps


def test_items_two_per_event_shuffled_and_blinded():
    sample, _ = sample_events(cand_rows(default_spec()), js(), 7)
    caps = caps_for(sample)
    for t in TAGS:  # make the scene line non-identifying for this test
        for ws in caps[t].values():
            for w in ws:
                w["scene"] = "a street"
    items, key = build_items(sample, caps, 1.0, 7)
    assert len(items) == 2 * len(sample) and len({i["item_id"] for i in items}) == len(items)
    per_event = pl.DataFrame(key).group_by("event_id").agg(pl.col("model_tag").sort())
    assert per_event.height == len(sample)
    assert all(tags == sorted(TAGS) for tags in per_event["model_tag"].to_list())
    blob = json.dumps(items).lower()
    assert not any(w in blob for w in MODEL_WORDS)
    page = render_page([{"id": i["item_id"], "sentence": i["sentence"], "time": "", "video": i["video_id"],
                         "clip": None, "offset": 0, "evdur": 1, "clip_span": "", "captions": i["captions"]}
                        for i in items], 1, guide='"Described" means ...').lower()
    assert not any(w in page for w in MODEL_WORDS)
    # interleaved: not all of one model first
    first_half = {k["model_tag"] for k in key[: len(key) // 2]}
    assert first_half == set(TAGS)


def test_real_items_and_label_page_are_blinded():
    s = load_settings()
    items_p = ROOT / "eval/judge/items_v1.jsonl"
    if not items_p.exists():
        pytest.skip("items_v1.jsonl not built")
    items = [json.loads(x) for x in items_p.read_text().splitlines() if x]
    assert len(items) == 80
    assert pl.DataFrame(items)["event_id"].value_counts()["count"].unique().to_list() == [2]
    assert not any(w in items_p.read_text().lower() for w in MODEL_WORDS)
    page = s.paths.runs / "judge_select" / "label.html"
    if page.exists():
        assert not any(w in page.read_text().lower() for w in MODEL_WORDS)


# ---------------------------------------------------------------- report guard and metrics


def write_labels(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "label", "note"])
        w.writerows(rows)


def test_report_guard(tmp_path):
    p = tmp_path / "labels_v1.csv"
    ids = ["a", "b", "c"]
    assert not labels_complete(p, ids)[0]  # no file
    write_labels(p, [("a", "described", ""), ("b", "", ""), ("c", "unsure", "")])
    assert not labels_complete(p, ids)[0]  # b unlabelled
    write_labels(p, [("a", "described", ""), ("b", "maybe", ""), ("c", "unsure", "")])
    assert not labels_complete(p, ids)[0]  # invalid label
    write_labels(p, [("a", "described", ""), ("b", "not_described", "x"), ("c", "unsure", "")])
    assert labels_complete(p, ids) == (True, "ok")  # Unsure counts as a label


def test_report_command_refuses_without_labels(monkeypatch, tmp_path):
    from anveshan.eval import judge_select as m

    monkeypatch.setattr(m, "EVAL_DIR", tmp_path)
    (tmp_path / "items_v1.jsonl").write_text(json.dumps({"item_id": "a"}) + "\n")
    s = load_settings()
    assert m.cmd_report(s, SimpleNamespace(run=None, labels=None)) == 2


def test_metrics_hand_worked():
    H = [True, True, True, False, False, True, False, True]
    J = [True, False, True, True, False, True, False, True]
    assert agreement(H, J) == (6, 8)
    assert confusion(H, J) == {"both_yes": 4, "both_no": 2, "lenient": 1, "strict": 1}
    # p_o = 0.75; p_h = 5/8, p_j = 5/8; p_e = 25/64 + 9/64 = 34/64; kappa = (48/64 - 34/64) / (30/64) = 14/30
    assert cohen_kappa(H, J) == pytest.approx(14 / 30)


def test_kappa_always_yes_is_zero_despite_high_agreement():
    H = [True] * 9 + [False]
    J = [True] * 10
    assert agreement(H, J) == (9, 10)
    assert cohen_kappa(H, J) == pytest.approx(0.0)


def test_kappa_undefined_and_perfect():
    assert cohen_kappa([True, True], [True, True]) is None  # chance explains everything
    assert cohen_kappa([True, False], [True, False]) == pytest.approx(1.0)
    assert cohen_kappa([], []) is None


# ---------------------------------------------------------------- blind re-label


def relabel_case():
    ids = [f"i{k}" for k in range(10)]
    human = {i: "described" for i in ids} | {"i8": "not_described", "i9": "unsure"}
    haiku = {i: True for i in ids} | {"i8": False, "i1": False}   # disagrees on i1
    sonnet = {i: True for i in ids} | {"i8": False, "i2": None}   # failed on i2
    return ids, human, {"haiku": haiku, "sonnet": sonnet}


def test_relabel_selection_disputed_controls_and_order():
    from anveshan.eval.judge_select import select_relabel

    ids, human, judged = relabel_case()
    disputed, controls, order = select_relabel(ids, human, judged, 1.0, seed=7)
    assert sorted(disputed) == ["i1", "i2", "i9"]  # disagreement, failed answer, v1 unsure
    assert len(controls) == 3 and not set(controls) & set(disputed)
    # controls are items where every judge agreed with v1
    assert all(all(j[c] == (human[c] == "described") for j in judged.values()) for c in controls)
    assert sorted(order) == sorted(disputed + controls)
    assert select_relabel(ids, human, judged, 1.0, seed=7) == (disputed, controls, order)  # deterministic
    assert len(select_relabel(ids, human, judged, 10.0, seed=7)[1]) == 7  # capped at the agreed items


def test_relabel_stats():
    from anveshan.eval.judge_select import relabel_stats

    rows = [
        {"group": "disputed", "v1_label": "described", "blind_label": "not_described", "final_label": "not_described"},
        {"group": "disputed", "v1_label": "described", "blind_label": "described", "final_label": "not_described"},
        {"group": "control", "v1_label": "described", "blind_label": "described", "final_label": "described"},
        {"group": "kept", "v1_label": "described", "blind_label": "", "final_label": ""},
    ]
    st = relabel_stats(rows)
    assert st["disputed"] == {"n": 2, "blind_vs_v1": 1, "final_vs_blind": 1, "final_vs_v1": 2}
    assert st["control"] == {"n": 1, "blind_vs_v1": 0, "final_vs_blind": 0, "final_vs_v1": 0}


def test_relabel_page_embeds_data_and_rule():
    from anveshan.eval.judge_relabel_page import RULE, render_relabel_page

    items = [{"id": "a1", "sentence": "s </script>", "captions": "c", "group": "disputed", "v1_label": "described",
              "v1_note": "", "judges": [{"label": "haiku-5.5", "described": False, "matched_event": None, "reason": "r"}]}]
    page = render_relabel_page(items, [{"id": "b2", "v1_label": "unsure", "v1_note": ""}], 2)
    assert "labels_v2.csv" in page and "</script>\"" not in page and "/*DATA*/" not in page
    assert RULE.split(":")[0].split("=")[0].strip() in page
