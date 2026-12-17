"""Stage 3b, Part A: an anomaly/normal label for every dev UCA sentence.

    uv run python -m anveshan.eval.anomaly_labels page    # draft labels + verification page (run folder)
    uv run python -m anveshan.eval.anomaly_labels reanswer  # page with the items the user changed in v<N-1>
    uv run python -m anveshan.eval.anomaly_labels merge   # merge the user's answers -> eval/uca_dev_anomaly_labels_v<N>.json

Where the labels come from:
- Normal-category videos: every sentence is `normal` automatically (source `auto_normal`).
- Anomaly videos: the Stage 3a labels (eval/judge/sentence_labels_v1.csv; crime = anomaly,
  other = normal). Claude Code reread them in-session (no API call) and added `uncertain` flags in
  eval/anomaly/uncertain_v1.csv without changing any 3a label: where the sentence alone doesn't
  settle it, or where Claude would have disagreed with 3a.
- The user verifies every `anomaly`, every `uncertain` and a seeded random sample of `normal`
  labels from anomaly videos on a static page (blind: the page doesn't show the draft label), and
  their answers win. `Unsure` answers become `normal` with `user_unsure: true`, so a sensitivity
  check can drop them.
- v2: v1 mixed two definitions (the user's 20 changes, all normal -> anomaly, included lead-up and
  aftermath). The user chose the act-only rule and re-answered those 20 items on a `reanswer` page
  (ACT_ONLY_RULE). `answers` files are applied in order, so the re-answers override v1's.

Definition (same as 3a): `anomaly` = the sentence describes the abnormal act itself (any of the 13
categories). Lead-up, aftermath and bystander actions are `normal`. Text only: "a man walks to the
counter" is `normal` even if a robbery follows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import logging
import random
import sys
from pathlib import Path

from anveshan.config import ROOT, CaptionMetricsSettings, Settings, load_settings
from anveshan.eval.uca import load_uca
from anveshan.ingest.runlog import git_info, run_folder, start_run, write_json_atomic
from anveshan.ingest.videos import load_videos

log = logging.getLogger("anveshan.anomaly_labels")
NORMAL = "Normal"
ANSWERS = ("anomaly", "normal", "unsure")
DEFINITION = ("Anomaly = the sentence describes the abnormal act itself (abuse, arrest, arson, assault, "
              "burglary, explosion, fighting, road accident, robbery, shooting, shoplifting, stealing, "
              "vandalism). Lead-up, aftermath and bystander actions are Normal. Judge the sentence text "
              "only: 'a man walks to the counter' is Normal even if a robbery follows.")
ACT_ONLY_RULE = ("Act only. Lead-up is Normal (approaching, going upstairs, preparing, casing a car). Aftermath "
                 "is Normal (a fire that keeps burning, people leaving, the getaway, someone led away after the "
                 "arrest). Anomaly only if this sentence itself describes the abnormal act: hitting, grabbing and "
                 "handcuffing, setting the fire, prying the door, taking the goods, the crash itself.")


def event_id(video_id: str, event_idx: int) -> str:
    return f"{video_id}#{event_idx}"


def labels_path(c: CaptionMetricsSettings, version: int | None = None) -> Path:
    return ROOT / "eval" / f"uca_dev_anomaly_labels_v{version or c.labels_version}.json"


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- draft


def read_3a_labels(path: Path) -> dict[str, str]:
    """{event_id: anomaly|normal} from the 3a crime/other file."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["label"] not in ("crime", "other"):
                raise ValueError(f"{path}: label must be crime/other, got {r['label']!r}")
            out[event_id(r["video_id"], int(r["event_idx"]))] = "anomaly" if r["label"] == "crime" else "normal"
    return out


def read_flags(path: Path) -> dict[str, str]:
    """{event_id: note} for sentences Claude flagged uncertain."""
    with open(path, newline="") as f:
        return {event_id(r["video_id"], int(r["event_idx"])): r["note"] for r in csv.DictReader(f)}


def build_draft(uca: dict, categories: dict[str, str], labels_3a: dict[str, str],
                flags: dict[str, str]) -> list[dict]:
    """One row per UCA sentence of the given videos ({video_id: category}), in video order then
    UCA list order. Raw UCA times (labels belong to sentences, not to clipped spans)."""
    rows, unknown_flags = [], set(flags)
    for vid, cat in categories.items():
        e = uca[vid]
        for i, ((s, t), sent) in enumerate(zip(e["timestamps"], e["sentences"])):
            eid = event_id(vid, i)
            if cat == NORMAL:
                label, source = "normal", "auto_normal"
                if eid in flags:
                    raise ValueError(f"{eid}: normal-video sentences are never flagged")
            else:
                if eid not in labels_3a:
                    raise ValueError(f"{eid}: anomaly-video sentence without a 3a label")
                label, source = labels_3a[eid], "3a"
            unknown_flags.discard(eid)
            rows.append({"event_id": eid, "video_id": vid, "event_idx": i, "category": cat,
                         "start": float(s), "end": float(t), "sentence": sent.strip(),
                         "draft_label": label, "source": source, "uncertain": eid in flags,
                         "uncertain_note": flags.get(eid)})
    if unknown_flags:
        raise ValueError(f"uncertain flags for unknown sentences: {sorted(unknown_flags)}")
    return rows


def select_verify(draft: list[dict], n_normal: int, seed: int) -> tuple[list[dict], dict]:
    """Items for the page: all anomaly, all uncertain, and n_normal seeded-random normal labels
    from anomaly videos (excluding ones already shown). Shuffled with the same seed, so the page
    order doesn't group items by draft label."""
    must = [r for r in draft if r["draft_label"] == "anomaly" or r["uncertain"]]
    pool = [r for r in draft if r["category"] != NORMAL and r["draft_label"] == "normal" and not r["uncertain"]]
    rng = random.Random(seed)
    sample = rng.sample(pool, min(n_normal, len(pool)))
    items = must + sample
    rng.shuffle(items)
    why = {r["event_id"]: ("anomaly" if r["draft_label"] == "anomaly" else "") + (
        "+uncertain" if r["uncertain"] else "") for r in must}
    why.update({r["event_id"]: "normal_sample" for r in sample})
    return items, {k: v.lstrip("+") for k, v in why.items()}


def context(draft: list[dict], eid: str) -> tuple[str | None, str | None]:
    """Previous and next sentence of the same video, in time order (start, then UCA position)."""
    r = next(x for x in draft if x["event_id"] == eid)
    same = sorted((x for x in draft if x["video_id"] == r["video_id"]), key=lambda x: (x["start"], x["event_idx"]))
    k = same.index(r)
    return (same[k - 1]["sentence"] if k else None, same[k + 1]["sentence"] if k + 1 < len(same) else None)


# ---------------------------------------------------------------- merge


def merge(draft: list[dict], answers: dict[str, str], shown: dict[str, str]) -> tuple[list[dict], dict]:
    """Final labels: the user's answer wins over the draft; `unsure` -> normal + user_unsure."""
    missing = sorted(set(shown) - set(answers))
    if missing:
        raise ValueError(f"{len(missing)} shown item(s) have no answer, e.g. {missing[:5]}")
    extra = sorted(set(answers) - set(shown))
    if extra:
        raise ValueError(f"answers for items that were not shown: {extra[:5]}")
    bad = {k: v for k, v in answers.items() if v not in ANSWERS}
    if bad:
        raise ValueError(f"answers must be one of {ANSWERS}: {bad}")
    out = []
    for r in draft:
        a = answers.get(r["event_id"])
        final = r["draft_label"] if a is None else ("normal" if a == "unsure" else a)
        out.append({**r, "verified": a is not None, "user_answer": a, "label": final,
                    "user_unsure": a == "unsure", "changed_by_user": a in ("anomaly", "normal") and a != r["draft_label"]})
    counts = {
        "sentences": len(out),
        "anomaly": sum(r["label"] == "anomaly" for r in out),
        "normal": sum(r["label"] == "normal" for r in out),
        "normal_auto_normal_videos": sum(r["source"] == "auto_normal" for r in out),
        "verified": sum(r["verified"] for r in out),
        "changed_by_user": sum(r["changed_by_user"] for r in out),
        "changed_anomaly_to_normal": sum(r["changed_by_user"] and r["label"] == "normal" for r in out),
        "changed_normal_to_anomaly": sum(r["changed_by_user"] and r["label"] == "anomaly" for r in out),
        "user_unsure": sum(r["user_unsure"] for r in out),
        "user_unsure_draft_anomaly": sum(r["user_unsure"] and r["draft_label"] == "anomaly" for r in out),
        "claude_uncertain": sum(r["uncertain"] for r in out),
        "draft_anomaly": sum(r["draft_label"] == "anomaly" for r in out),
    }
    return out, counts


# ---------------------------------------------------------------- page


def render_page(items: list[dict], draft: list[dict], version: int, rule: str = "") -> str:
    data = []
    for r in items:
        prev, nxt = context(draft, r["event_id"])
        data.append({"id": r["event_id"], "cat": r["category"], "video": r["video_id"],
                     "time": f"{r['start']:.1f}–{r['end']:.1f} s", "prev": prev, "sent": r["sentence"], "next": nxt})
    blob = json.dumps({"items": data, "version": version}, ensure_ascii=False).replace("</", "<\\/")
    return (PAGE.replace("/*DATA*/null", blob).replace("{{DEF}}", html.escape(" ".join(x for x in (DEFINITION, rule) if x)))
            .replace("{{VERSION}}", str(version)))


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UCA dev anomaly labels v{{VERSION}} — verification</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1f2328;--muted:#5f6670;--line:#dcdcd6;--acc:#1d5fbf;--an:#b3261e;--no:#1e7a3c;--un:#8a6d00}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;position:sticky;top:0;z-index:2}
h1{font-size:16px;margin:0 12px 0 0;display:inline}.bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.guide{margin:8px 0 0;padding:8px 10px;background:#eef3fb;border-left:3px solid var(--acc);font-size:13px;max-width:1000px}
button{font:inherit;padding:5px 10px;border:1px solid var(--line);background:#fff;border-radius:5px;cursor:pointer}
button:hover{border-color:var(--acc)}#export{background:var(--acc);color:#fff;border-color:var(--acc);font-weight:600}
.an.on{background:var(--an);border-color:var(--an);color:#fff}.no.on{background:var(--no);border-color:var(--no);color:#fff}.un.on{background:var(--un);border-color:var(--un);color:#fff}
main{max-width:1000px;padding:16px;margin:0 auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:10px}
.card.done{border-left:4px solid var(--acc)}.meta{color:var(--muted);font-size:12px}
.ctx{color:var(--muted);font-size:13px;margin:3px 0}.sent{font-size:16px;font-weight:600;margin:4px 0}
.ans{display:flex;gap:8px;margin-top:6px}.ans button{font-weight:600}
</style></head><body>
<header><div class="bar"><h1>Anomaly labels v{{VERSION}} — verification</h1>
<span id="prog"></span><button id="export">Export answers (JSON)</button><button id="firstOpen">First unanswered</button>
<span class="meta" id="storeWarn"></span></div>
<div class="guide">{{DEF}} Your draft labels are not shown. Answers are kept in browser storage when allowed; export when done and save the file as <code>eval/anomaly/answers_v{{VERSION}}.json</code>.</div></header>
<main id="list"></main>
<script>
const DATA = /*DATA*/null, KEY = "uca_anomaly_answers_v" + DATA.version;
const $ = id => document.getElementById(id);
let ans = {};
try { ans = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { $("storeWarn").textContent = "Browser storage unavailable: export before closing."; }
function save(){ try { localStorage.setItem(KEY, JSON.stringify(ans)); } catch (e) {} }
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function render(){
  $("list").innerHTML = DATA.items.map((it, k) => `<div class="card" id="c${k}">
   <div class="meta">${k + 1}/${DATA.items.length} · ${esc(it.cat)} · ${esc(it.video)} · ${esc(it.time)}</div>
   <div class="ctx">Before: ${it.prev ? esc(it.prev) : "<i>(first sentence)</i>"}</div>
   <div class="sent">${esc(it.sent)}</div>
   <div class="ctx">After: ${it.next ? esc(it.next) : "<i>(last sentence)</i>"}</div>
   <div class="ans"><button class="an" data-k="${k}" data-v="anomaly">Anomaly</button>
   <button class="no" data-k="${k}" data-v="normal">Normal</button><button class="un" data-k="${k}" data-v="unsure">Unsure</button></div></div>`).join("");
  update();
}
function update(){
  DATA.items.forEach((it, k) => { const c = $("c" + k); c.classList.toggle("done", !!ans[it.id]);
    c.querySelectorAll("button").forEach(b => b.classList.toggle("on", ans[it.id] === b.dataset.v)); });
  $("prog").textContent = `${DATA.items.filter(it => ans[it.id]).length} / ${DATA.items.length} answered`;
}
$("list").onclick = e => { const b = e.target.closest("button[data-v]"); if (!b) return;
  ans[DATA.items[+b.dataset.k].id] = b.dataset.v; save(); update(); };
$("firstOpen").onclick = () => { const k = DATA.items.findIndex(it => !ans[it.id]); if (k >= 0) $("c" + k).scrollIntoView({block: "center"}); };
$("export").onclick = () => {
  const out = {}; DATA.items.forEach(it => { if (ans[it.id]) out[it.id] = ans[it.id]; });
  const missing = DATA.items.length - Object.keys(out).length;
  if (missing) $("storeWarn").textContent = `Exported with ${missing} unanswered item(s); merge needs all of them.`;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = `answers_v${DATA.version}.json`; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 0);
};
render();
</script></body></html>
"""


# ---------------------------------------------------------------- commands


def load_draft(s: Settings) -> tuple[list[dict], dict]:
    c = s.eval.caption_metrics
    videos = {v.video_id: v.category for v in load_videos(s, c.split)}
    uca = load_uca(c.annotations)
    missing = sorted(set(videos) - set(uca))
    if missing:
        raise SystemExit(f"dev videos missing from {c.annotations}: {missing}")
    draft = build_draft(uca, videos, read_3a_labels(c.sentence_labels), read_flags(c.uncertain_flags))
    inputs = {str(p.relative_to(ROOT)): file_sha256(p) for p in (c.annotations, c.sentence_labels, c.uncertain_flags)}
    return draft, inputs


def cmd_page(s: Settings) -> int:
    c = s.eval.caption_metrics
    run = start_run(s.paths.runs, run_folder("captions", "anomaly_labels", "draft"), "anomaly_labels")
    draft, inputs = load_draft(s)
    items, why = select_verify(draft, c.verify_normal_sample, c.seed)
    (run / "verify.html").write_text(render_page(items, draft, c.labels_version))
    write_json_atomic({"draft": draft, "shown": why}, run / "draft.json")
    write_json_atomic({"git": git_info(), "seed": c.seed, "inputs": inputs, "labels_version": c.labels_version,
                       "n_shown": len(items)}, run / "manifest.json")
    n = {k: sum(v == k for v in why.values()) for k in sorted(set(why.values()))}
    log.info("draft: %d sentences (%d anomaly, %d uncertain); page shows %d items %s",
             len(draft), sum(r["draft_label"] == "anomaly" for r in draft), sum(r["uncertain"] for r in draft),
             len(items), n)
    log.info("page: %s", run / "verify.html")
    log.info("save the export as %s, then run `merge`", c.answers.relative_to(ROOT))
    return 0


def latest_draft(s: Settings) -> Path:
    runs = sorted((s.paths.runs / run_folder("captions", "anomaly_labels", "draft")).glob("*/draft.json"))
    runs = [p for p in runs if "shown" in json.loads(p.read_text())]  # the verification-page run
    if not runs:
        raise SystemExit("no anomaly_labels run with draft.json: run `page` first")
    return runs[-1]


def cmd_merge(s: Settings) -> int:
    c = s.eval.caption_metrics
    out_path = labels_path(c)
    if out_path.exists():
        raise SystemExit(f"{out_path.relative_to(ROOT)} exists and is immutable; bump labels_version for a new one")
    dpath = latest_draft(s)
    saved = json.loads(dpath.read_text())
    draft, inputs = load_draft(s)
    if draft != saved["draft"]:
        raise SystemExit(f"inputs changed since {dpath.parent.name}: rebuild the page")
    missing = [p for p in c.answers if not p.exists()]
    if missing:
        raise SystemExit(f"missing answers file(s): {[str(p.relative_to(ROOT)) for p in missing]}")
    answers, per_file = {}, {}
    for p in c.answers:  # in order: a later file overrides an earlier one
        a = json.loads(p.read_text())
        per_file[str(p.relative_to(ROOT))] = {"items": len(a), "overrides": sum(k in answers and answers[k] != v
                                                                               for k, v in a.items())}
        answers.update(a)
        inputs[str(p.relative_to(ROOT))] = file_sha256(p)
    labels, counts = merge(draft, answers, saved["shown"])
    counts["answers_files"] = per_file
    write_json_atomic({
        "version": c.labels_version, "split": c.split, "git": git_info(), "page_run": dpath.parent.name,
        "definition": DEFINITION, "inputs": inputs, "counts": counts,
        "provenance": "Normal-category videos: auto `normal`. Anomaly videos: Stage 3a labels (crime = anomaly), "
                      "`uncertain` flags added in-session by Claude Code (claude-opus-5-5, no API call), then the "
                      "user's blind answers on the verification page win; `unsure` -> normal + user_unsure. "
                      "From v2: the user re-answered the items changed in the previous version under the act-only "
                      "rule (see act_only_rule); answers files are applied in order.",
        "act_only_rule": ACT_ONLY_RULE if c.labels_version >= 2 else None,
        "labels": labels}, out_path)
    print(json.dumps(counts, indent=2))
    print(f"wrote {out_path.relative_to(ROOT)}")
    return 0


def cmd_reanswer(s: Settings) -> int:
    """Page with the items the user changed in labels v<N-1>, under the explicit act-only rule.
    Blind as before (no draft or previous answer shown); exports answers_v<N>.json."""
    c = s.eval.caption_metrics
    prev = labels_path(c, c.labels_version - 1)
    if c.labels_version < 2 or not prev.exists():
        raise SystemExit(f"reanswer needs {prev.relative_to(ROOT)} (labels_version is {c.labels_version})")
    changed = [r for r in json.loads(prev.read_text())["labels"] if r["changed_by_user"]]
    draft, _ = load_draft(s)
    by_id = {r["event_id"]: r for r in draft}
    items = [by_id[r["event_id"]] for r in changed]
    random.Random(c.seed + c.labels_version).shuffle(items)
    run = start_run(s.paths.runs, run_folder("captions", "anomaly_labels", f"reanswer_v{c.labels_version}"),
                    "anomaly_labels")
    (run / "reanswer.html").write_text(render_page(items, draft, c.labels_version, ACT_ONLY_RULE))
    write_json_atomic({"git": git_info(), "from_labels": prev.name, "from_sha256": file_sha256(prev),
                       "items": [r["event_id"] for r in items], "rule": ACT_ONLY_RULE}, run / "manifest.json")
    log.info("%d items changed in %s; page: %s", len(items), prev.name, run / "reanswer.html")
    log.info("save the export as %s, then run `merge`", c.answers[-1].relative_to(ROOT))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anveshan.eval.anomaly_labels", description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["page", "reanswer", "merge"])
    ap.add_argument("--config", type=Path, default=None)
    a = ap.parse_args(argv)
    s = load_settings(a.config) if a.config else load_settings()
    if s.eval.caption_metrics is None:
        raise SystemExit("no eval.caption_metrics section in the config")
    if a.command == "merge":
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return {"page": cmd_page, "reanswer": cmd_reanswer, "merge": cmd_merge}[a.command](s)


if __name__ == "__main__":
    sys.exit(main())
