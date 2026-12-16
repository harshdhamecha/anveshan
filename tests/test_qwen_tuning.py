"""Stage 3c tuning: split, cache key and keep rule (anveshan.eval.qwen_tuning)."""

import copy

import pytest

from anveshan.caption.cache import cache_key
from anveshan.config import QwenTuningKeepRule, load_settings
from anveshan.eval.qwen_tuning import (
    experiment_key_inputs,
    keep_decision,
    make_model_client,
    make_split,
    playback_fps,
    resolve_settings,
    round_winner,
    settings_text,
    stage2_settings,
    thresholds,
    video_tokens,
)

# ---------------------------------------------------------------- split

CATS = ["Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion", "Fighting", "RoadAccidents", "Robbery",
        "Shooting", "Shoplifting", "Stealing", "Vandalism"]
VIDEOS = ([("Abuse037", "Abuse"), ("Fighting039", "Fighting")]
          + [(f"{c}{i}", c) for c in CATS if c not in ("Abuse", "Fighting") for i in (1, 2)]
          + [(f"Normal{i}", "Normal") for i in range(8)])  # 32 videos with dev's category counts


def test_split_is_deterministic_and_seed_dependent():
    a = make_split(VIDEOS, 12, 3, seed=42)
    assert a == make_split(list(reversed(VIDEOS)), 12, 3, seed=42)  # input order doesn't matter
    assert a != make_split(VIDEOS, 12, 3, seed=7)


def test_split_is_stratified():
    sp = make_split(VIDEOS, 12, 3, seed=42)
    cat = dict(VIDEOS)
    tune, check = sp["tuning"], sp["check"]
    assert len(tune) == 12 and len(check) == 20
    assert set(tune).isdisjoint(check) and set(tune) | set(check) == {v for v, _ in VIDEOS}
    normals = [v for v in tune if cat[v] == "Normal"]
    assert len(normals) == 3
    anom_cats = [cat[v] for v in tune if cat[v] != "Normal"]
    assert len(anom_cats) == len(set(anom_cats)) == 9  # one video per category, as many categories as places
    assert any(cat[v] == "Normal" for v in check)


def test_split_rejects_impossible_requests():
    with pytest.raises(ValueError):
        make_split(VIDEOS, 12, 9, seed=1)  # only 8 normal videos
    with pytest.raises(ValueError):
        make_split(VIDEOS, 20, 3, seed=1)  # 17 anomaly places, 13 categories


# ---------------------------------------------------------------- settings and cache key

META = {"video_sha256": "abc", "start": 0.0, "end": 8.0, "fps": 2.0, "width": 320, "height": 240, "crf": 18,
        "clip_format_version": 1}


def key_for(s, st: dict) -> str:
    e = {"model": "qwen"}
    client = make_model_client(s, e, st)
    meta = {**META, "fps": st["sample_fps"], "width": int(320 * st["scale"]), "height": int(240 * st["scale"])}
    pb = playback_fps(st["sample_fps"], s.captioning.qwen.server_video_fps)
    return cache_key(experiment_key_inputs(meta, client.model_id, st["prompt_version"], f"sha{st['prompt_version']}",
                                           st, client.request_settings(), pb, "cubic"))


@pytest.mark.parametrize("change", [
    {"prompt_version": 2}, {"sample_fps": 1.0}, {"sample_fps": 4.0}, {"scale": 2.0},
    {"sampling": {"temperature": 0.3}}, {"sampling": {"presence_penalty": 1.5}}, {"max_events": 3},
    {"max_tokens": 1024}, {"run_seed": 1},
])
def test_cache_key_changes_with_every_setting(change):
    s = load_settings()
    base = stage2_settings(s)
    new = {**copy.deepcopy(base), **change}
    assert key_for(s, base) != key_for(s, new)
    assert key_for(s, base) == key_for(s, copy.deepcopy(base))  # and only then


def test_resolve_settings_applies_changes_along_the_base_chain():
    cfgs = {"a": {"name": "a", "base": None, "change": None},
            "b": {"name": "b", "base": "a", "change": {"prompt_version": 3}},
            "c": {"name": "c", "base": "b", "change": {"sampling": {"temperature": 0.3}}}}
    d = {"prompt_version": 1, "sample_fps": 2, "scale": 1, "sampling": {}, "max_events": 5, "max_tokens": 768,
         "run_seed": 0}
    st = resolve_settings("c", cfgs.__getitem__, d)
    assert st["prompt_version"] == 3 and st["sampling"] == {"temperature": 0.3} and st["max_events"] == 5
    assert d["sampling"] == {}  # defaults untouched


def test_playback_and_token_estimates_match_the_probe():
    assert playback_fps(1.0, 2.0) == 1.0 and playback_fps(2.0, 2.0) == 2.0 and playback_fps(4.0, 2.0) == 2.0
    # probe 2026-12-15 (prompt tokens with a 1-token text): 16 frames 715, 8 frames 363, 32 frames 1425, 2x 2475
    for frames, w, h, probe in ((16, 320, 240, 715), (8, 320, 240, 363), (32, 320, 240, 1425), (16, 640, 480, 2475)):
        assert abs(video_tokens(frames, w, h, 32, 2, 8, 11) - probe) <= 6


# ---------------------------------------------------------------- keep rule (section 6)

RULE = QwenTuningKeepRule(min_recall_gain=0.03, noise_multiplier=2.0, max_events_per_window_rise=0.5)
INC = {"caption_recall": 0.40, "events_per_window": 1.40}


def cand(recall_gain: float, epw_rise: float) -> dict:
    return {"caption_recall": INC["caption_recall"] + recall_gain, "events_per_window": INC["events_per_window"] + epw_rise}


def test_threshold_is_max_of_floor_and_twice_the_noise():
    assert thresholds(0.01, RULE)["recall_gain_min"] == pytest.approx(0.03)
    assert thresholds(0.02, RULE)["recall_gain_min"] == pytest.approx(0.04)
    assert thresholds(0.0, RULE)["recall_gain_min"] == pytest.approx(0.03)


@pytest.mark.parametrize("gain,rise,noise,keep", [
    (0.03, 0.0, 0.01, True),     # exactly the 3-point floor
    (0.029, 0.0, 0.01, False),   # near miss: keep the incumbent
    (0.035, 0.0, 0.02, False),   # noise 2 points -> needs 4
    (0.04, 0.0, 0.02, True),
    (0.10, 0.5, 0.0, True),      # events/window rise exactly at the limit
    (0.10, 0.51, 0.0, False),    # too wordy
    (0.0, 0.0, 0.0, False),      # tie
    (-0.05, -0.2, 0.0, False),
])
def test_keep_rule(gain, rise, noise, keep):
    d = keep_decision(INC, cand(gain, rise), noise, RULE)
    assert d["keep"] is keep
    assert d["recall_ok"] is (gain >= max(0.03, 2 * noise) - 1e-9)
    assert d["events_per_window_ok"] is (rise <= 0.5 + 1e-9)


def test_hallucination_is_not_part_of_the_keep_rule():
    c = {**cand(0.05, 0.0), "hallucination_proxy": 0.9, "flagged_windows": 50}
    assert keep_decision({**INC, "hallucination_proxy": 0.0, "flagged_windows": 0}, c, 0.0, RULE)["keep"]


def test_round_winner():
    d = {"x": {"keep": True}, "y": {"keep": True}, "z": {"keep": False}}
    assert round_winner("inc", d, {"x": 0.45, "y": 0.47, "z": 0.60}) == "y"
    assert round_winner("inc", {"z": {"keep": False}}, {"z": 0.9}) == "inc"
    assert round_winner("inc", {}, {}) == "inc"


def test_settings_text_lists_every_setting():
    s = load_settings()
    st = {**stage2_settings(s), "scale": 2.0, "prompt_version": 2, "sampling": {"temperature": 0.3}}
    text = settings_text(st)
    for part in ("prompt v2", "2x", "max_events", "max_tokens", "seed", "temperature 0.3"):
        assert part in text
    assert "model defaults" in settings_text(stage2_settings(s))


def test_tuning_cache_is_kept_apart_from_chosen_models():
    from anveshan.eval.qwen_tuning import cache_folder

    s = load_settings()
    st = stage2_settings(s)
    tuned = cache_folder(s, {"model": "qwen", "source": "caption"}, st)
    assert tuned.startswith(s.eval.qwen_tuning.cache_dir + "/") and "__tune_" in tuned
    assert cache_folder(s, {"model": "qwen", "source": "stage2"}, st) == s.captioning.qwen.stage2_tag
