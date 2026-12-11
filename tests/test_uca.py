"""UCA loading and data checks (anveshan.eval.uca)."""

import json

import pytest

from anveshan.eval.uca import build_events, load_uca

UCA = {
    "A_x264": {"duration": 30.0,
               "timestamps": [[1, 5], [5, 5], [-1, 3], [28, 35], [1, 5], [40, 45]],
               "sentences": ["a", "zero", "neg", "past end", "a", "outside"]},
    "B_x264": {"duration": 12.0, "timestamps": [[0, 10]], "sentences": ["b"]},
    "Extra_x264": {"duration": 5.0, "timestamps": [[0, 1]], "sentences": ["x"]},
}


def run(uca=UCA, videos=None, durations=None):
    videos = videos or {"A_x264": "Abuse", "B_x264": "Normal", "Missing_x264": "Arson"}
    durations = durations or {"A_x264": 30.0, "B_x264": 10.0, "Missing_x264": 20.0}
    return build_events(uca, videos, durations, list(videos), 1.0, [2.0, 8.0])


def test_checks_counts():
    ev, c = run()
    assert c["videos_missing_in_uca"] == ["Missing_x264"]
    assert c["uca_entries_without_split_video"] == ["Extra_x264"]
    assert c["excluded_end_le_start"]["count"] == 1  # [5, 5]
    assert c["clipped_to_video"]["count"] == 3  # [-1,3], [28,35], [40,45]
    assert c["excluded_outside_video_after_clip"]["count"] == 1  # [40,45] on a 30 s video
    assert c["exact_duplicates_kept"] == 1  # second (1, 5, "a")
    assert [m["video_id"] for m in c["duration_mismatch_videos"]] == ["B_x264"]  # 12 vs 10
    assert ev.height == 5  # 6 + 1 UCA events, minus end<=start, minus outside-video


def test_clipping_values_and_flags():
    ev, _ = run()
    a = {r["event_idx"]: r for r in ev.filter(ev["video_id"] == "A_x264").iter_rows(named=True)}
    assert (a[2]["start"], a[2]["end"], a[2]["clipped"]) == (0.0, 3.0, True)
    assert (a[3]["start"], a[3]["end"], a[3]["duration"]) == (28.0, 30.0, 2.0)
    assert a[3]["uca_end"] == 35.0
    assert not a[0]["clipped"]
    assert ev.filter(ev["video_id"] == "A_x264")["category"].unique().to_list() == ["Abuse"]


def test_duration_buckets_in_checks():
    _, c = run()
    # used durations: 4, 3, 2, 4 (A) and 10 (B) -> 0 under 2 s, 4 in 2-8 s, 1 over 8 s
    assert c["event_duration_buckets"] == {"<2s": 0, "2-8s": 4, ">8s": 1}


def test_load_rejects_misaligned_sentences(tmp_path):
    p = tmp_path / "u.json"
    p.write_text(json.dumps({"V": {"duration": 1, "timestamps": [[0, 1]], "sentences": []}}))
    with pytest.raises(ValueError, match="timestamps but"):
        load_uca(p)
