"""UCA (UCF-Crime Annotation) ground truth: load events and run data checks.

File format (verified on data/annotations/uca/dev_v1.json): a JSON object keyed by video stem,
e.g. "Abuse037_x264", each value {"duration": s, "timestamps": [[start, end], ...],
"sentences": [str, ...]}; timestamps[i] goes with sentences[i].
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

from anveshan.eval.gate_metrics import duration_bucket, duration_bucket_labels

EVENT_SCHEMA = {
    "video_id": pl.String,
    "category": pl.String,
    "event_idx": pl.Int32,  # position in the UCA list for that video (stable across runs)
    "start": pl.Float64,  # after clipping to [0, decoded duration]
    "end": pl.Float64,
    "duration": pl.Float64,
    "sentence": pl.String,
    "uca_start": pl.Float64,  # as written in UCA, before clipping
    "uca_end": pl.Float64,
    "clipped": pl.Boolean,
}


def load_uca(path: Path) -> dict:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a JSON object keyed by video name, got {type(data).__name__}")
    for vid, entry in data.items():
        missing = {"duration", "timestamps", "sentences"} - set(entry)
        if missing:
            raise ValueError(f"{path}: {vid} lacks {sorted(missing)}")
        if len(entry["timestamps"]) != len(entry["sentences"]):
            # Pairing by position would silently misalign sentences; refuse instead.
            raise ValueError(f"{path}: {vid} has {len(entry['timestamps'])} timestamps but "
                             f"{len(entry['sentences'])} sentences")
    return data


def build_events(
    uca: dict,
    videos: dict[str, str],
    decoded_durations: dict[str, float],
    split_video_ids: list[str],
    duration_mismatch_s: float,
    duration_edges,
) -> tuple[pl.DataFrame, dict]:
    """Turn UCA entries for `videos` ({video_id: category}) into a clean events table + checks.

    - end <= start: excluded (counted, listed)
    - start < 0 or end > decoded duration: clipped to the video (counted, listed). The decoded
      duration is used because that is what the windows were built from.
    - exact duplicate (video, start, end, sentence): kept, counted (they are separate UCA entries)
    - UCA duration vs decoded duration differing by > duration_mismatch_s: listed
    `split_video_ids` (whole split) is used to list UCA entries that match no split video.
    """
    rows = []
    invalid, clipped, empty_after_clip, mismatch = [], [], [], []
    dup_count = 0
    for vid, category in videos.items():
        if vid not in uca:
            continue
        entry = uca[vid]
        dur = decoded_durations[vid]
        if abs(entry["duration"] - dur) > duration_mismatch_s:
            mismatch.append({"video_id": vid, "uca_duration": entry["duration"], "decoded_duration": dur})
        seen = set()
        for i, ((s, e), sent) in enumerate(zip(entry["timestamps"], entry["sentences"])):
            s, e = float(s), float(e)
            if e <= s:
                invalid.append({"video_id": vid, "event_idx": i, "start": s, "end": e})
                continue
            cs, ce = max(s, 0.0), min(e, dur)
            was_clipped = (cs, ce) != (s, e)
            if was_clipped:
                clipped.append({"video_id": vid, "event_idx": i, "start": s, "end": e,
                                "clipped_start": cs, "clipped_end": ce})
            if ce <= cs:  # entirely outside the decoded video
                empty_after_clip.append({"video_id": vid, "event_idx": i, "start": s, "end": e})
                continue
            key = (s, e, sent)
            dup_count += key in seen
            seen.add(key)
            rows.append({"video_id": vid, "category": category, "event_idx": i, "start": cs,
                         "end": ce, "duration": ce - cs, "sentence": sent.strip(), "uca_start": s,
                         "uca_end": e, "clipped": was_clipped})
    events = pl.DataFrame(rows, schema=EVENT_SCHEMA)

    d = events["duration"].to_numpy()
    buckets = [duration_bucket(x, duration_edges) for x in d]
    checks = {
        "videos_selected": len(videos),
        "videos_missing_in_uca": sorted(v for v in videos if v not in uca),
        "uca_entries_without_split_video": sorted(set(uca) - set(split_video_ids)),
        "uca_events_total": int(sum(len(uca[v]["timestamps"]) for v in videos if v in uca)),
        "excluded_end_le_start": {"count": len(invalid), "events": invalid},
        "clipped_to_video": {"count": len(clipped), "events": clipped},
        "excluded_outside_video_after_clip": {"count": len(empty_after_clip), "events": empty_after_clip},
        "exact_duplicates_kept": dup_count,
        "duration_mismatch_videos": mismatch,
        "events_used": events.height,
        "events_per_video": dict(events.group_by("video_id", maintain_order=True).len().iter_rows()),
        "events_per_category": dict(events.group_by("category").len().sort("category").iter_rows()),
        "event_duration_s": _distribution(d),
        "event_duration_buckets": {b: buckets.count(b) for b in duration_bucket_labels(duration_edges)},
    }
    return events, checks


def _distribution(d: np.ndarray) -> dict:
    if d.size == 0:
        return {}
    return {"min": round(float(d.min()), 3), "median": round(float(np.median(d)), 3),
            "p90": round(float(np.percentile(d, 90)), 3), "max": round(float(d.max()), 3)}


def checks_summary(c: dict) -> list[str]:
    """Short human-readable lines for the console/log and summary.md."""
    d = c["event_duration_s"]
    return [
        (f"videos: {c['videos_selected']} selected, {len(c['videos_missing_in_uca'])} missing in UCA "
        f"{c['videos_missing_in_uca'] or ''}, {len(c['uca_entries_without_split_video'])} UCA entries "
        f"with no split video"),
        (f"events: {c['uca_events_total']} in UCA, {c['events_used']} used; "
        f"{c['excluded_end_le_start']['count']} excluded (end <= start), "
        f"{c['excluded_outside_video_after_clip']['count']} excluded (outside video), "
        f"{c['clipped_to_video']['count']} clipped, {c['exact_duplicates_kept']} exact duplicates kept"),
        f"duration mismatches > threshold: {[m['video_id'] for m in c['duration_mismatch_videos']] or 'none'}",
        (f"event duration (s): min {d.get('min')} median {d.get('median')} p90 {d.get('p90')} "
        f"max {d.get('max')}; buckets {c['event_duration_buckets']}"),
    ]
