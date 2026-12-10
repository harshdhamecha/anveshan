"""Load the versioned eval video list and resolve each entry to a file on disk."""

import json
from dataclasses import dataclass
from pathlib import Path

from anveshan.config import ROOT, Settings

SPLITS = ("dev", "test")


@dataclass(frozen=True)
class VideoEntry:
    video_id: str  # file stem, e.g. Robbery048_x264
    category: str
    split: str
    path: Path


def video_list_path() -> Path:
    # eval.video_list is not part of the typed settings yet (eval section is still a stub),
    # so read just that key from the same YAML the settings came from.
    import yaml

    from anveshan.config import DEFAULT_CONFIG

    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    return ROOT / cfg["eval"]["video_list"]


def load_videos(
    settings: Settings, split: str = "dev", ids: list[str] | None = None
) -> list[VideoEntry]:
    """Videos of one split, in list order. Raises if a requested id is unknown or not in the split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    data = json.loads(video_list_path().read_text())
    entries = [
        VideoEntry(
            video_id=Path(v["video"]).stem,
            category=v["category"],
            split=v["split"],
            path=settings.paths.eval_videos / v["split"] / v["video"],
        )
        for v in data["videos"]
    ]
    in_split = [e for e in entries if e.split == split]
    if ids:
        by_id = {e.video_id: e for e in in_split}
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise ValueError(f"not in split {split!r}: {unknown}")
        return [by_id[i] for i in ids]
    return in_split
