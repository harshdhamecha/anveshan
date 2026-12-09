"""Select UCA test-split videos for the Anveshan dev/test eval sets.

Reads the UCA test annotations (plus val annotations for Normal videos), samples videos per
category with a fixed seed, and splits them into dev and test. If Normal falls short of its quota,
it is topped up from the fallback annotations (train); those videos always go to test. The script copies the raw videos into data/raw/ucf-crime/<split>/<category>/, and writes:
  - <output_annotations_dir>/dev_v<N>.json and test_v<N>.json (same format as the UCA JSON)
  - the versioned video list named by eval.video_list (e.g. eval/videos_v1.json)

Settings come from configs/default.yaml; the raw download location comes from
UCF_CRIME_SOURCE_DIR in .env. Existing versioned outputs are never overwritten.

Usage: uv run python scripts/select_videos.py [--dry-run]
"""

import argparse
import datetime
import json
import os
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
NORMAL_PREFIX = "Normal_Videos"


def category_of(key: str, normal_category: str) -> str:
    if key.startswith(NORMAL_PREFIX):
        return normal_category
    match = re.match(r"([A-Za-z]+)\d+_x264$", key)
    if not match:
        raise ValueError(f"cannot parse category from {key!r}")
    return match.group(1)


def find_sources(source_dir: Path) -> dict[str, Path]:
    """Map video stem -> path for every .mp4 in the anomaly and normal test folders."""
    found: dict[str, Path] = {}
    roots = sorted(source_dir.glob("Anomaly-Videos-Part-*")) + [
        source_dir / "Testing_Normal_Videos"
    ]
    for root in roots:
        for path in sorted(root.rglob("*.mp4")):
            found.setdefault(path.stem, path)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run", action="store_true", help="print the selection, write nothing"
    )
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    config = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    eval_cfg = config["eval"]
    sel = eval_cfg["selection"]
    seed = eval_cfg["seed"]

    source_dir = os.environ.get("UCF_CRIME_SOURCE_DIR")
    if not source_dir:
        sys.exit("UCF_CRIME_SOURCE_DIR is not set in .env")
    source_dir = Path(source_dir)

    video_list_path = ROOT / eval_cfg["video_list"]
    version_match = re.search(r"_v(\d+)\.json$", video_list_path.name)
    if not version_match:
        sys.exit(f"eval.video_list must end in _v<N>.json: {video_list_path}")
    version = int(version_match.group(1))
    ann_dir = ROOT / sel["output_annotations_dir"]
    ann_out = {split: ann_dir / f"{split}_v{version}.json" for split in ("dev", "test")}
    outputs = [video_list_path, *ann_out.values()]
    existing = [p for p in outputs if p.exists()]
    if existing and not args.dry_run:
        sys.exit(
            f"refusing to overwrite versioned files: {[str(p) for p in existing]}; bump the version"
        )

    annotations = json.loads((ROOT / sel["source_annotations"]).read_text())
    normal = sel["normal_category"]
    # Normal videos on disk are mostly not in the test annotations; also take their annotations
    # from the extra files (e.g. val). Test annotations win on duplicate keys.
    for extra in sel["normal_extra_annotations"]:
        for key, value in json.loads((ROOT / extra).read_text()).items():
            if key.startswith(NORMAL_PREFIX):
                annotations.setdefault(key, value)
    # Fallback annotations (e.g. train) only fill the Normal quota when the above fall short.
    fallback: dict[str, dict] = {}
    for extra in sel["normal_fallback_annotations"]:
        for key, value in json.loads((ROOT / extra).read_text()).items():
            if key.startswith(NORMAL_PREFIX) and key not in annotations:
                fallback.setdefault(key, value)
    sources = find_sources(source_dir)

    max_duration = sel["max_duration_seconds"]
    by_category: dict[str, list[str]] = defaultdict(list)
    missing, too_long = [], []
    for key in sorted(annotations):
        if key not in sources:
            missing.append(key)
            continue
        if annotations[key]["duration"] > max_duration:
            too_long.append(key)
            continue
        by_category[category_of(key, normal)].append(key)
    if missing:
        print(f"note: {len(missing)} annotated videos are not on disk and were skipped")
    if too_long:
        print(f"note: {len(too_long)} videos longer than {max_duration}s were skipped")
    fallback_pool = sorted(
        k for k in fallback if k in sources and fallback[k]["duration"] <= max_duration
    )

    rng = random.Random(seed)
    # Separate stream so the fallback never shifts the primary selection of any category.
    fallback_rng = random.Random(f"{seed}-normal-fallback")
    entries = []
    split_ann: dict[str, dict] = {"dev": {}, "test": {}}
    for category in sorted(by_category):
        keys = by_category[category]
        quota = (
            sel["videos_normal"] if category == normal else sel["videos_per_category"]
        )
        chosen = rng.sample(keys, min(quota, len(keys)))
        n_primary = len(chosen)
        if category == normal and len(chosen) < quota:
            chosen += fallback_rng.sample(
                fallback_pool, min(quota - len(chosen), len(fallback_pool))
            )
        if category == normal:
            n_dev = sel["dev_normal"]
        elif len(chosen) > sel["dev_threshold"]:
            n_dev = sel["dev_large"]
        else:
            n_dev = sel["dev_small"]
        n_dev = min(n_dev, n_primary)  # dev only uses primary (test/val) videos
        for i, key in enumerate(chosen):
            split = "dev" if i < n_dev else "test"
            entries.append(
                {"video": f"{category}/{key}.mp4", "category": category, "split": split}
            )
            split_ann[split][key] = annotations.get(key) or fallback[key]
        extra = (
            f" (fallback={len(chosen) - n_primary})" if len(chosen) > n_primary else ""
        )
        print(
            f"{category:14s} available={len(keys):3d} selected={len(chosen):2d} dev={n_dev}{extra}"
        )

    totals = {s: sum(e["split"] == s for e in entries) for s in ("dev", "test")}
    print(f"total={len(entries)} dev={totals['dev']} test={totals['test']}")
    if args.dry_run:
        return 0

    videos_dir = ROOT / sel["output_videos_dir"]
    for entry in entries:
        src = sources[Path(entry["video"]).stem]
        dst = videos_dir / entry["split"] / entry["video"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
            shutil.copy2(src, dst)

    ann_dir.mkdir(parents=True, exist_ok=True)
    for split, path in ann_out.items():
        path.write_text(
            json.dumps(split_ann[split], indent=2, ensure_ascii=False) + "\n"
        )

    video_list = {
        "version": version,
        "created": datetime.date.today().isoformat(),
        "seed": seed,
        "source": "UCA test split (Normal also from UCA val, topped up from UCA train)",
        "script": "scripts/select_videos.py",
        "videos": entries,
    }
    video_list_path.parent.mkdir(parents=True, exist_ok=True)
    video_list_path.write_text(json.dumps(video_list, indent=2) + "\n")
    print(
        f"wrote {video_list_path.relative_to(ROOT)}, {[str(p.relative_to(ROOT)) for p in ann_out.values()]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
