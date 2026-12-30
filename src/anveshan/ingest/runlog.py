"""Shared helpers for CLIs: run folders, logging, atomic writes, reproducibility info.

Run folders: runs/<stage>/<step>/<qualifier>.../<timestamp>_<git short hash>/. Every qualifier (model,
tag, grid, split, step) is a folder level, and the last folder is only the timestamp and hash, e.g.
runs/perception/windows/yolo11m/W8_S6/dev/20261211-101500_00491d5/ (docs/layout-migration.md).

Stage 1 outputs: paths.perception/<model>/<split>/<video_id>/ (video_dir).
"""

import datetime
import json
import logging
import os
import re
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import polars as pl

from anveshan.config import ROOT, Settings
from anveshan.ingest.videos import video_split

RUN_NAME = re.compile(r"^\d{8}-\d{6}(_|$|-\d+$)")  # <YYYYmmdd-HHMMSS>[_<git>][-<n>]


def perception_root(settings: Settings, model: str | None = None) -> Path:
    """paths.perception/<model stem>/: one folder per detector, so models never overwrite each other.

    `model` is a weights file name (e.g. yolo11l.pt); default perception.detector.model.
    """
    return settings.paths.perception / Path(model or settings.perception.detector.model).stem


def video_dir(settings: Settings, video_id: str, model: str | None = None) -> Path:
    """paths.perception/<model stem>/<split>/<video_id>/: one video's Stage 1 outputs. The split comes
    from the video list, so callers that mix splits (dev thresholds for a test eval) need no extra argument."""
    return perception_root(settings, model) / video_split(video_id) / video_id


def grid_tag(length: float, stride: float) -> str:
    """'W8_S6': the window grid, as used in run folder names and windows_W{W}_S{S}.parquet."""
    return f"W{length:g}_S{stride:g}"


def run_folder(*parts: str) -> str:
    """'gate/apply/yolo11m/W8_S6/dev' from its levels; refuses empty levels and separators inside one."""
    for p in parts:
        if not p or "/" in p or p in (".", ".."):
            raise ValueError(f"bad run folder level {p!r} in {parts}")
    return "/".join(parts)


def new_run_dir(runs_dir: Path, folder: str) -> Path:
    """Create <runs_dir>/<folder>/<YYYYmmdd-HHMMSS>_<git short hash>/ and return it.

    `folder` holds every qualifier as a level (see run_folder); the git hash ties a run to the code
    that produced it. Two runs started in the same second never share a folder (their logs used to
    be appended into one file): the second gets a -2 suffix, the third -3, and so on.
    """
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    commit = (git_info().get("commit") or "nogit")[:7]
    base = f"{stamp}_{commit}"
    parent = runs_dir / folder
    parent.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        run_dir = parent / (base if n == 1 else f"{base}-{n}")
        try:
            run_dir.mkdir()  # atomic: fails if another run already took this name
            return run_dir
        except FileExistsError:
            n += 1


def newest_run(parent: Path) -> Path | None:
    """The most recent run folder directly inside `parent` (names start with the timestamp), or None."""
    if not parent.is_dir():
        return None
    runs = sorted(p for p in parent.iterdir() if p.is_dir() and RUN_NAME.match(p.name))
    return runs[-1] if runs else None


def start_run(runs_dir: Path, folder: str, command: str) -> Path:
    """New run folder (see new_run_dir) with logging to console + <command>.log inside it."""
    run_dir = new_run_dir(runs_dir, folder)
    log_to(run_dir, command)
    return run_dir


def log_to(run_dir: Path, command: str) -> None:
    """Log to the console and to <command>.log in the run folder (appended, for a run that is continued)."""
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in (logging.StreamHandler(), logging.FileHandler(run_dir / f"{command}.log")):
        h.setFormatter(fmt)
        root.addHandler(h)
    for noisy in ("ultralytics", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    # Write next to the target, then rename: a crash never leaves a truncated file under the
    # real name (rename within one filesystem is atomic on POSIX).
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    df.write_parquet(tmp)
    tmp.replace(path)


def write_json_atomic(obj, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    tmp.replace(path)


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def package_versions(names=("torch", "ultralytics", "opencv-python", "av", "numpy", "polars")) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = None
    return out
