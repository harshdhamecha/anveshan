"""Shared helpers for stage-1 CLIs: run folders, logging, atomic writes, reproducibility info."""

import datetime
import json
import logging
import os
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import polars as pl

from anveshan.config import ROOT, Settings


def perception_root(settings: Settings, model: str | None = None) -> Path:
    """paths.perception/<model stem>/: one folder per detector, so models never overwrite each other.

    `model` is a weights file name (e.g. yolo11l.pt); default perception.detector.model.
    """
    return settings.paths.perception / Path(model or settings.perception.detector.model).stem


def start_run(runs_dir: Path, command: str, tag: str | None = None) -> Path:
    """Create <runs_dir>/<timestamp>_<command>[_<tag>]/ and log to console + <command>.log there."""
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = runs_dir / "_".join(x for x in (stamp, command, tag) if x)
    run_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in (logging.StreamHandler(), logging.FileHandler(run_dir / f"{command}.log")):
        h.setFormatter(fmt)
        root.addHandler(h)
    for noisy in ("ultralytics",):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return run_dir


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
