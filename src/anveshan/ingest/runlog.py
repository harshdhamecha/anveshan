"""Shared helpers for CLIs: run folders, logging, atomic writes, reproducibility info.

Run folders: runs/<command>/<timestamp>_<git short hash>[_<model>][_W<W>_S<S>]/, e.g.
runs/windows/20261211-101500_00491d5_yolo11m_W8_S6/.
"""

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


def grid_tag(length: float, stride: float) -> str:
    """'W8_S6': the window grid, as used in run folder names and windows_W{W}_S{S}.parquet."""
    return f"W{length:g}_S{stride:g}"


def new_run_dir(runs_dir: Path, command: str, *tags: str | None) -> Path:
    """Create <runs_dir>/<command>/<YYYYmmdd-HHMMSS>_<git short hash>[_<tag>...]/ and return it.

    One folder per command keeps runs of different steps apart; the git hash ties a run to the
    code that produced it. Two runs started in the same second never share a folder (their logs
    used to be appended into one file): the second gets a -2 suffix, the third -3, and so on.
    """
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    commit = (git_info().get("commit") or "nogit")[:7]
    base = "_".join(x for x in (stamp, commit, *tags) if x)
    parent = runs_dir / command
    parent.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        run_dir = parent / (base if n == 1 else f"{base}-{n}")
        try:
            run_dir.mkdir()  # atomic: fails if another run already took this name
            return run_dir
        except FileExistsError:
            n += 1


def start_run(runs_dir: Path, command: str, *tags: str | None) -> Path:
    """New run folder (see new_run_dir) with logging to console + <command>.log inside it."""
    run_dir = new_run_dir(runs_dir, command, *tags)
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
