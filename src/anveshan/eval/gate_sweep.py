"""Gate sweep: expand configs/sweeps/gate_*.yaml into concrete GateSettings per grid.

A sweep file has `class_sets` (name -> class list), `blocks` (each a cross-product over its
list-valued keys) and `include_default` (also evaluate the `gate:` block of default.yaml).
Motion thresholds are given as percentiles (`quantile`) and resolved per grid from the dev
windows (see resolve_thresholds), so a setting ID means the same *rank* on every grid while its
absolute threshold is recorded next to it.
"""

import hashlib
import itertools
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from anveshan.config import GateSettings

BLOCK_KEYS = {"mode", "signal", "quantile", "min_conf", "min_frames", "classes", "heartbeat", "detector"}
USES_MOTION = {"motion", "motion_and_detector"}
USES_DETECTOR = {"detector", "motion_and_detector"}
_SIG_ABBR = {"diff_frac": "df", "diff_mean": "dm", "mog2_frac": "m2"}


@dataclass(frozen=True)
class SettingSpec:
    """One gate setting before thresholds are resolved for a grid."""

    setting_id: str
    mode: str
    heartbeat: bool = False
    signal: str | None = None
    quantile: float | None = None  # motion threshold as a percentile of the grid's dev windows
    threshold: float | None = None  # absolute motion threshold (only the `default` setting)
    min_conf: float | None = None
    min_frames: int | None = None
    class_set: str | None = None
    classes: tuple[str, ...] | None = None


def load_sweep(path: Path) -> tuple[dict, str]:
    """Parsed YAML and the sha256 of the file bytes (for the manifest)."""
    raw = Path(path).read_bytes()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()


def _abbr(signal: str) -> str:
    base, stat = signal.rsplit("_", 1)
    return _SIG_ABBR.get(base, base) + stat


def _make_id(s: SettingSpec) -> str:
    parts = {"none": ["none"], "motion": ["mot"], "detector": ["det"], "motion_and_detector": ["md"]}[s.mode]
    if s.mode == "none":
        return "none"
    if s.mode in USES_MOTION:
        parts += [_abbr(s.signal), f"q{s.quantile:g}"]
    if s.mode in USES_DETECTOR:
        parts += [f"c{s.min_conf:g}", f"f{s.min_frames}", s.class_set]
    parts.append(f"hb{int(s.heartbeat)}")
    return "_".join(parts)


def _as_list(v):
    return v if isinstance(v, list) else [v]


def expand_sweep(sweep: dict, default_gate: GateSettings) -> list[SettingSpec]:
    """All settings of the sweep, in file order, with unique IDs; `default` last if included."""
    class_sets = {k: tuple(v) for k, v in (sweep.get("class_sets") or {}).items()}
    specs: list[SettingSpec] = []
    for bi, block in enumerate(sweep["blocks"]):
        unknown = set(block) - BLOCK_KEYS
        if unknown:
            raise ValueError(f"sweep block {bi}: unknown keys {sorted(unknown)}")
        mode = block["mode"]
        if mode == "none":
            specs.append(SettingSpec("none", "none"))  # select_windows ignores heartbeat here
            continue
        hb = _as_list(block.get("heartbeat", [False]))
        motion = ([(sig, q) for sig in _as_list(block["signal"]) for q in _as_list(block["quantile"])]
                  if mode in USES_MOTION else [(None, None)])
        if mode in USES_DETECTOR:
            if "detector" in block:  # explicit list of detector configs (no cross-product)
                det = [(d["min_conf"], d["min_frames"], d["classes"]) for d in block["detector"]]
            else:
                det = list(itertools.product(_as_list(block["min_conf"]), _as_list(block["min_frames"]),
                                             _as_list(block["classes"])))
        else:
            det = [(None, None, None)]
        for (sig, q), (conf, frames, cset), h in itertools.product(motion, det, hb):
            if cset is not None and cset not in class_sets:
                raise ValueError(f"sweep block {bi}: unknown class set {cset!r}")
            s = SettingSpec("", mode, bool(h), sig, None if q is None else float(q), None,
                            conf, frames, cset, class_sets.get(cset))
            specs.append(replace(s, setting_id=_make_id(s)))
    if sweep.get("include_default"):
        g = default_gate
        cset = next((k for k, v in class_sets.items() if set(v) == set(g.detector.classes)), "custom")
        specs.append(SettingSpec(
            "default", g.mode, g.heartbeat if g.mode != "none" else False,
            g.motion.signal if g.mode in USES_MOTION else None, None,
            g.motion.threshold if g.mode in USES_MOTION else None,
            g.detector.min_conf if g.mode in USES_DETECTOR else None,
            g.detector.min_frames if g.mode in USES_DETECTOR else None,
            cset if g.mode in USES_DETECTOR else None,
            tuple(g.detector.classes) if g.mode in USES_DETECTOR else None,
        ))
    ids = [s.setting_id for s in specs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"sweep has duplicate settings: {sorted(dupes)}")
    return specs


def quantile_signals(specs: list[SettingSpec]) -> dict[str, set[float]]:
    out: dict[str, set[float]] = {}
    for s in specs:
        if s.quantile is not None:
            out.setdefault(s.signal, set()).add(s.quantile)
    return out


def resolve_thresholds(windows: pl.DataFrame, specs: list[SettingSpec]) -> dict[tuple[str, float], float]:
    """(signal, q) -> the q-th percentile of that window column over `windows` (nulls dropped).

    Pass all dev windows of one grid. numpy's default linear interpolation is used, the same as
    Stage 1's own p90 statistic.
    """
    out = {}
    for sig, qs in quantile_signals(specs).items():
        v = windows[sig].drop_nulls().to_numpy()
        for q in qs:
            out[(sig, q)] = float(np.percentile(v, q)) if v.size else float("nan")
    return out


def table_min_conf(spec: SettingSpec, default_gate: GateSettings) -> float:
    """min_conf of the window table this setting must run on.

    select_windows refuses a table built with another min_conf, even for modes that ignore the
    detector, so non-detector settings use the default gate's value (any table would give the
    same keep decisions for them).
    """
    return spec.min_conf if spec.min_conf is not None else default_gate.detector.min_conf


def resolve(spec: SettingSpec, thresholds: dict, default_gate: GateSettings) -> GateSettings:
    """Concrete GateSettings for one grid (validated by the Stage 1 pydantic model)."""
    g = default_gate.model_dump()
    g["mode"] = spec.mode
    g["heartbeat"] = spec.heartbeat
    if spec.mode in USES_MOTION:
        g["motion"]["signal"] = spec.signal
        g["motion"]["threshold"] = (spec.threshold if spec.quantile is None
                                    else thresholds[(spec.signal, spec.quantile)])
    if spec.mode in USES_DETECTOR:
        g["detector"].update(classes=list(spec.classes), min_frames=spec.min_frames)
    g["detector"]["min_conf"] = table_min_conf(spec, default_gate)
    return GateSettings.model_validate(g)


def effective_params(gate: GateSettings) -> dict:
    """Only the parameters that change keep decisions for this mode (used for hashing/equality)."""
    p: dict = {"mode": gate.mode}
    if gate.mode == "none":
        return p
    p["heartbeat"] = gate.heartbeat
    if gate.heartbeat:
        p["heartbeat_s"] = gate.heartbeat_s
    if gate.mode in USES_MOTION:
        p["signal"] = gate.motion.signal
        p["threshold"] = round(gate.motion.threshold, 12)
    if gate.mode in USES_DETECTOR:
        p["classes"] = sorted(gate.detector.classes)
        p["min_frames"] = gate.detector.min_frames
        p["min_conf"] = gate.detector.min_conf
    return p


def param_hash(gate: GateSettings) -> str:
    return hashlib.sha256(json.dumps(effective_params(gate), sort_keys=True).encode()).hexdigest()[:10]
