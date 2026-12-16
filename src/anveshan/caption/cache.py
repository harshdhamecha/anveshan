"""Per-window caption cache: data/captions/<model_tag>/<grid>/<video_id>/<window_idx>.json.

A file is a hit only if its stored key equals the key of the current request. The key hashes
everything that can change the output (video bytes, window, model, prompt, schema, frames,
sampling and API settings); its inputs are stored in the file so a miss can be explained.
"""

import hashlib
import json
from pathlib import Path

from anveshan.caption.clips import CLIP_FORMAT_VERSION
from anveshan.caption.schema import SCHEMA_VERSION


def key_inputs(clip_meta: dict, model_id: str, prompt_version: int, prompt_sha256: str,
               max_events: int, request_settings: dict) -> dict:
    # Upscaled clips add scale and interpolation; native clips keep Stage 2's key unchanged.
    extra = ({"scale": clip_meta["scale"], "interp": clip_meta["interp"]}
             if clip_meta.get("scale", 1.0) != 1 else {})
    return extra | {
        "video_sha256": clip_meta["video_sha256"],
        "start": clip_meta["start"],
        "end": clip_meta["end"],
        "model_id": model_id,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha256,
        "schema_version": SCHEMA_VERSION,
        "max_events": max_events,
        "fps": clip_meta["fps"],
        "width": clip_meta["width"],
        "height": clip_meta["height"],
        "crf": clip_meta["crf"],
        "clip_format_version": clip_meta.get("clip_format_version", CLIP_FORMAT_VERSION),
        "request_settings": request_settings,
    }


def cache_key(inputs: dict) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()


def cache_path(root: Path, tag: str, grid: str, video_id: str, window_idx: int) -> Path:
    return root / tag / grid / video_id / f"{window_idx:04d}.json"


def load_hit(path: Path, key: str) -> dict | None:
    try:
        rec = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return rec if rec.get("key") == key else None
