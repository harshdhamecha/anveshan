"""Async runner: caption windows concurrently, validate, retry once on invalid output, cache.

One window can never crash a run: transport errors (after the client's own backoff) and invalid
output after the retry are recorded in the window's cache file with the raw text kept.
"""

import asyncio
import datetime
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from anveshan.caption.cache import cache_key, load_hit
from anveshan.caption.clients import CaptionClient, RawResponse
from anveshan.caption.schema import parse_result
from anveshan.ingest.runlog import write_json_atomic

log = logging.getLogger("anveshan.caption")

MAX_ATTEMPTS = 2  # first try + one retry with the same input


@dataclass
class Job:
    video_id: str
    window_idx: int
    start: float
    end: float
    clip_path: Path
    clip_meta: dict
    system: str
    user: str
    key_inputs: dict
    out_path: Path

    @property
    def key(self) -> str:
        return cache_key(self.key_inputs)


def _sum(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) if xs else None


async def caption_job(client: CaptionClient, job: Job, max_events: int) -> dict:
    clip = job.clip_path.read_bytes()
    attempts, result, error = [], None, None
    for _ in range(MAX_ATTEMPTS):
        try:
            raw: RawResponse = await client.caption(clip, job.system, job.user)
        except Exception as e:  # noqa: BLE001 - any API failure is recorded, never raised
            error = f"{type(e).__name__}: {e}"
            attempts.append({"error": error})
            break
        a = {"raw_text": raw.text, "prompt_tokens": raw.prompt_tokens, "output_tokens": raw.output_tokens,
             "thinking_tokens": raw.thinking_tokens, "finish_reason": raw.finish_reason,
             "latency_s": round(raw.latency_s, 3), **raw.extra}
        try:
            if raw.truncated:
                raise ValueError(f"output cut off before it ended (finish_reason={raw.finish_reason})")
            if not raw.text:
                raise ValueError(f"empty response (finish_reason={raw.finish_reason})")
            result = parse_result(raw.text, max_events)
            a["valid"] = True
            attempts.append(a)
            error = None
            break
        except (ValidationError, ValueError) as e:
            error = f"invalid output: {str(e)[:500]}"
            a["valid"], a["error"] = False, error
            attempts.append(a)
    ok = result is not None
    return {
        "key": job.key,
        "key_inputs": job.key_inputs,
        "video_id": job.video_id, "window_idx": job.window_idx, "start": job.start, "end": job.end,
        "model_tag": client.tag, "model_id": client.model_id,
        "status": "ok" if ok else "failed",
        "result": result.model_dump() if ok else None,
        "raw_text": attempts[-1].get("raw_text"),
        "valid_first_try": ok and len(attempts) == 1,
        "retries": len(attempts) - 1,
        "error": error,
        # totals over attempts (what was billed); per-attempt numbers are in `attempts`
        "prompt_tokens": _sum(a.get("prompt_tokens") for a in attempts),
        "output_tokens": _sum(a.get("output_tokens") for a in attempts),
        "thinking_tokens": _sum(a.get("thinking_tokens") for a in attempts),
        "latency_s": round(_sum(a.get("latency_s") for a in attempts) or 0.0, 3),
        "frames_sent": job.clip_meta["n_frames"],
        "frame_times": job.clip_meta["frame_times"],
        "resolution": [job.clip_meta["width"], job.clip_meta["height"]],
        "request_settings": client.request_settings(),
        "attempts": attempts,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }


class Progress:
    def __init__(self, total: int, every_s: float = 10.0):
        self.total, self.every_s = total, every_s
        self.done = self.failed = self.cached = 0
        self.t0 = self.last = time.monotonic()

    def update(self, rec: dict, cached: bool) -> None:
        self.done += 1
        self.cached += cached
        self.failed += rec["status"] != "ok"
        now = time.monotonic()
        if now - self.last >= self.every_s or self.done == self.total:
            self.last = now
            el = now - self.t0
            called = self.done - self.cached
            remaining = self.total - self.done
            eta = el / called * remaining if called else 0.0
            log.info("windows %d/%d (cached %d, failed %d) | elapsed %.0fs | ETA %.0fs",
                     self.done, self.total, self.cached, self.failed, el, eta)


async def run_jobs(client: CaptionClient, jobs: list[Job], concurrency: int, max_events: int,
                   force: bool = False, progress_every_s: float = 10.0) -> list[tuple[dict, bool]]:
    """Returns (record, was_cache_hit) per job, in job order."""
    sem = asyncio.Semaphore(concurrency)
    prog = Progress(len(jobs), progress_every_s)

    async def one(job: Job) -> tuple[dict, bool]:
        if not force and (hit := load_hit(job.out_path, job.key)) is not None:
            prog.update(hit, cached=True)
            return hit, True
        async with sem:
            rec = await caption_job(client, job, max_events)
        job.out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(rec, job.out_path)
        if rec["status"] != "ok":
            log.warning("%s w%d failed: %s", job.video_id, job.window_idx, rec["error"])
        prog.update(rec, cached=False)
        return rec, False

    return await asyncio.gather(*(one(j) for j in jobs))
