"""Stream a video with PyAV and sample frames at a fixed rate by presentation timestamp.

For each target time k / fps we emit the decoded frame whose PTS is closest, and report that
frame's real timestamp as t (not k / fps and not index / container_fps): some videos have
variable or slightly wrong frame rates, and downstream windows must line up with real time.
Frames are never collected in memory; only the previous decoded frame is kept for the
"closest to target" comparison, and it is only converted to an array if it gets emitted.
"""

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np

log = logging.getLogger(__name__)

MAX_DECODE_ERRORS = 50  # give up on a video after this many bad packets


@dataclass
class SampledFrame:
    idx: int  # index among sampled frames
    src_idx: int  # index among decoded frames
    t: float  # seconds from stream start
    image: np.ndarray  # HxWx3 BGR (fmt="bgr24") or HxW (fmt="gray")


@dataclass
class DecodeStats:
    container_fps: float = 0.0
    duration: float = 0.0
    width: int = 0
    height: int = 0
    n_decoded: int = 0
    n_sampled: int = 0
    last_t: float | None = None  # timestamp of the last decoded frame
    errors: list[str] = field(default_factory=list)


def probe(path: Path) -> DecodeStats:
    """Container metadata without decoding. Duration falls back from stream to container."""
    stats = DecodeStats()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stats.container_fps = float(stream.average_rate or stream.guessed_rate or 0.0)
        stats.width = stream.codec_context.width
        stats.height = stream.codec_context.height
        if stream.duration is not None:
            stats.duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            stats.duration = container.duration / av.time_base
    return stats


def sample_frames(
    path: Path, fps: float, stats: DecodeStats | None = None, fmt: str = "bgr24"
) -> Iterator[SampledFrame]:
    """Yield frames sampled at `fps`, closest-PTS to each target time k / fps.

    Decode errors on single packets are recorded in `stats.errors` and skipped; the run only
    stops for a video after MAX_DECODE_ERRORS of them. `stats` (if given) is filled in as we go:
    n_decoded / n_sampled are final once the iterator is exhausted.
    """
    if stats is None:
        stats = probe(path)
    step = 1.0 / fps
    out_idx = 0
    k = 0  # next target index; target time = k * step
    prev = None  # (src_idx, t, av.VideoFrame) of the previous decoded frame
    last_emitted_src = -1

    def emit(src_idx: int, t: float, frame: "av.VideoFrame") -> SampledFrame:
        nonlocal out_idx, last_emitted_src
        sf = SampledFrame(out_idx, src_idx, t, frame.to_ndarray(format=fmt))
        out_idx += 1
        last_emitted_src = src_idx
        stats.n_sampled = out_idx
        return sf

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"  # frame + slice threading in FFmpeg; big speedup, same output
        start = stream.start_time or 0
        tb = stream.time_base
        src_idx = -1
        for packet in container.demux(stream):
            try:
                frames = packet.decode()
            except av.error.FFmpegError as e:  # one bad packet must not kill the video
                stats.errors.append(f"packet pts={packet.pts}: {e}")
                if len(stats.errors) >= MAX_DECODE_ERRORS:
                    log.error("%s: too many decode errors, stopping early", path.name)
                    return
                continue
            for frame in frames:
                src_idx += 1
                stats.n_decoded = src_idx + 1
                if frame.pts is None:
                    stats.errors.append(f"frame {src_idx}: missing pts, skipped")
                    continue
                t = float((frame.pts - start) * tb)
                stats.last_t = t
                # Emit every target this frame has reached. The previous frame wins if it is at
                # least as close (ties -> earlier). If the source fps is below the sample fps,
                # one frame can be closest to several targets; it is emitted once.
                while t >= k * step:
                    target = k * step
                    if prev is not None and (target - prev[1]) <= (t - target):
                        chosen = prev
                    else:
                        chosen = (src_idx, t, frame)
                    if chosen[0] != last_emitted_src:
                        yield emit(*chosen)
                    k += 1
                prev = (src_idx, t, frame)
        # Stream ended: the last frame may still be closest to one more target, but only for a
        # target earlier than the reported duration (same rule as window starts). Targets up to
        # the last frame are always served, even if the reported duration is too short.
        target = k * step
        if (prev is not None and prev[0] != last_emitted_src and target - prev[1] < step / 2
                and (not stats.duration or target < stats.duration)):
            yield emit(*prev)
