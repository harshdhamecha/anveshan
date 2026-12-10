"""Closest-PTS sampling on a synthetic variable-frame-rate video (no dataset needed)."""

from fractions import Fraction

import av
import numpy as np
import pytest

from anveshan.ingest.decode import probe, sample_frames

# Irregular timestamps in ms: a gap, a burst and a slow tail, like a VFR camera.
PTS_MS = [0, 40, 90, 170, 260, 330, 390, 520, 610, 640, 700, 790, 1050, 1110]


@pytest.fixture(scope="module")
def vfr_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("vfr") / "vfr.mp4"
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=25)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        s.time_base = Fraction(1, 1000)
        s.codec_context.time_base = Fraction(1, 1000)
        for i, pts in enumerate(PTS_MS):
            img = np.full((48, 64, 3), (i * 17) % 255, np.uint8)
            f = av.VideoFrame.from_ndarray(img, format="rgb24")
            f.pts, f.time_base = pts, Fraction(1, 1000)
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return path


def expected(fps: float, duration: float) -> list[float]:
    """Reference: the closest timestamp (ties -> earlier) for every target up to the last frame,
    plus targets past the last frame that are within half a step of it and earlier than the
    reported duration."""
    ts = np.array(PTS_MS) / 1000
    out = []
    k = 0
    while True:
        target = k / fps
        if target > ts[-1] and (target - ts[-1] >= 0.5 / fps or target >= duration):
            break
        i = int(np.argmin(np.abs(ts - target)))  # argmin -> first (earlier) on ties
        if not out or out[-1] != ts[i]:
            out.append(float(ts[i]))
        k += 1
    return out


def test_uses_real_timestamps_closest_to_targets(vfr_video):
    stats = probe(vfr_video)
    # This file's container duration (0.92 s) is shorter than its frames (to 1.11 s), like real
    # videos with wrong metadata: sampling must still cover every frame.
    assert stats.duration < PTS_MS[-1] / 1000
    got = [f.t for f in sample_frames(vfr_video, 5.0, stats=stats)]
    assert got == pytest.approx(expected(5.0, stats.duration))
    assert got[-1] == pytest.approx(1.05)
    assert stats.last_t == pytest.approx(PTS_MS[-1] / 1000)
    assert stats.n_decoded == len(PTS_MS)
    assert stats.n_sampled == len(got)
    assert stats.errors == []


def test_frame_indices_are_consistent(vfr_video):
    frames = list(sample_frames(vfr_video, 5.0, fmt="gray"))
    assert [f.idx for f in frames] == list(range(len(frames)))
    src = [f.src_idx for f in frames]
    assert src == sorted(set(src))  # strictly increasing, no duplicates
    assert all(PTS_MS[f.src_idx] / 1000 == pytest.approx(f.t) for f in frames)
    assert frames[0].image.shape == (48, 64)


def test_low_source_rate_emits_each_frame_once(vfr_video):
    # 20 fps targets on a ~13 fps source: several targets share a frame, emitted once
    frames = list(sample_frames(vfr_video, 20.0))
    ts = [f.t for f in frames]
    assert ts == sorted(set(ts))
