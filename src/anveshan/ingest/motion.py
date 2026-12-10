"""Per-frame motion signals on sampled grayscale frames: frame differencing and MOG2.

Both are stored because they fail differently: differencing reacts to any change between two
samples (including camera noise and lighting flicker) but forgets a person who stops moving;
MOG2 keeps marking an object that differs from the learned background, but needs a few seconds
to learn the scene and slowly absorbs anything that stays still.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from anveshan.config import MotionSettings

MOG2_FOREGROUND = 255  # MOG2 labels: 0 background, 127 shadow, 255 foreground


@dataclass
class MotionSample:
    diff_mean: float | None  # None on the first frame
    diff_frac: float | None
    mog2_frac: float
    mog2_warmup: bool


class MotionComputer:
    """Stateful per-video motion: feed grayscale frames in time order. One instance per video."""

    def __init__(self, cfg: MotionSettings, mask: np.ndarray | None, shape: tuple[int, int]):
        self.cfg = cfg
        excluded = mask if mask is not None and mask.shape == shape else np.zeros(shape, bool)
        self.valid = ~excluded
        self.n_valid = int(self.valid.sum())
        self.prev: np.ndarray | None = None
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=cfg.mog2_history, varThreshold=cfg.mog2_var_threshold, detectShadows=True
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.open_ksize, cfg.open_ksize))

    def update(self, gray: np.ndarray, t: float) -> MotionSample:
        g = cv2.GaussianBlur(gray, (self.cfg.blur_ksize, self.cfg.blur_ksize), 0)
        diff_mean = diff_frac = None
        if self.prev is not None and self.n_valid:
            d = cv2.absdiff(g, self.prev)[self.valid]
            diff_mean = float(d.mean())
            diff_frac = float((d > self.cfg.diff_pixel_threshold).mean())
        self.prev = g

        # MOG2 learns on the whole frame (the clock is just part of the "scene" to it); the mask
        # only decides which pixels are counted. Shadows (127) count as background.
        fg = (self.mog2.apply(g) == MOG2_FOREGROUND).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel)
        mog2_frac = float(fg[self.valid].mean()) if self.n_valid else 0.0
        return MotionSample(diff_mean, diff_frac, mog2_frac, t < self.cfg.mog2_warmup_s)
