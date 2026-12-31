"""9:16 (or any aspect) crop path from person boxes: a virtual camera that follows the main subject.

The window keeps the dominant person (largest box × confidence), plus anyone standing close enough to
fit in the same frame. The path is smoothed forward and backward (zero-phase), so the virtual camera
glides instead of twitching, and it holds still when nobody is detected.
"""

from __future__ import annotations

import numpy as np

from ..timeline.model import MediaRef
from .clips import PERSON_FPS, ClipAnalysis


def crop_width(m: MediaRef, aspect: float) -> float:
    """Crop window width as a fraction of the source width (full height kept)."""
    return min(1.0, (m.height * aspect) / m.width)


def subject_centers(a: ClipAnalysis, cw: float) -> np.ndarray:
    raw = np.full(len(a.persons), np.nan)
    for i, s in enumerate(a.persons):
        if not s.boxes:
            continue
        b = np.asarray(s.boxes)
        cx = (b[:, 0] + b[:, 2]) / 2
        wgt = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) * b[:, 4]
        main = cx[wgt.argmax()]
        near = np.abs(cx - main) < cw / 2
        raw[i] = np.average(cx[near], weights=wgt[near])
    return raw


def crop_path(a: ClipAnalysis, m: MediaRef, aspect: float = 9 / 16, tau: float = 0.8) -> np.ndarray:
    """Per person-sample crop-window centre x (normalized). tau = smoothing time constant in seconds."""
    cw = crop_width(m, aspect)
    lo, hi = cw / 2, 1 - cw / 2
    raw = subject_centers(a, cw)
    if np.all(np.isnan(raw)):
        return np.full(len(raw), 0.5)
    # gaps: hold the nearest known position
    idx = np.arange(len(raw))
    known = ~np.isnan(raw)
    filled = np.interp(idx, idx[known], raw[known])
    alpha = 1 - np.exp(-1 / (tau * PERSON_FPS))
    fwd = filled.copy()
    for i in range(1, len(fwd)):
        fwd[i] = fwd[i - 1] + alpha * (fwd[i] - fwd[i - 1])
    out = fwd.copy()
    for i in range(len(out) - 2, -1, -1):
        out[i] = out[i + 1] + alpha * (out[i] - out[i + 1])
    return np.clip(out, lo, hi)
