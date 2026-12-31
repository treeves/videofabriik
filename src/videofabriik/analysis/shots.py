"""Shot boundaries via TransNetV2: a neural detector that holds up to fast camera motion and finds dissolves.

PySceneDetect's threshold detectors missed ~60% of the cuts in the BOOM BOOM BOOM reference (lots of
handheld motion), which is why we use a learned model. Raw phone clips are usually a single take, so
on them this mostly finds whip-pans and in-camera edits. On already-edited footage it finds every cut.
"""

from __future__ import annotations

import subprocess
from functools import cache
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from ..config import ffmpeg_bin
from ..ffmpeg import probe


class Transition(BaseModel):
    start: float  # first frame of the transition (seconds)
    end: float  # first frame fully in the new shot
    kind: str  # "hard" | "soft"

    @property
    def cut(self) -> float:
        """The edit point: the new shot's first frame for a hard cut, the midpoint for a dissolve."""
        return self.end if self.kind == "hard" else (self.start + self.end) / 2


@cache
def _model():
    from transnetv2_pytorch import TransNetV2

    model = TransNetV2(device="cpu")
    model.eval()
    return model


def video_fps(video: str | Path) -> float:
    vs = next(s for s in probe(video)["streams"] if s["codec_type"] == "video")
    num, den = (int(x) for x in vs["avg_frame_rate"].split("/"))
    return num / den


def detect_transitions(video: str | Path, threshold: float = 0.5) -> tuple[list[Transition], float]:
    import torch

    fps = video_fps(video)
    raw = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "48x27", "-"],
        capture_output=True, check=True,
    ).stdout
    frames = torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, 27, 48, 3).copy())
    if len(frames) < 2:
        return [], fps
    with torch.inference_mode():
        single, _ = _model().predict_frames(frames, quiet=True)
    pred = single.reshape(-1).cpu().numpy() > threshold

    out, i = [], 0
    while i < len(pred):
        if pred[i]:
            j = i
            while j + 1 < len(pred) and pred[j + 1]:
                j += 1
            if i > 0:  # a "transition" at frame 0 is just the clip starting
                kind = "hard" if j - i + 1 <= max(2, round(fps / 30) + 1) else "soft"
                out.append(Transition(start=i / fps, end=(j + 1) / fps, kind=kind))
            i = j + 1
        else:
            i += 1
    return out, fps


def shot_ranges(transitions: list[Transition], duration: float) -> list[tuple[float, float]]:
    """Shots between transitions; a dissolve's frames belong to neither shot."""
    shots, start = [], 0.0
    for t in transitions:
        if t.start > start:
            shots.append((round(start, 3), round(t.start, 3)))
        start = t.end
    if duration > start:
        shots.append((round(start, 3), round(duration, 3)))
    return shots
