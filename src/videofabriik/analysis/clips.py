"""Per-clip analysis on proxies: what's usable, what moves, where the people are.

Curves are sampled at 10 fps, and person boxes at 2 fps. The planner picks windows from these
curves on demand (the best N seconds of a clip for a slot), so analysis never needs rerunning when
the edit changes. Results are cached per media id.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from ..config import ffmpeg_bin
from ..project import Project
from ..timeline.model import MediaRef
from .shots import Transition, detect_transitions, shot_ranges
from .subjects import detect_people

SAMPLE_FPS = 10
PERSON_FPS = 2


class PersonSample(BaseModel):
    t: float
    boxes: list[list[float]]  # [x0, y0, x1, y1, score], normalized


class ClipAnalysis(BaseModel):
    media_id: str
    duration: float
    sample_fps: float
    sharpness: list[float]  # Laplacian variance at 320 px wide (higher = sharper)
    luma: list[float]  # mean brightness 0..1
    clipped: list[float]  # fraction of crushed or blown pixels
    cam_motion: list[float]  # camera pan/tilt speed, frame-widths per second
    subj_motion: list[float]  # motion inside the frame once camera motion is removed, frame-widths/s
    shake: list[float]  # jitter in camera motion, frame-widths/s
    persons: list[PersonSample]
    transitions: list[Transition]
    shots: list[tuple[float, float]]

    def index(self, t: float) -> int:
        return int(np.clip(round(t * self.sample_fps), 0, len(self.sharpness) - 1))


def decode(path: str | Path, fps: float, w: int, h: int, rgb: bool = False) -> np.ndarray:
    raw = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={w}:{h}",
         "-pix_fmt", "rgb24" if rgb else "gray", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout
    shape = (-1, h, w, 3) if rgb else (-1, h, w)
    return np.frombuffer(raw, np.uint8).reshape(shape)


def _size(m: MediaRef, long_side: int) -> tuple[int, int]:
    if m.landscape:
        return long_side, int(round(long_side * m.height / m.width / 2) * 2)
    return int(round(long_side * m.width / m.height / 2) * 2), long_side


def image_features(gray: np.ndarray) -> dict[str, np.ndarray]:
    n = len(gray)
    sharp = np.array([cv2.Laplacian(g, cv2.CV_64F).var() for g in gray])
    flat = gray.reshape(n, -1)
    luma = flat.mean(axis=1) / 255
    clipped = ((flat < 10) | (flat > 245)).mean(axis=1)

    fw = 160
    fh = max(2, round(fw * gray.shape[1] / gray.shape[2]))
    small = [cv2.resize(g, (fw, fh), interpolation=cv2.INTER_AREA) for g in gray]
    glob = np.zeros((n, 2))
    subj = np.zeros(n)
    for i in range(1, n):
        flow = cv2.calcOpticalFlowFarneback(small[i - 1], small[i], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        g = np.median(flow.reshape(-1, 2), axis=0)
        glob[i] = g
        subj[i] = np.linalg.norm(flow - g, axis=2).mean()
    if n > 1:
        glob[0], subj[0] = glob[1], subj[1]

    scale = SAMPLE_FPS / fw  # px per sample -> frame widths per second
    k = 5  # 0.5 s
    kernel = np.ones(k) / k
    smooth = np.stack([np.convolve(glob[:, j], kernel, mode="same") for j in range(2)], axis=1)
    resid = np.linalg.norm(glob - smooth, axis=1)
    shake = np.sqrt(np.convolve(resid**2, kernel, mode="same"))
    return {
        "sharpness": sharp,
        "luma": luma,
        "clipped": clipped,
        "cam_motion": np.linalg.norm(glob, axis=1) * scale,
        "subj_motion": subj * scale,
        "shake": shake * scale,
    }


def analyze_media(m: MediaRef) -> ClipAnalysis:
    if not m.proxy:
        raise ValueError(f"{m.name} has no proxy; run `vf ingest` first")
    transitions, _ = detect_transitions(m.proxy)

    gw, gh = _size(m, 320)
    feats = image_features(decode(m.proxy, SAMPLE_FPS, gw, gh))

    pw, ph = _size(m, 960)
    frames = decode(m.proxy, PERSON_FPS, pw, ph, rgb=True)
    people = detect_people(frames)

    r = lambda a, d=4: [round(float(x), d) for x in a]
    return ClipAnalysis(
        media_id=m.id,
        duration=m.duration,
        sample_fps=SAMPLE_FPS,
        sharpness=r(feats["sharpness"], 1),
        luma=r(feats["luma"]),
        clipped=r(feats["clipped"]),
        cam_motion=r(feats["cam_motion"]),
        subj_motion=r(feats["subj_motion"]),
        shake=r(feats["shake"]),
        persons=[PersonSample(t=round(i / PERSON_FPS, 3), boxes=b) for i, b in enumerate(people)],
        transitions=transitions,
        shots=shot_ranges(transitions, m.duration),
    )


def load(project: Project, media_id: str) -> ClipAnalysis | None:
    p = project.clip_analysis_path(media_id)
    return ClipAnalysis.model_validate_json(p.read_text()) if p.exists() else None


def analyze_project(
    project: Project, force: bool = False, on_progress: Callable[[MediaRef, int, int], None] | None = None
) -> dict[str, ClipAnalysis]:
    media = project.load_media()
    out: dict[str, ClipAnalysis] = {}
    for i, m in enumerate(media):
        cached = None if force else load(project, m.id)
        if cached is None:
            cached = analyze_media(m)
            project.clip_analysis_path(m.id).write_text(cached.model_dump_json())
        out[m.id] = cached
        if on_progress:
            on_progress(m, i + 1, len(media))
    return out
