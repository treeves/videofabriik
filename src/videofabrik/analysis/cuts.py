"""Reverse-engineer an existing edit: where are the cuts, and how do they sit on the music's beat grid?

Used on Tad's finished montages to learn his house style (shot length in beats, where cuts fall in
the bar, whether cuts lead or trail the beat). The planner uses the result as its defaults.
"""

from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from ..config import ffmpeg_bin
from .music import MusicAnalysis


class CutStudy(BaseModel):
    video: str
    fps: float
    n_cuts: int
    n_hard: int
    n_soft: int  # dissolves / fades: excluded from timing stats (their edit point is ambiguous)
    cuts: list[float]
    kinds: list[str]  # "hard" | "soft" per cut
    # timing of hard cuts relative to the nearest beat (negative = cut lands before the beat)
    offset_ms_median: float
    offset_ms_iqr: tuple[float, float]
    offset_frames_median: float
    pct_within_33ms: float  # ~1 frame at 30 fps
    pct_within_67ms: float  # ~2 frames at 30 fps
    pct_near_halfbeat: float  # hard cuts closer to a half-beat than to a beat
    beat_in_bar: dict[str, int]  # hard cuts within a quarter beat of a beat: which beat of the bar (tracker's count)
    shot_beats_histogram: dict[str, int]  # shot length rounded to beats -> count
    median_shot_seconds: float
    energy_shotlen_corr: float  # Spearman: local energy vs shot length (negative = faster cuts when loud)


class Transition(BaseModel):
    start: float  # first frame of the transition (seconds)
    end: float  # first frame fully in the new shot
    kind: str  # "hard" | "soft"

    @property
    def cut(self) -> float:
        """Where the edit point is: the new shot's first frame for a hard cut, the midpoint for a dissolve."""
        return self.end if self.kind == "hard" else (self.start + self.end) / 2


def detect_transitions(video: str | Path, threshold: float = 0.5) -> tuple[list[Transition], float]:
    """Shot boundaries via TransNetV2 (neural; robust to fast camera motion, also finds dissolves).

    PySceneDetect's threshold detectors missed ~60% of the cuts in the BOOM BOOM BOOM reference
    (lots of handheld motion), which is why we use a learned detector.
    """
    import torch
    from transnetv2_pytorch import TransNetV2

    from ..ffmpeg import probe

    info = probe(video)
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    num, den = (int(x) for x in vs["avg_frame_rate"].split("/"))
    fps = num / den
    raw = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "48x27", "-"],
        capture_output=True, check=True,
    ).stdout
    frames = torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, 27, 48, 3).copy())

    model = TransNetV2(device="cpu")
    model.eval()
    with torch.inference_mode():
        single, _ = model.predict_frames(frames, quiet=True)
    pred = single.squeeze().cpu().numpy() > threshold

    out, i = [], 0
    while i < len(pred):
        if pred[i]:
            j = i
            while j + 1 < len(pred) and pred[j + 1]:
                j += 1
            if i > 0:  # ignore a "transition" at frame 0
                run = j - i + 1
                kind = "hard" if run <= max(2, round(fps / 30) + 1) else "soft"
                out.append(Transition(start=i / fps, end=(j + 1) / fps, kind=kind))
            i = j + 1
        else:
            i += 1
    return out, fps


def study(video: str | Path, music: MusicAnalysis, transitions: list[Transition], fps: float) -> CutStudy:
    cuts = [t.cut for t in transitions]
    kinds = [t.kind for t in transitions]
    beats = np.asarray(music.beats)
    cut_arr = np.asarray(cuts)
    hard = cut_arr[np.asarray(kinds) == "hard"] if len(cut_arr) else cut_arr

    # fractional beat position of each hard cut
    idx = np.searchsorted(beats, hard) - 1
    ok = (idx >= 0) & (idx < len(beats) - 1)
    idx, hc = idx[ok], hard[ok]
    period = beats[idx + 1] - beats[idx]
    frac = (hc - beats[idx]) / period
    signed = np.where(frac > 0.5, frac - 1, frac)  # -0.5..0.5 beats from nearest beat
    offset_ms = signed * period * 1000
    near_half = np.abs(frac - 0.5) < np.abs(signed)

    # which beat of the bar (per the tracker's downbeats) each on-beat cut lands on
    nearest_idx = np.where(frac > 0.5, idx + 1, idx)
    down_idx = np.unique(np.abs(beats[None, :] - np.asarray(music.downbeats)[:, None]).argmin(axis=1))
    on_beat = np.abs(signed) < 0.25
    bar_pos = Counter()
    for bi in nearest_idx[on_beat]:
        prev = down_idx[down_idx <= bi]
        if len(prev):
            bar_pos[str(int(bi - prev[-1]) % music.beats_per_bar + 1)] += 1

    # shot lengths in beats, using the local beat period (all cuts count here)
    bounds = np.concatenate([[0.0], cut_arr, [music.duration]])
    shot_len = np.diff(bounds)
    bidx = np.clip(np.searchsorted(beats, bounds[:-1]), 1, len(beats) - 1)
    shot_beats = shot_len / (beats[bidx] - beats[bidx - 1])
    hist = Counter(_bucket(b) for b in shot_beats[1:-1])  # skip intro/outro shots

    energy = np.asarray(music.beat_energy)
    e_at = energy[np.clip(bidx - 1, 0, len(energy) - 1)]
    corr = _spearman(e_at[1:-1], shot_len[1:-1]) if len(shot_len) > 4 else 0.0

    n = max(len(offset_ms), 1)
    return CutStudy(
        video=str(video),
        fps=fps,
        n_cuts=len(cut_arr),
        n_hard=int((np.asarray(kinds) == "hard").sum()),
        n_soft=int((np.asarray(kinds) == "soft").sum()),
        cuts=[round(float(c), 3) for c in cut_arr],
        kinds=kinds,
        offset_ms_median=round(float(np.median(offset_ms)), 1) if len(offset_ms) else 0.0,
        offset_ms_iqr=(
            (round(float(np.percentile(offset_ms, 25)), 1), round(float(np.percentile(offset_ms, 75)), 1))
            if len(offset_ms) else (0.0, 0.0)
        ),
        offset_frames_median=round(float(np.median(offset_ms)) * fps / 1000, 2) if len(offset_ms) else 0.0,
        pct_within_33ms=round(100 * float((np.abs(offset_ms) <= 33.4).sum()) / n, 1),
        pct_within_67ms=round(100 * float((np.abs(offset_ms) <= 66.7).sum()) / n, 1),
        pct_near_halfbeat=round(100 * float(near_half.sum()) / n, 1),
        beat_in_bar=dict(sorted(bar_pos.items())),
        shot_beats_histogram=dict(sorted(hist.items(), key=lambda kv: _bucket_key(kv[0]))),
        median_shot_seconds=round(float(np.median(shot_len)), 2),
        energy_shotlen_corr=round(corr, 3),
    )


def _bucket(b: float) -> str:
    for edge, label in [(0.75, "<1"), (1.5, "1"), (2.5, "2"), (3.5, "3"), (5, "4"), (7, "6"), (10, "8")]:
        if b < edge:
            return label
    return "8+"


def _bucket_key(label: str) -> float:
    return {"<1": 0.5, "8+": 99}.get(label, float(label) if label.isdigit() else 50)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])
