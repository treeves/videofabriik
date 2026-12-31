"""Reverse-engineer an existing edit: where are the cuts, and how do they sit on the music's beat grid?

Used on Tad's finished montages to learn his house style (shot length in beats, where cuts fall in
the bar, whether cuts lead or trail the beat). The planner uses the result as its defaults.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from .music import MusicAnalysis
from .shots import Transition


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
