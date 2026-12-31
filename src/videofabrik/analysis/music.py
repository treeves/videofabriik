"""Song analysis: beats, downbeats, tempo, and per-beat energy.

beat_this (CPJKU, MIT) does beat and downbeat tracking. It's the strongest open tracker in 2026
benchmarks and doesn't need madmom. librosa supplies the energy and onset curves that drive cut
density: busier sections get shorter shots.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from ..ffmpeg import decode_audio

SR = 44100


class MusicAnalysis(BaseModel):
    source: str
    duration: float
    tempo_bpm: float
    beats_per_bar: int
    beats: list[float]
    downbeats: list[float]
    beat_energy: list[float]  # RMS per beat interval, normalized 0..1
    beat_onset: list[float]  # mean onset strength per beat interval, normalized 0..1

    @property
    def beat_period(self) -> float:
        return 60.0 / self.tempo_bpm


def analyze_song(path: str | Path, device: str = "cpu") -> MusicAnalysis:
    from beat_this.inference import Audio2Beats

    audio = decode_audio(path, sr=SR, mono=True)
    duration = len(audio) / SR

    tracker = Audio2Beats(checkpoint_path="final0", device=device, dbn=False)
    beats, downbeats = tracker(audio, SR)
    beats = np.asarray(beats, dtype=float)
    downbeats = np.asarray(downbeats, dtype=float)

    ibi = np.diff(beats)
    tempo = 60.0 / float(np.median(ibi)) if len(ibi) else 0.0
    beats_per_bar = _beats_per_bar(beats, downbeats)
    energy, onset = _per_beat_curves(audio, beats, duration)

    return MusicAnalysis(
        source=str(path),
        duration=duration,
        tempo_bpm=round(tempo, 2),
        beats_per_bar=beats_per_bar,
        beats=[round(float(b), 4) for b in beats],
        downbeats=[round(float(d), 4) for d in downbeats],
        beat_energy=energy,
        beat_onset=onset,
    )


def _beats_per_bar(beats: np.ndarray, downbeats: np.ndarray) -> int:
    if len(downbeats) < 2:
        return 4
    idx = np.searchsorted(beats, downbeats - 1e-3)
    counts = np.diff(idx)
    counts = counts[counts > 0]
    return int(np.bincount(counts).argmax()) if len(counts) else 4


def _per_beat_curves(audio: np.ndarray, beats: np.ndarray, duration: float) -> tuple[list[float], list[float]]:
    import librosa

    hop = 512
    rms = librosa.feature.rms(y=audio, hop_length=hop)[0]
    onset = librosa.onset.onset_strength(y=audio, sr=SR, hop_length=hop)
    edges = np.append(beats, duration)
    frames = librosa.time_to_frames(edges, sr=SR, hop_length=hop)

    def agg(curve: np.ndarray) -> list[float]:
        vals = []
        for a, b in itertools.pairwise(frames):
            seg = curve[a : max(b, a + 1)]
            vals.append(float(seg.mean()) if len(seg) else 0.0)
        arr = np.asarray(vals)
        if arr.size and arr.max() > arr.min():
            arr = (arr - arr.min()) / (arr.max() - arr.min())
        return [round(float(v), 4) for v in arr]

    return agg(rms), agg(onset)
