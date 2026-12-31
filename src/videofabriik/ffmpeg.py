"""Thin wrappers over ffmpeg/ffprobe. Everything media-related goes through here."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .config import ffmpeg_bin, ffprobe_bin


class FFmpegError(RuntimeError):
    pass


def run(args: list[str], *, capture: bool = False, loglevel: str = "error") -> subprocess.CompletedProcess[bytes]:
    """loglevel "info" when a filter reports through the log (loudnorm, ebur128, showinfo)."""
    cmd = [ffmpeg_bin(), "-hide_banner", "-nostdin", "-nostats", "-loglevel", loglevel, *args]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise FFmpegError(f"ffmpeg failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.decode()[-2000:]}")
    return proc


def probe(path: str | Path) -> dict:
    cmd = [
        ffprobe_bin(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe failed on {path}: {proc.stderr.decode()[-1000:]}")
    return json.loads(proc.stdout)


def decode_audio(path: str | Path, sr: int = 44100, mono: bool = True) -> np.ndarray:
    """Decode any audio/video file's first audio stream to float32 samples."""
    channels = 1 if mono else 2
    proc = run(
        ["-i", str(path), "-vn", "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"],
        capture=True,
    )
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    return audio if mono else audio.reshape(-1, 2)
