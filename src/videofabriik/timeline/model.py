"""The canonical edit: a beat-indexed timeline.

Segments are positioned by *beat index* on the song's beat grid, not by seconds. Cuts stay locked
to the music through every edit, and "make this shot one bar longer" is a single integer change.
Seconds and frames are derived from it on demand, and frame positions are rounded from absolute
beat times (never accumulated), so a long full-song timeline can't drift.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class MediaRef(BaseModel):
    id: str  # content hash prefix; stable across renames
    path: str  # absolute path as seen from WSL (/mnt/c/... or /home/...)
    duration: float
    fps: float  # average playback rate
    width: int  # display size, after rotation
    height: int
    rotation: int = 0
    codec: str = ""
    vfr: bool = False  # variable frame rate (common on phones); conformed to CFR in proxies and renders
    slowmo_factor: float = 1.0  # capture fps / playback fps: 240 fps captured, played at 30 -> 8.0
    created: datetime | None = None  # capture time, for chronological ordering
    lat: float | None = None
    lon: float | None = None
    hdr: Literal["sdr", "hlg", "pq"] = "sdr"
    has_audio: bool = True
    size_bytes: int = 0
    proxy: str | None = None  # all-intra 540p CFR proxy for analysis and fast preview

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    @property
    def landscape(self) -> bool:
        return self.width >= self.height


class Crop(BaseModel):
    """Reframing window in normalized source coords; used when aspect ratios differ (16:9 -> 9:16)."""

    cx: float = 0.5
    cy: float = 0.5
    zoom: float = 1.0  # 1.0 = largest window of the target aspect that fits the source
    # "fit" = whole frame scaled to width over a blurred fill, for subjects wider than the crop window
    mode: Literal["crop", "fit"] = "crop"


class Candidate(BaseModel):
    media_id: str
    src_in: float
    score: float


class Segment(BaseModel):
    id: str
    media_id: str
    src_in: float  # seconds into the source where the shot starts
    start_beat: float  # index into Timeline.beats (fractional allows half-beat cuts)
    speed: float = 1.0
    crop: Crop | None = None
    transition_in: Literal["cut", "dissolve", "dip"] = "cut"
    transition_beats: float = 0.0
    locked: bool = False  # pinned by the user; the planner won't replace it
    score: float = 0.0  # planner's score for this pick (for debugging and the studio)
    role: str | None = None  # from an AI shot list: hook | highlight | hero | closer
    note: str | None = None  # why this shot is here (shot list reason, or a planner fallback note)
    text: str | None = None  # suggested on-screen text (not rendered yet)
    alternates: list[Candidate] = Field(default_factory=list)  # ranked swaps for the studio


class SongRef(BaseModel):
    path: str
    start: float = 0.0  # song-time in point (Shorts use a window of the song)
    end: float | None = None
    fade_in: float = 0.0
    fade_out: float = 1.5
    loudness_lufs: float = -14.0  # YouTube/Instagram normalize to roughly -14


class OutputFormat(BaseModel):
    name: Literal["short", "full"]
    width: int
    height: int
    fps: int = 30
    max_seconds: float | None = None


class Timeline(BaseModel):
    version: int = 1
    format: OutputFormat
    song: SongRef
    beats: list[float]  # song-time seconds of every beat (full song)
    downbeats: list[float]
    beats_per_bar: int = 4
    downbeat_shift: int = 0  # user correction if the tracker picked the wrong beat as "1"
    cut_offset_frames: int = 0  # global nudge applied to every cut (negative = early)
    segments: list[Segment]
    end_beat: float  # beat index where the edit ends

    def beat_time(self, b: float) -> float:
        """Song-time seconds at (possibly fractional) beat index b."""
        i = int(b)
        if i >= len(self.beats) - 1:
            period = self.beats[-1] - self.beats[-2]
            return self.beats[-1] + (b - (len(self.beats) - 1)) * period
        return self.beats[i] + (b - i) * (self.beats[i + 1] - self.beats[i])

    def frame_at(self, b: float) -> int:
        """Output frame index for beat b, relative to the song window start."""
        t = self.beat_time(b) - self.song.start
        return max(0, round(t * self.format.fps) + self.cut_offset_frames)

    def segment_frames(self) -> list[tuple[Segment, int, int]]:
        """(segment, start_frame, end_frame) with exact integer frame boundaries."""
        out = []
        for seg, nxt in zip(self.segments, [*self.segments[1:], None]):
            end_b = nxt.start_beat if nxt else self.end_beat
            out.append((seg, self.frame_at(seg.start_beat), self.frame_at(end_b)))
        return out
