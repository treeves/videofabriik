"""Shared bits for timeline exports: Windows path mapping, file URLs, beat markers, motion math."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PureWindowsPath
from urllib.parse import quote

from ..config import to_windows_path
from ..timeline.model import MediaRef, Segment, Timeline


@dataclass
class PathMap:
    """Rewrites WSL paths for the Windows side. Default: /mnt/c/... -> C:\\..., else \\\\wsl.localhost\\...

    `rules` maps a POSIX prefix to a Windows prefix, for when the clips also live in a Windows folder
    (e.g. a copy under C:\\Users\\...\\Videos).
    """

    rules: list[tuple[str, str]]

    def windows(self, posix_path: str) -> str:
        for src, dst in self.rules:
            if posix_path == src or posix_path.startswith(src.rstrip("/") + "/"):
                rest = posix_path[len(src.rstrip("/")) :].lstrip("/")
                return str(PureWindowsPath(dst, *rest.split("/"))) if rest else dst
        return to_windows_path(posix_path)


def file_url(win_path: str, localhost: bool = False) -> str:
    """C:\\a b\\c.mp4 -> file:///C:/a%20b/c.mp4 (or file://localhost/C:/..., Premiere's XML style);
    \\\\host\\share\\p -> file://host/share/p (RFC 8089 UNC form)."""
    if win_path.startswith("\\\\"):
        host, _, rest = win_path[2:].partition("\\")
        return f"file://{host}/" + quote(rest.replace("\\", "/"))
    prefix = "file://localhost/" if localhost else "file:///"
    return prefix + quote(win_path.replace("\\", "/"), safe="/:")


@dataclass
class BeatMarker:
    frame: int
    name: str
    downbeat: bool


def beat_markers(tl: Timeline, mode: str = "beats") -> list[BeatMarker]:
    """Markers at every beat (or only downbeats) inside the edit, in output frames.

    Bars follow the planner's grid (the one the cuts sit on), counted from the edit's first beat,
    rather than the tracker's raw downbeats, which can wobble. They're placed on the music itself,
    so the global cut offset doesn't move them.
    """
    if mode == "none":
        return []
    first = int(tl.segments[0].start_beat)
    bpb = tl.beats_per_bar
    out = []
    for i in range(first, int(tl.end_beat)):
        k = i - first
        is_down = k % bpb == 0
        if mode == "downbeats" and not is_down:
            continue
        frame = round((tl.beat_time(i) - tl.song.start) * tl.format.fps)
        out.append(BeatMarker(frame, f"Bar {k // bpb + 1}" if is_down else "", is_down))
    return out


@dataclass
class Motion:
    scale: float  # percent of the media's native pixel size (Premiere: 100 = native)
    horiz: float  # offset of the clip centre from the frame centre, in sequence px / source width
    vert: float  # same, vertically, / source height


def motion(seg: Segment, m: MediaRef, out_w: int, out_h: int) -> Motion:
    """Basic Motion that reproduces the renderer's framing.

    crop: scale so the crop window fills the frame, then slide the clip so the window is centred.
    fit:  scale the whole frame to fit inside the output (letterboxed), centred.
    Center units follow what Premiere reads in FCP7 XML: offset in sequence pixels divided by the
    clip's own source size.
    """
    w, h = m.width, m.height
    if seg.crop and seg.crop.mode == "fit":
        s = min(out_w / w, out_h / h)
        return Motion(round(100 * s, 4), 0.0, 0.0)
    s = max(out_w / w, out_h / h)  # fill
    cx = seg.crop.cx if seg.crop else 0.5
    cy = seg.crop.cy if seg.crop else 0.5
    # clamp so the window never runs off the source (matches the renderer's clamping)
    half_w = out_w / s / w / 2
    half_h = out_h / s / h / 2
    cx = min(max(cx, half_w), 1 - half_w)
    cy = min(max(cy, half_h), 1 - half_h)
    dx = -(cx - 0.5) * w * s  # sequence px
    dy = -(cy - 0.5) * h * s
    return Motion(round(100 * s, 4), round(dx / w, 6) + 0.0, round(dy / h, 6) + 0.0)  # no -0.0
