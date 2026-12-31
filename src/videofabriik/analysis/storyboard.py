"""Layer 2 (docs/EDITING-GUIDE.md section 3): the shot storyboard, with every clip described in words.

Each clip goes to the project's AI backend as 4-6 timestamped frames from its proxy, plus what the
pixels can't say (duration, capture time, GPS, slow-mo, measured motion/people/shake). The reply
(caption, activity, place, ratings, highlight moments with times, issues) is cached per
provider/model/clip, so switching backends never mixes results and reruns are free.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from ..config import ffmpeg_bin
from ..llm.base import ShotDescription, ShotLLM
from ..project import Project
from ..timeline.model import MediaRef
from .clips import ClipAnalysis, load


class StoryboardCard(BaseModel):
    id: str  # short id the shot-list model refers to: c01, c02... in capture order
    media_id: str
    file: str
    duration: float
    captured: str | None
    gps: str | None
    slowmo: float
    description: ShotDescription


def frame_times(duration: float) -> list[float]:
    n = 4 if duration <= 12 else 6
    return [round(float(t), 2) for t in np.linspace(0.4, max(duration - 0.4, 0.5), n)]


def extract_frames(video: str, times: list[float]) -> list[tuple[float, bytes]]:
    frames = []
    for t in times:
        jpeg = subprocess.run(
            [ffmpeg_bin(), "-v", "error", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1",
             "-q:v", "3", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
            capture_output=True, check=True,
        ).stdout
        if jpeg:
            frames.append((t, jpeg))
    return frames


def _bucket(x: float, lo: float, hi: float) -> str:
    return "low" if x < lo else "medium" if x < hi else "high"


def context_text(card_id: str, m: MediaRef, a: ClipAnalysis | None) -> str:
    lines = [f"Clip {card_id}: {m.name}", f"Duration: {m.duration:.1f} s"]
    if m.slowmo_factor > 1:
        lines.append(f"Slow motion: yes, {m.slowmo_factor:g}x (captured at high frame rate, plays slowed down)")
    if m.created:
        lines.append(f"Captured: {m.created.strftime('%Y-%m-%d %H:%M %Z').strip()}")
    if m.lat is not None:
        lines.append(f"GPS: {m.lat:.4f}, {m.lon:.4f}")
    if a is not None:
        people = 100 * np.mean([bool(p.boxes) for p in a.persons]) if a.persons else 0
        lines.append(
            f"Measured: people visible in {people:.0f}% of sampled frames; "
            f"camera motion {_bucket(float(np.median(a.cam_motion)), 0.02, 0.08)}; "
            f"subject motion {_bucket(float(np.median(a.subj_motion)), 0.02, 0.06)}; "
            f"shake {_bucket(float(np.median(a.shake)), 0.005, 0.02)}"
        )
    return "\n".join(lines)


def cache_dir(project: Project, provider: str, model: str) -> Path:
    d = project.analysis_dir / "storyboard" / f"{provider}-{model}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build(
    project: Project,
    llm: ShotLLM,
    force: bool = False,
    workers: int = 4,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> list[StoryboardCard]:
    media = project.load_media()
    cdir = cache_dir(project, llm.name, llm.model)
    todo, done = [], {}
    for i, m in enumerate(media):
        cid = f"c{i + 1:02d}"
        path = cdir / f"{m.id}.json"
        if path.exists() and not force:
            done[m.id] = ShotDescription.model_validate_json(path.read_text())
        else:
            todo.append((cid, m, path))

    def describe(item: tuple[str, MediaRef, Path]) -> tuple[str, ShotDescription]:
        cid, m, path = item
        a = load(project, m.id)
        frames = extract_frames(m.proxy or m.path, frame_times(m.duration))
        desc = llm.describe_shot(frames, context_text(cid, m, a))
        path.write_text(desc.model_dump_json(indent=1))
        return m.id, desc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, (mid, desc) in enumerate(pool.map(describe, todo), 1):
            done[mid] = desc
            if on_progress:
                on_progress(mid, n, len(todo))

    return [
        StoryboardCard(
            id=f"c{i + 1:02d}",
            media_id=m.id,
            file=m.name,
            duration=round(m.duration, 2),
            captured=m.created.isoformat() if m.created else None,
            gps=f"{m.lat:.4f},{m.lon:.4f}" if m.lat is not None else None,
            slowmo=m.slowmo_factor,
            description=done[m.id],
        )
        for i, m in enumerate(media)
    ]
