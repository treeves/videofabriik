"""Layer 3 (docs/EDITING-GUIDE.md section 3): the AI backend picks and orders clips for a fixed slot grid.

The grid (song window + slot lengths) is computed by the planner from the brief and the music. The
model only decides who goes where and why. It never sets times; the planner keeps the exact
in-point, framing and beat alignment. The result is saved with a fingerprint of the grid, so
`vf plan` only follows a shot list that still matches the song and pacing it was made for.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from ..analysis.storyboard import StoryboardCard
from ..llm.base import ShotList, ShotLLM
from .brief import Brief


class GridSlot(BaseModel):
    index: int
    start_beat: int
    beats: int
    seconds: float
    energy: float
    role_hint: str  # "hook" | "closer" | ""


class ShotListFile(BaseModel):
    provider: str
    model: str
    created: str
    song: str
    grid: list[GridSlot]
    clips: dict[str, str]  # storyboard card id -> media id
    shotlist: ShotList
    warnings: list[str] = Field(default_factory=list)

    def fingerprint(self) -> list[tuple[int, int]]:
        return [(g.start_beat, g.beats) for g in self.grid]


def grid_slots(slots) -> list[GridSlot]:
    n = len(slots)
    return [
        GridSlot(index=i, start_beat=s.start_beat, beats=s.beats, seconds=round(s.seconds, 2),
                 energy=round(s.energy, 2), role_hint="hook" if i == 0 else "closer" if i == n - 1 else "")
        for i, s in enumerate(slots)
    ]


def request_text(brief: Brief, grid: list[GridSlot], cards: list[StoryboardCard]) -> str:
    total = sum(g.seconds for g in grid)
    payload = {
        "brief": {
            "intent": brief.intent.strip() or "A highlights montage of these clips.",
            "format": "vertical Short (9:16)" if brief.format == "short" else "horizontal full-song video (16:9)",
            "length_seconds": round(total, 1),
        },
        "slots": [g.model_dump() for g in grid],
        "storyboard": [
            {"id": c.id, "file": c.file, "duration_s": c.duration, "captured": c.captured, "gps": c.gps,
             "slow_motion": c.slowmo > 1, **c.description.model_dump()}
            for c in cards
        ],
    }
    return json.dumps(payload, indent=1, ensure_ascii=False)


def validate(sl: ShotList, grid: list[GridSlot], cards: list[StoryboardCard]) -> tuple[ShotList, list[str]]:
    ids = {c.id for c in cards}
    seen: set[int] = set()
    picks, warnings = [], []
    for p in sl.picks:
        if not 0 <= p.slot < len(grid):
            warnings.append(f"dropped a pick for slot {p.slot}: there are {len(grid)} slots")
        elif p.clip not in ids:
            warnings.append(f"slot {p.slot}: unknown clip {p.clip!r}, the planner will choose")
        elif p.slot in seen:
            warnings.append(f"slot {p.slot}: picked twice, kept the first")
        else:
            seen.add(p.slot)
            picks.append(p)
    for i in range(len(grid)):
        if i not in seen:
            warnings.append(f"slot {i}: no pick, the planner will choose")
    return sl.model_copy(update={"picks": sorted(picks, key=lambda p: p.slot)}), warnings


def make(brief: Brief, song: str, slots, cards: list[StoryboardCard], llm: ShotLLM) -> ShotListFile:
    grid = grid_slots(slots)
    raw = llm.pick_shots(request_text(brief, grid, cards))
    cleaned, warnings = validate(raw, grid, cards)
    return ShotListFile(
        provider=llm.name, model=llm.model, created=datetime.now(UTC).isoformat(timespec="seconds"),
        song=song, grid=grid, clips={c.id: c.media_id for c in cards}, shotlist=cleaned, warnings=warnings,
    )


def load(path: Path) -> ShotListFile | None:
    return ShotListFile.model_validate_json(path.read_text()) if path.exists() else None
