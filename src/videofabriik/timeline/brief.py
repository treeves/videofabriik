"""The edit brief: Tad's direction for a project, in work/<project>/brief.yaml.

See docs/EDITING-GUIDE.md section 4. `intent` is plain words. Today the planner doesn't read it,
but it's the instruction the shot-list LLM (guide section 3, layer 3) will get, so it lives with
the project from the start.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class Pacing(BaseModel):
    beats: list[int] = Field(default_factory=lambda: [2, 4])  # normal shot lengths, in beats
    hold_beats: int = 8  # longest allowed shot


class AI(BaseModel):
    """Which backend describes the shots and picks the shot list (llm/). Personal projects default
    to Grok and business projects to Claude, by choice in each brief; vf flags can override."""

    provider: Literal["claude", "cursor", "grok"] = "claude"
    model: str | None = None  # None = the provider's default (claude-opus-5-6 / grok-4.7)
    effort: str | None = None  # shot-list reasoning effort; provider-specific values


class Brief(BaseModel):
    intent: str = ""
    format: Literal["short", "full"] = "short"
    preset: Literal["short-highlights", "story", "hype"] | None = None  # None: by format
    bars: int = 16
    pacing: Pacing = Field(default_factory=Pacing)
    hook: Literal["best", "first"] = "best"
    closer: Literal["calm", "any"] = "calm"
    moment_gap_minutes: float = 3.0
    ai: AI = Field(default_factory=AI)

    @property
    def resolved_preset(self) -> str:
        return self.preset or ("short-highlights" if self.format == "short" else "story")

    @classmethod
    def load(cls, path: Path) -> Brief:
        return cls.model_validate(yaml.safe_load(path.read_text()) or {})
