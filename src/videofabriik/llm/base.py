"""The contract every AI backend fills: shot descriptions in, shot lists out.

This is layers 2 and 3 of docs/EDITING-GUIDE.md section 3. The prompts and schemas live here and
are shared, so Claude and Grok answer exactly the same question in exactly the same shape, and
their results are directly comparable. An adapter (llm/claude.py, llm/cursor.py, llm/grok.py) only translates
transport: how frames become image parts, and how the schema becomes structured output.
"""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, Field


class LLMError(RuntimeError):
    pass


# ---------------------------------------------------------------- layer 2: shot storyboard

class Highlight(BaseModel):
    start: float = Field(description="seconds from the start of the clip")
    end: float = Field(description="seconds from the start of the clip")
    what: str = Field(description="what happens in this moment, a few words")


class ShotDescription(BaseModel):
    caption: str = Field(description="one sentence: who is doing what, where")
    activity: str = Field(description="2-6 word label for the activity, e.g. 'cartwheels at the town hall'")
    place: str = Field(description="where this is, as specific as the evidence allows")
    subjects: str = Field(description="who or what is in frame, e.g. 'one girl', 'crowd', 'no people'")
    action_level: int = Field(description="1 = still, 5 = intense action")
    visual_appeal: int = Field(description="1 = forgettable, 5 = striking image")
    hook_potential: int = Field(description="1-5: how likely this stops a scroll in the first second")
    mood: str = Field(description="one or two words")
    highlights: list[Highlight] = Field(description="the best moments inside the clip, best first")
    issues: list[str] = Field(description="problems an editor should know: shaky, dark, blurry, blocked view...")


CAPTION_SYSTEM = """\
You are an assistant editor logging footage for a short, vertical social-media montage.
You get a few frames from one phone clip, each labeled with its time in seconds, plus metadata
(duration, capture time, GPS, slow-motion, measured motion). Describe the clip for the editor who
will pick highlights:
- Be concrete and visual. Describe only what the frames show; don't invent details.
- Use the GPS and capture time as hints for the place when they fit what you see.
- Don't identify real people by name; describe them generically ("one girl", "two adults").
- highlights: the moments worth showing, with start/end times inside the clip, best first.
  Use the frame times to place them; give at least one.
- Ratings are integers from 1 to 5.
"""


# ---------------------------------------------------------------- layer 3: shot list

class ShotPick(BaseModel):
    slot: int = Field(description="slot index, 0-based")
    clip: str = Field(description="clip id from the storyboard, e.g. 'c07'")
    role: Literal["hook", "highlight", "hero", "closer"]
    start_hint: float | None = Field(description="seconds into the clip where this shot should start, or null")
    on_screen_text: str | None = Field(description="optional short text (max 4 words) for this shot, or null")
    reason: str = Field(description="one sentence on why this clip goes here")


class ShotList(BaseModel):
    title: str | None = Field(description="optional on-screen title for the opening, max 5 words, or null")
    picks: list[ShotPick] = Field(description="exactly one pick per slot, in slot order")
    notes: str = Field(description="one or two sentences on the overall shape of the edit")


SHOTLIST_SYSTEM = """\
You are the editor of a vertical highlights Short (YouTube Shorts / Instagram Reels).
The music and the cut timing are already fixed: you get a slot grid, where each slot is one shot
with its length in beats and seconds. You also get the director's brief and a storyboard of the
available clips. Choose which clip fills each slot.

Rules:
1. Slot 0 is the hook: the most scroll-stopping shot, with a clear subject doing something.
   Never a crowd, a landscape or a static shot.
2. The montage says what the brief says. For a "things we did" highlights brief, each shot is one
   distinct experience: never put two shots of the same activity back to back, and cover every
   place the trip went.
3. After the hook, order the shots so the story reads: usually by time and place, with a hero
   moment around 60-80% of the way through, and a calm, resolving shot in the last slot.
4. Use each clip at most once. Only if there are fewer usable clips than slots may you reuse a
   clip, with a different highlight moment and never in consecutive slots.
5. Put slow-motion clips only in slots of 1.9 seconds or longer; they need time to read.
6. Avoid clips whose issues make them look bad (very shaky, dark, blurry) unless nothing else fits.
7. For each pick, set start_hint to the start of the clip's highlight that fits the slot length
   (the shot runs from start_hint for the slot's seconds), or null to let the editor choose.
8. on_screen_text: only where it helps the message, such as a place label when the location
   changes. Keep it to 4 words or fewer, and use it sparingly. Suggest one opening title in
   `title`, or null.
9. Return exactly one pick per slot, for slots 0 to N-1, in order.
"""


class ShotLLM(Protocol):
    """What the pipeline needs from an AI backend."""

    name: str
    model: str

    def describe_shot(self, frames: list[tuple[float, bytes]], context: str) -> ShotDescription:
        """frames: (seconds into the clip, JPEG bytes). context: metadata text for the clip."""
        ...

    def pick_shots(self, request: str) -> ShotList:
        """request: the brief, slot grid and storyboard, as JSON text."""
        ...

    def structured(self, system: str, text: str, schema: type, images: list[bytes] | None = None,
                   effort: str = "medium"):
        """Generic structured call (episode metadata, cut-in placement): returns a `schema` instance."""
        ...
