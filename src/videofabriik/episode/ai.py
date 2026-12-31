"""AI steps for an episode, through the same provider layer as the montage (Claude or Grok):

  place     cut-ins with no `at:` get a time from the transcript and what the grab shows
  metadata  YouTube title options, description, chapters, tags, thumbnail words

Both are optional. Without a provider (or credentials) the job still finishes: unplaced cut-ins try
a plain text match of `about:` against the transcript, and metadata falls back to a template.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from .discover import IMAGE_EXT
from .plan import EditPlan
from .spec import Episode
from .transcribe import Transcript, mmss


class Placement(BaseModel):
    index: int = Field(description="the cut-in's index from the list")
    at: float = Field(description="master-clock seconds where the cut-in should appear")
    reason: str


class Placements(BaseModel):
    placements: list[Placement]


class Chapter(BaseModel):
    at: float = Field(description="seconds on the OUTPUT clock (as given in the transcript)")
    title: str


class Metadata(BaseModel):
    titles: list[str] = Field(description="3 YouTube title options, best first")
    description: str = Field(description="YouTube description body, without the chapter list")
    chapters: list[Chapter]
    tags: list[str]
    thumbnail_text: str = Field(description="2-5 punchy words for the thumbnail")


PLACE_SYSTEM = """You place screen grabs, photos and screen recordings into a talking-head video
recorded on a bike ride. You get the transcript with times, and a numbered list of cut-ins with
their file names, notes and (when available) the images themselves.

For each cut-in, choose the moment the speaker starts talking about what it shows, so it appears
as the topic comes up. Return a time from the transcript (seconds, the master clock), never one
outside it. Two cut-ins should not land within 8 seconds of each other unless they are clearly
about the same moment. If nothing in the transcript matches a cut-in, place it where it fits the
topic best and say so in the reason."""

META_SYSTEM = """You write the YouTube packaging for one episode of a video podcast recorded on a
mountain-bike ride. Match the show's voice from the notes and example: first person, warm, a bit
playful, specific. Never invent facts, names, dates or links; use only what the transcript, notes
and links say.

- titles: 3 options under 90 characters, front-load the most searchable topic. Exclamation marks
  are on brand but not mandatory.
- description: 2-4 short paragraphs or a lead line plus a "Discussing:" bullet list, with each
  provided link placed next to the topic it belongs to. No hashtags, no chapter list (that is
  added separately).
- chapters: 4-10 chapters on the OUTPUT clock. The first must be at 0. Each at least 20 seconds
  long. Titles under 50 characters.
- tags: 8-15 search tags.
- thumbnail_text: 2-5 words."""


def _transcript_text(tr: Transcript, plan: EditPlan | None = None) -> str:
    lines = []
    for s in tr.segments:
        if plan is None:
            lines.append(f"[{s.start:.1f}] {s.text}")
        else:
            o = plan.m2o(s.start)
            if o is not None:
                lines.append(f"[{mmss(o)} = {o:.0f}s] {s.text}")
    return "\n".join(lines)


def _thumb(path: Path, size: int = 768) -> bytes | None:
    if path.suffix.lower() not in IMAGE_EXT:
        return None
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=82)
            return buf.getvalue()
    except OSError:
        return None


def provider_for(ep: Episode):
    cfg = ep.show.ai
    if not cfg.provider:
        return None, "no AI provider set (show.yaml or job.yaml `ai: {provider: claude|grok}`)"
    from ..llm import LLMError, get_provider

    try:
        return get_provider(cfg.provider, cfg.model, cfg.effort), ""
    except LLMError as e:
        return None, str(e)


def place(ep: Episode, tr: Transcript, provider) -> dict[int, float]:
    todo = [(i, ins) for i, ins in enumerate(ep.job.inserts) if ins.at in (None, "", "auto")]
    if not todo:
        return {}
    images, listing = [], []
    for i, ins in todo:
        label = ins.file or " / ".join(ins.card.lines if ins.card else [])
        line = f"{i}: {label}" + (f" — {ins.about}" if ins.about else "")
        if ins.file and (jpeg := _thumb(ep.resolve(ins.file))):
            images.append(jpeg)
            line += f" (image {len(images)} above)"
        listing.append(line)
    text = (f"Episode: {ep.job.title}\nNotes: {ep.job.notes}\n\nCut-ins:\n" + "\n".join(listing)
            + "\n\nTranscript (master-clock seconds):\n" + _transcript_text(tr))
    res: Placements = provider.structured(PLACE_SYSTEM, text, Placements, images=images, effort="medium")
    valid = {i for i, _ in todo}
    return {p.index: max(0.0, min(p.at, tr.duration)) for p in res.placements if p.index in valid}


def metadata(ep: Episode, tr: Transcript, plan: EditPlan, provider) -> Metadata:
    job, show = ep.job, ep.show
    text = (f"Show: {show.name} ({show.channel})\nEpisode: {job.episode}\nOn-screen title: {job.title}\n"
            f"Date: {job.date}\nNotes from the host: {job.notes or '(none)'}\nLinks:\n"
            + "\n".join(f"- {u}" for u in job.links)
            + f"\n\nVideo length: {mmss(plan.duration)} ({plan.duration:.0f}s); the intro runs to "
              f"{plan.body_start:.0f}s.\n\nTranscript (OUTPUT-clock times):\n" + _transcript_text(tr, plan))
    return provider.structured(META_SYSTEM, text, Metadata, effort="medium")


def fallback_metadata(ep: Episode, plan: EditPlan) -> Metadata:
    job, show = ep.job, ep.show
    ep_label = f"Ep {job.episode}: " if job.episode is not None else ""
    title = f"{show.name} {ep_label}{job.title}".strip()
    body = (job.notes.strip() + "\n\n" if job.notes.strip() else "") + "\n".join(f"* {u}" for u in job.links)
    # chapters from cut-ins you described (`about:`) and title-style cards; file names make bad chapters
    described = {f"ins{i}" for i, ins in enumerate(job.inserts) if ins.about}
    chapters = [Chapter(at=0, title="Intro")]
    for o in sorted(plan.overlays, key=lambda o: o.out0):
        named = o.id in described or (o.id.startswith("card") and o.kind == "title")
        if named and o.out0 - chapters[-1].at >= 30:
            chapters.append(Chapter(at=round(o.out0), title=o.label.split(" / ")[0][:48]))
    words = job.title.split(" / ")[0].strip() if job.title else show.name
    return Metadata(titles=[title], description=body, chapters=chapters if len(chapters) >= 3 else [],
                    tags=[show.name, *[t.strip() for t in job.title.split("/") if t.strip()]],
                    thumbnail_text=words[:40])


def youtube_md(ep: Episode, meta: Metadata, source: str) -> str:
    ch = "\n".join(f"{mmss(c.at)} {c.title}" for c in sorted(meta.chapters, key=lambda c: c.at))
    footer = ep.show.description_footer.strip()
    parts = [f"<!-- written by {source}; edit freely before upload -->", "# Title options", ""]
    parts += [f"{i}. {t}" for i, t in enumerate(meta.titles, 1)]
    parts += ["", "# Description", "", meta.description.strip()]
    if ch:
        parts += ["", ch]
    if footer:
        parts += ["", footer]
    parts += ["", "# Tags", "", ", ".join(meta.tags), "", "# Thumbnail text", "", meta.thumbnail_text, ""]
    return "\n".join(parts)
