"""AI steps for an episode, through the provider layer (Grok by default for shows, Claude also works):

  prep      before the edit: the on-screen episode title when job.yaml has none, and a time for each
            cut-in that has no `at:` (from the transcript, the grab itself and its `about:` note)
  metadata  after the edit: YouTube title options, description with an "In this video:" chapter
            list, tags and thumbnail words, written in the show's voice from past episodes

The show's voice comes from shows/<show>/examples.yaml: titles, descriptions and chapters of past
episodes (`vf show examples <show> --playlist <url>` builds it from YouTube). Without a provider the
job still finishes: unplaced cut-ins try a text match of `about:`, metadata falls back to a template.
"""

from __future__ import annotations

import io
from pathlib import Path

import yaml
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


class Prep(BaseModel):
    screen_title: str | None = Field(
        description="on-screen episode title when asked for (topics joined by ' / ', under 60 characters), else null")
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


PREP_SYSTEM = """You prepare a talking-head episode recorded on a mountain-bike ride for its edit.
You get the transcript as one line per sentence, each starting with its time in seconds on the master
clock, and possibly a list of cut-ins (screen grabs, photos, screen recordings) with file names, notes
and the images themselves.

screen_title: only when the request asks for one. It is the line under the show name on the title
card, e.g. "Global Developer Collective" or "Managed CDN / Redirects / AEM 6.6": the episode's two to
four main topics in the order discussed, joined by " / ", named the way the speaker names them,
under 60 characters, no episode number. Otherwise null.

placements: for each listed cut-in, the time of the sentence where the speaker starts talking about
what it shows (the bracketed time at the start of that line), so it appears as the topic comes up.
- Never place one inside the "keep clear" windows: the title card and things already on screen.
- Keep cut-ins at least 8 seconds apart unless they show the same moment.
- They are listed in the order the host expects them to appear. When the transcript does not settle
  where one goes, keep that order: put it after the previous cut-in's topic and before the next one's.
- If nothing matches, place it where it fits the topic best and say so in the reason.
Return an empty list when there are no cut-ins."""

META_SYSTEM = """You write the YouTube packaging for one episode of a video podcast recorded on a
mountain-bike ride. Write in the host's own voice, learned from the past episodes below: first person,
energetic, specific, generous with exclamation marks when the host is, plain words, no marketing
filler, no hashtags, no emoji unless the examples use them. Never invent facts, names, dates or links;
use only what the transcript, the host's notes and the provided links say.

- titles: 3 options under 100 characters in the style of the past titles. Front-load the topic people
  search for; a playful hook or a "(from a mountain bike)"-style aside is on brand.
- description: the house format from the examples: a short lead (one to three sentences) about the
  episode, then the topics as a short "Discussing:" bullet list, each provided link on the bullet it
  belongs to. Keep it about as long as the past descriptions (the request gives their typical
  length; never more than double). Do NOT include the chapter list; it is appended separately under
  "In this video:".
- Use the host's own words for products and ideas. Do not coin labels he did not use (for example,
  don't call something "X 2.0" unless he did).
- chapters: 4-10 on the OUTPUT clock. The first at 0 ("Intro" or the opening topic). Each at least 20
  seconds long. Titles under 50 characters, in the style of the past chapter lists.
- tags: 8-15 search tags.
- thumbnail_text: 2-5 words in capitals' spirit (the renderer upper-cases them)."""


# ------------------------------------------------------------------ helpers


def sentences(words: list, max_words: int = 28, gap: float = 1.2) -> list[tuple[float, str]]:
    """Word-timed sentences: (start, text). Whisper's segments run ~30 s, too coarse to place a grab."""
    out, cur = [], []
    for w in words:
        if cur and (w.start - cur[-1].end > gap or len(cur) >= max_words):
            out.append((cur[0].start, " ".join(x.text for x in cur)))
            cur = []
        cur.append(w)
        if w.text.endswith((".", "?", "!")):
            out.append((cur[0].start, " ".join(x.text for x in cur)))
            cur = []
    if cur:
        out.append((cur[0].start, " ".join(x.text for x in cur)))
    return out


def _transcript_text(tr: Transcript, plan: EditPlan | None = None, words: list | None = None) -> str:
    lines = []
    for t, text in sentences(words if words is not None else tr.words):
        if plan is None:
            lines.append(f"[{t:.1f}] {text}")
        else:
            o = plan.m2o(t)
            if o is not None:
                lines.append(f"[{mmss(o)} = {o:.0f}s] {text}")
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


def _video_still(path: Path, at: float = 2.0) -> bytes | None:
    """First useful frame of a screen recording, so the model can see what it shows."""
    from .. import ffmpeg

    try:
        proc = ffmpeg.run(["-ss", f"{at:.2f}", "-i", str(path), "-frames:v", "1", "-vf", "scale=768:-2",
                           "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "4", "-"], capture=True)
        return proc.stdout or None
    except ffmpeg.FFmpegError:
        return None


def examples(ep: Episode, n: int = 8) -> str:
    """Past episodes from shows/<show>/examples.yaml, newest first, as prompt text."""
    path = ep.show.root / "examples.yaml"
    if not path.is_file():
        return "(no past episodes on file)"
    items = (yaml.safe_load(path.read_text()) or {}).get("episodes", [])
    # only episodes published before this one was recorded: re-running an old episode must not hand the
    # model its own published description
    cutoff = (ep.job.date or "").replace("-", "")
    if cutoff:
        items = [it for it in items if (it.get("date") or "") < cutoff]
    items = items[:n]
    out = []
    for it in items:
        ch = "\n".join(f"{mmss(c['at'])} {c['title']}" for c in it.get("chapters", []))
        out.append(f"### {it.get('date', '')}: {it['title']}\n{it.get('description', '').strip()}"
                   + (f"\nIn this video:\n{ch}" if ch else ""))
    return "\n\n".join(out)


def _typical_length(ep: Episode) -> int:
    path = ep.show.root / "examples.yaml"
    if not path.is_file():
        return 600
    lens = sorted(len(it.get("description") or "") for it in (yaml.safe_load(path.read_text()) or {}).get("episodes", [])
                  if it.get("description"))
    return lens[len(lens) // 2] if lens else 600


def provider_for(ep: Episode):
    cfg = ep.show.ai
    if not cfg.provider:
        return None, "no AI provider set (show.yaml or job.yaml `ai: {provider: cursor|grok|claude}`)"
    from ..llm import LLMError, get_provider

    try:
        return get_provider(cfg.provider, cfg.model, cfg.effort), ""
    except LLMError as e:
        return None, str(e)


# ------------------------------------------------------------------ calls


def needs_prep(ep: Episode) -> tuple[bool, list[int]]:
    unplaced = [i for i, ins in enumerate(ep.job.inserts) if ins.at in (None, "", "auto")]
    return (not ep.job.title.strip()), unplaced


def _body_and_keep_clear(ep: Episode, tr: Transcript) -> tuple[list, list[str]]:
    """The words the episode keeps (slate chatter dropped), and windows already taken on screen."""
    from .anchors import AnchorError, resolve
    from .plan import slate_bounds

    words = tr.words
    i0, i1 = slate_bounds(words)
    body = words[i0 : i1 + 1]
    keep = []
    if body and ep.show.title_card:
        tc = ep.show.title_card
        t = body[0].start - ep.job.trim.head + tc.start
        keep.append(f"[{t:.1f} - {t + tc.duration + 1.0:.1f}] the title card")
    prev = body[0].start if body else 0.0
    for i, ins in enumerate(ep.job.inserts):
        try:
            m = resolve(ins.at, words, after=prev)
        except AnchorError:
            continue
        if m is None:
            continue
        label = " / ".join(ins.card.lines) if ins.card else (ins.about or ins.file or f"cut-in {i}")
        keep.append(f"[{m:.1f} - {m + ins.duration:.1f}] already placed: {label}")
        prev = m
    return body, keep


def prep(ep: Episode, tr: Transcript, provider) -> Prep:
    want_title, todo = needs_prep(ep)
    images, listing = [], []
    for i in todo:
        ins = ep.job.inserts[i]
        label = ins.file or " / ".join(ins.card.lines if ins.card else [])
        line = f"{i}: {label}" + (f" — {ins.about}" if ins.about else "")
        if ins.file:
            p = ep.resolve(ins.file)
            jpeg = _thumb(p) if p.suffix.lower() in IMAGE_EXT else _video_still(p, ins.src_in + 2)
            if jpeg:
                images.append(jpeg)
                line += f" (image {len(images)})"
        listing.append(line)
    body, keep_clear = _body_and_keep_clear(ep, tr)
    text = (f"Show: {ep.show.name}\nEpisode: {ep.job.episode}\nHost notes: {ep.job.notes or '(none)'}\n\n"
            f"screen_title wanted: {'yes' if want_title else 'no (return null)'}\n\n"
            + ("Cut-ins, in the order expected (images above, in order):\n" + "\n".join(listing)
               if listing else "Cut-ins: none")
            + ("\n\nKeep clear (master-clock seconds):\n" + "\n".join(keep_clear) if keep_clear else "")
            + "\n\nTranscript, one sentence per line (master-clock seconds):\n" + _transcript_text(tr, words=body))
    try:
        res: Prep = provider.structured(PREP_SYSTEM, text, Prep, images=images, effort="medium")
    except Exception:
        if not images:
            raise
        res = provider.structured(PREP_SYSTEM, text, Prep, images=None, effort="medium")
    valid = set(todo)
    res.placements = [p.model_copy(update={"at": max(0.0, min(p.at, tr.duration))})
                      for p in res.placements if p.index in valid]
    if not want_title:
        res.screen_title = None
    return res


def metadata(ep: Episode, tr: Transcript, plan: EditPlan, provider) -> Metadata:
    job, show = ep.job, ep.show
    text = (f"# Past episodes of {show.name} ({show.channel}), newest first\n\n{examples(ep)}\n\n"
            f"Typical description length in the past episodes: {_typical_length(ep)} characters.\n\n"
            f"# This episode\nEpisode number: {job.episode}\nOn-screen title: {job.title or plan.screen_title}\n"
            f"Recorded: {job.date}\nHost notes: {job.notes or '(none)'}\nLinks to place in the description:\n"
            + ("\n".join(f"- {u}" for u in job.links) or "(none)")
            + f"\n\nVideo length {mmss(plan.duration)} ({plan.duration:.0f}s); the intro runs to "
              f"{plan.body_start:.0f}s.\n\n# Transcript (OUTPUT-clock times)\n" + _transcript_text(tr, plan))
    meta: Metadata = provider.structured(META_SYSTEM, text, Metadata, effort="medium")
    # YouTube only shows chapters that start at 0:00 and run >= 10 s each
    chs = sorted((c for c in meta.chapters if 0 <= c.at < plan.duration - 10), key=lambda c: c.at)
    if chs and chs[0].at > 0:
        chs[0] = chs[0].model_copy(update={"at": 0.0}) if chs[0].at < 20 else chs[0]
        if chs[0].at > 0:
            chs.insert(0, Chapter(at=0.0, title="Intro"))
    keep = []
    for c in chs:
        if not keep or c.at - keep[-1].at >= 10:
            keep.append(c)
    meta.chapters = keep
    return meta


def fallback_metadata(ep: Episode, plan: EditPlan) -> Metadata:
    job, show = ep.job, ep.show
    screen = job.title or plan.screen_title or ""
    ep_label = f"Ep {job.episode}: " if job.episode is not None else ""
    title = f"{show.name} {ep_label}{screen}".strip()
    body = (job.notes.strip() + "\n\n" if job.notes.strip() else "") + "\n".join(f"* {u}" for u in job.links)
    # chapters from cut-ins you described (`about:`) and title-style cards; file names make bad chapters
    described = {f"ins{i}" for i, ins in enumerate(job.inserts) if ins.about}
    chapters = [Chapter(at=0, title="Intro")]
    for o in sorted(plan.overlays, key=lambda o: o.out0):
        named = o.id in described or (o.id.startswith("card") and o.kind == "title")
        if named and o.out0 - chapters[-1].at >= 30:
            chapters.append(Chapter(at=round(o.out0), title=o.label.split(" / ")[0][:48]))
    words = screen.split(" / ")[0].strip() if screen else show.name
    return Metadata(titles=[title], description=body, chapters=chapters if len(chapters) >= 3 else [],
                    tags=[show.name, *[t.strip() for t in screen.split("/") if t.strip()]],
                    thumbnail_text=words[:40])


def youtube_md(ep: Episode, meta: Metadata, source: str) -> str:
    ch = "\n".join(f"{mmss(c.at)} {c.title}" for c in sorted(meta.chapters, key=lambda c: c.at))
    footer = ep.show.description_footer.strip()
    parts = [f"<!-- written by {source}; edit freely before upload -->", "# Title options", ""]
    parts += [f"{i}. {t}" for i, t in enumerate(meta.titles, 1)]
    parts += ["", "# Description (paste as is)", "", meta.description.strip()]
    if ch:
        parts += ["", "In this video:", ch]
    if footer:
        parts += ["", footer]
    parts += ["", "# Tags", "", ", ".join(meta.tags), "", "# Thumbnail text", "", meta.thumbnail_text, ""]
    return "\n".join(parts)


# ------------------------------------------------------------------ examples from YouTube


def fetch_examples(playlist: str, out: Path, limit: int = 30, log=print) -> int:
    """Titles, descriptions and chapters of a playlist's videos -> examples.yaml (newest first)."""
    import yt_dlp

    opts = {"quiet": True, "skip_download": True, "ignoreerrors": True, "noprogress": True,
            "playlistend": limit, "no_warnings": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(playlist, download=False)
    eps = []
    for e in (info or {}).get("entries") or []:
        if not e:
            continue
        chapters = [{"at": float(c["start_time"]), "title": c["title"]} for c in e.get("chapters") or []
                    if not c["title"].startswith("<Untitled")]
        eps.append({"date": e.get("upload_date"), "title": e.get("title"), "url": e.get("webpage_url"),
                    "duration": e.get("duration"), "description": e.get("description") or "",
                    "chapters": chapters, "tags": e.get("tags") or []})
    eps.sort(key=lambda d: d.get("date") or "", reverse=True)
    out.write_text(yaml.safe_dump({"source": playlist, "episodes": eps}, sort_keys=False, allow_unicode=True,
                                  width=110))
    log(f"{len(eps)} episodes -> {out}")
    return len(eps)
