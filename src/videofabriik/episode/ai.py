"""AI steps for an episode, through the provider layer (Grok by default for shows, Claude also works):

  proofread after transcription (opt-in, `ai.proofread`): misheard names and terms fixed in place,
            word timings kept
  prep      before the edit: the on-screen episode title when job.yaml has none, and for each cut-in
            without `at:` the sentence it belongs to (or the stretch of talk it illustrates). The
            plan then finds it a clear spot; the model never does timing geometry.
  metadata  after the edit: YouTube title options, description with an "In this video:" chapter
            list, tags and thumbnail words, written in the show's voice from past episodes

The show's voice comes from shows/<show>/examples.yaml: titles, descriptions and chapters of past
episodes (`vf show examples <show> --playlist <url>` builds it from YouTube). Without a provider the
job still finishes: unplaced cut-ins try a text match of `about:`, metadata falls back to a template.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Literal

import yaml
from PIL import Image
from pydantic import BaseModel, Field

from .discover import IMAGE_EXT
from .plan import EditPlan, Placed, busy_windows, insert_index
from .spec import Episode
from .transcribe import Transcript, WordPatch, mmss, sentences


class Placement(BaseModel):
    index: int = Field(description="the cut-in's number from the list")
    mode: Literal["moment", "topic_span"] = Field(
        description="moment: the speaker says or points at what it shows; topic_span: it illustrates a "
                    "stretch of talk with no single spoken cue")
    sentence_id: int = Field(description="moment: the sentence (S12 -> 12) where the speaker starts on what it "
                                         "shows; topic_span: the first sentence of that stretch")
    end_sentence_id: int | None = Field(description="topic_span: the last sentence of that stretch; moment: null")
    reason: str


class Fix(BaseModel):
    sentence_id: int = Field(description="the sentence (S12 -> 12) the words are in")
    old: str = Field(description="the wrong words exactly as transcribed, one to six words")
    new: str = Field(description="what was actually said")


class Proofread(BaseModel):
    fixes: list[Fix]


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


PREP_SYSTEM = """You prepare one episode of a talking-head video show for its edit.
You get the transcript as numbered sentences ([S12 04:31-04:36] ...) with their times in the finished
video, what is already on screen, and possibly a list of cut-ins (screen grabs, photos, screen
recordings) with file names, notes and the images themselves.

screen_title: only when the request asks for one. It is the line under the show name on the title
card, e.g. "Global Developer Collective" or "Managed CDN / Redirects / AEM 6.6": the episode's two to
four main topics in the order discussed, joined by " / ", named the way the speaker names them,
under 60 characters, no episode number. When they do not fit, name fewer topics or use the short
form the speaker uses; never clip a name to its last word. Otherwise null.

placements: one per listed cut-in, by sentence number. The edit turns your pick into screen time and
moves the cut-in off anything already on screen (lines marked BUSY), so choose by content, not by
what looks free.
- mode "moment" when the speaker says or clearly refers to what the cut-in shows: sentence_id is the
  sentence where that starts, so it appears as the topic comes up. end_sentence_id is null.
- mode "topic_span" when it illustrates a stretch of talk with no single spoken cue (a screenshot of a
  feature discussed for a minute or two): sentence_id and end_sentence_id are the first and last
  sentences of the whole discussion of that topic, from where it starts, even when another cut-in
  sits inside it. The edit puts it early in that stretch, after the cut-in listed before it.
- They are listed in the order the host expects them to appear. When the transcript does not settle
  where one goes, keep that order: after the previous cut-in's topic and before the next one's.
- No words in the transcript match what it shows: that is a topic_span over the discussion it
  belongs to, never a moment.
- Say in the reason which words or topic you matched, or that nothing matched.
Return an empty list when there are no cut-ins."""

PROOF_SYSTEM = """You proofread a speech-to-text transcript of one episode of a talking-head video show,
before it becomes captions. Fix only words the recognizer clearly misheard: names of people, products,
companies, events and technical terms (check the glossary, people and links), and homophones that
make no sense where they are ("an experienced workspace" for the product "Experience Workspace").
- Never rephrase, fix grammar, drop filler words or change what the speaker meant.
- old: the wrong words copied exactly from that sentence (one to six words); new: what was said.
- When unsure, leave it. Return an empty list when nothing needs fixing."""

META_SYSTEM = """You write the YouTube packaging for one episode of a video show. Write in the
host's own voice, learned from the past episodes below and the show notes: first person,
energetic, specific, generous with exclamation marks when the host is, plain words, no marketing
filler, no hashtags, no emoji unless the examples use them. Never invent facts, names, dates or links;
use only what the transcript, the host's notes and the provided links say.

- titles: 3 options under 100 characters in the style of the past titles. Front-load the topic people
  search for.
- description: the house format the past descriptions and the show notes follow (lead, topic list,
  where the links go). Keep it about as long as the past descriptions (the request gives their
  typical length; never more than double). Do NOT include the chapter list; it is appended
  separately under "In this video:".
- Use the host's own words for products and ideas; do not coin labels the host did not use.
- chapters: 4-10 on the OUTPUT clock. The first at 0 ("Intro" or the opening topic). Each at least 20
  seconds long. Titles under 50 characters, in the style of the past chapter lists. A section card
  on screen marks a new topic: start a chapter at its time when it does.
- tags: 8-15 search tags.
- thumbnail_text: 2-5 words in capitals' spirit (the renderer upper-cases them)."""


# ------------------------------------------------------------------ helpers


def with_style(system: str, ep: Episode) -> str:
    """A generic system prompt plus what show.yaml says about this show (`ai.style`)."""
    style = ep.show.ai.style.strip()
    return f"{system}\n\nAbout this show:\n{style}" if style else system


def _transcript_text(tr: Transcript, plan: EditPlan) -> str:
    """One sentence per line on the OUTPUT clock, for the packaging call."""
    lines = []
    for s in sentences(tr.words):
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


def _video_still(path: Path, at: float = 2.0) -> bytes | None:
    """First useful frame of a screen recording, so the model can see what it shows."""
    from .. import ffmpeg

    try:
        proc = ffmpeg.run(["-ss", f"{at:.2f}", "-i", str(path), "-frames:v", "1", "-vf", "scale=768:-2",
                           "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "4", "-"], capture=True)
        return proc.stdout or None
    except ffmpeg.FFmpegError:
        return None


_CHAPTER_HEAD = re.compile(r"^\s*(in this video|chapters|timestamps)\s*:?\s*$", re.IGNORECASE)
_CHAPTER_LINE = re.compile(r"^\s*\(?\d{1,2}:\d{2}(:\d{2})?\)?\s*[-–—:]?\s+\S")


def _past_episodes(ep: Episode, n: int | None = None) -> list[dict]:
    """Past episodes from shows/<show>/examples.yaml, newest first, published before this one was recorded:
    re-running an old episode must not hand the model its own published description (or its length)."""
    path = ep.show.root / "examples.yaml"
    if not path.is_file():
        return []
    items = (yaml.safe_load(path.read_text()) or {}).get("episodes", []) or []
    cutoff = (ep.job.date or "").replace("-", "")
    if cutoff:
        items = [it for it in items if str(it.get("date") or "") < cutoff]
    return items[:n] if n else items


def description_body(text: str, footer: str = "", chapters: bool = False) -> str:
    """A published description without the show's footer and (unless `chapters`) its chapter lines:
    the part the model writes."""
    text = (text or "").strip()
    if footer.strip() and footer.strip() in text:
        text = text.replace(footer.strip(), "")
    lines = text.splitlines()
    if not chapters:
        lines = [ln for ln in lines if not (_CHAPTER_HEAD.match(ln) or _CHAPTER_LINE.match(ln))]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def examples(ep: Episode, n: int = 8) -> str:
    """Past episodes as prompt text: title, description, then the chapter list YouTube parsed (the
    description's own copy of it left out, so it is not there twice)."""
    out = []
    for it in _past_episodes(ep, n):
        ch = "\n".join(f"{mmss(c['at'])} {c['title']}" for c in it.get("chapters", []))
        body = description_body(it.get("description", ""), ep.show.description_footer, chapters=not ch)
        out.append(f"### {it.get('date', '')}: {it['title']}\n{body}" + (f"\nIn this video:\n{ch}" if ch else ""))
    return "\n\n".join(out) or "(no past episodes on file)"


def _typical_length(ep: Episode) -> int:
    """Median length of past description bodies (chapters and footer left out, later episodes excluded)."""
    lens = sorted(len(b) for b in (description_body(it.get("description", ""), ep.show.description_footer)
                                   for it in _past_episodes(ep)) if b)
    return lens[len(lens) // 2] if lens else 600


def ai_ready(ep: Episode) -> bool:
    """A provider is set and its credentials are present (without starting it). In stage keys, so a
    job that ran without a key redoes its AI steps once the key is there."""
    cfg = ep.show.ai
    if not cfg.provider:
        return False
    import importlib

    try:
        return bool(importlib.import_module(f"videofabriik.llm.{cfg.provider}").has_credentials())
    except (ImportError, AttributeError):
        return False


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


def insert_key(ep: Episode, i: int) -> str:
    """What the AI's pick for inserts[i] depends on: the grab itself and what you said about it. Not its
    place in the list, size or duration, so reordering, resizing or pinning others keeps it."""
    ins = ep.job.inserts[i]
    st = None
    if ins.file:
        f = ep.resolve(ins.file)
        st = [f.stat().st_size, int(f.stat().st_mtime)] if f.is_file() else None
    raw = json.dumps([ins.file, st, ins.about, ins.card.model_dump() if ins.card else None, ins.src_in],
                     sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _label(ins) -> str:
    return ins.file or " / ".join(ins.card.lines if ins.card else [])


def kept_sentences(tr: Transcript, base: EditPlan) -> list:
    """Sentences of the words the edit keeps, numbered from 0, with their output-clock times."""
    words = [w for w in tr.words if base.m2o(w.start) is not None]
    out = []
    for s in sentences(words):
        out.append((s, base.m2o_snap(s.start), base.m2o_snap(s.end)))
    return out


def prep(ep: Episode, tr: Transcript, provider, base: EditPlan, todo: list[int] | None = None,
         want_title: bool | None = None, earlier: dict[int, dict] | None = None,
         log=None) -> tuple[str | None, dict[int, dict]]:
    """Ask the model for the on-screen title and where each cut-in in `todo` belongs.

    `base` is the timeline without those cut-ins (plan.build_base), so the model sees the real screen
    times and what is already on screen. `earlier` holds picks kept from a previous run, shown as on
    screen. Returns (screen_title or None, {index: {mode, m0, m1, sentence, end_sentence, reason}})
    with master-clock times, which stay valid when pace, trim or the intro change."""
    log = log or (lambda m: None)
    w_title, unplaced = needs_prep(ep)
    want_title = w_title if want_title is None else want_title
    todo = unplaced if todo is None else todo
    images, listing = [], []
    for i in todo:
        ins = ep.job.inserts[i]
        line = f"{i}: {_label(ins)}" + (f" — {ins.about}" if ins.about else "")
        if ins.file:
            f = ep.resolve(ins.file)
            jpeg = _thumb(f) if f.suffix.lower() in IMAGE_EXT else _video_still(f, ins.src_in + 2)
            if jpeg:
                images.append(jpeg)
                line += f" (image {len(images)})"
        listing.append(line)
    busy = list(busy_windows(base))
    for i, e in (earlier or {}).items():
        t = base.m2o_snap(e["m0"])
        busy.append((t, t + ep.job.inserts[i].duration, f"cut-in {i} (placed earlier): {_label(ep.job.inserts[i])}"))
    busy.sort()
    sents = kept_sentences(tr, base)
    lines = []
    for s, o0, o1 in sents:
        hit = next((lab for b0, b1, lab in busy if o0 < b1 and b0 < o1), None)
        lines.append(f"[S{s.id} {mmss(o0)}-{mmss(o1)}{' BUSY: ' + hit if hit else ''}] {s.text}")
    text = (f"Show: {ep.show.name}\nEpisode: {ep.job.episode}\nHost notes: {ep.job.notes or '(none)'}\n\n"
            f"screen_title wanted: {'yes' if want_title else 'no (return null)'}\n\n"
            + ("Cut-ins to place, in the order expected (images attached, in order):\n" + "\n".join(listing)
               if listing else "Cut-ins: none")
            + "\n\nAlready on screen (times in the finished video):\n"
            + ("\n".join(f"{mmss(b0)}-{mmss(b1)} {lab}" for b0, b1, lab in busy) or "(nothing)")
            + f"\n\nTranscript, one sentence per line (the intro runs to {mmss(base.body_start)}):\n"
            + "\n".join(lines))
    system = with_style(PREP_SYSTEM, ep)
    try:
        res: Prep = provider.structured(system, text, Prep, images=images, effort="medium")
    except Exception as e:  # providers share no error base: retry once without the pictures
        if not images:
            raise
        log(f"   {provider.name} failed with the grabs attached ({e}); asking again without images")
        res = provider.structured(system, text, Prep, images=None, effort="medium")
    by_id = {s.id: s for s, _, _ in sents}
    out: dict[int, dict] = {}
    for pl in res.placements:
        if pl.index not in todo or pl.index in out:
            continue
        s0 = by_id.get(pl.sentence_id)
        if s0 is None:
            log(f"   {provider.name} put cut-in {pl.index} at S{pl.sentence_id}, which is not a sentence; ignored")
            continue
        s1 = by_id.get(pl.end_sentence_id) if pl.mode == "topic_span" and pl.end_sentence_id is not None else None
        if s1 is not None and s1.id < s0.id:
            s0, s1 = s1, s0
        mode = "topic_span" if s1 is not None and s1.id > s0.id else "moment"
        out[pl.index] = {"mode": mode, "m0": s0.start, "m1": s1.end if mode == "topic_span" else None,
                         "sentence": s0.id, "end_sentence": s1.id if mode == "topic_span" else None,
                         "reason": pl.reason}
    title = (res.screen_title or "").strip() or None if want_title else None
    return title, out


def to_placed(entries: dict) -> dict[int, Placed]:
    """placed.json's placements -> what plan.finalize takes (old files stored a bare master time)."""
    out = {}
    for k, v in (entries or {}).items():
        out[int(k)] = Placed(m0=float(v)) if isinstance(v, (int, float)) else Placed(
            mode=v.get("mode", "moment"), m0=v["m0"], m1=v.get("m1"))
    return out


def proofread(ep: Episode, tr: Transcript, provider) -> tuple[list[WordPatch], list[str]]:
    """Ask the model for misheard words. Returns word patches (by index into tr.words) and the fixes it
    gave that did not match the transcript, for the log."""
    words = tr.words
    sents = sentences(words)
    people = [p.name for p in ep.show.people.values()]
    text = (f"Show: {ep.show.name}\nGlossary: {', '.join(ep.show.glossary) or '(none)'}\n"
            f"People: {', '.join(people) or '(none)'}\nHost notes: {ep.job.notes or '(none)'}\n"
            f"Links: {', '.join(ep.job.links) or '(none)'}\n\nTranscript, one sentence per line:\n"
            + "\n".join(f"[S{s.id}] {s.text}" for s in sents))
    res: Proofread = provider.structured(with_style(PROOF_SYSTEM, ep), text, Proofread, effort="medium")
    from .transcribe import _norm

    patches, missed = [], []
    for fx in res.fixes:
        if not (0 <= fx.sentence_id < len(sents)) or not fx.old.strip() or fx.old.strip() == fx.new.strip():
            missed.append(f"S{fx.sentence_id}: {fx.old!r} -> {fx.new!r}")
            continue
        s = sents[fx.sentence_id]
        want = [t for t in (_norm(x) for x in fx.old.split()) if t]
        toks = [_norm(words[k].text) for k in range(s.w0, s.w1 + 1)]
        at = next((k for k in range(len(toks) - len(want) + 1) if toks[k : k + len(want)] == want), None)
        if not want or at is None:
            missed.append(f"S{fx.sentence_id}: {fx.old!r} -> {fx.new!r} (not in that sentence)")
            continue
        patches.append(WordPatch(w0=s.w0 + at, w1=s.w0 + at + len(want) - 1, old=fx.old, new=fx.new))
    return patches, missed


def metadata(ep: Episode, tr: Transcript, plan: EditPlan, provider) -> Metadata:
    job, show = ep.job, ep.show
    marks = []
    for o in sorted(plan.overlays, key=lambda o: o.out0):
        if o.id.startswith("card") and o.kind in ("title", "card"):
            marks.append(f"{mmss(o.out0)} section card: {' / '.join(o.lines) or o.label}")
        elif insert_index(o.id) is not None:
            marks.append(f"{mmss(o.out0)} cut-in: {o.label}")
    text = (f"# Past episodes of {show.name} ({show.channel}), newest first\n\n{examples(ep)}\n\n"
            f"Typical description length in the past episodes: {_typical_length(ep)} characters.\n\n"
            f"# This episode\nEpisode number: {job.episode}\nOn-screen title: {job.title or plan.screen_title}\n"
            f"Recorded: {job.date}\nHost notes: {job.notes or '(none)'}\nLinks to place in the description:\n"
            + ("\n".join(f"- {u}" for u in job.links) or "(none)")
            + f"\n\nVideo length {mmss(plan.duration)} ({plan.duration:.0f}s); the intro runs to "
              f"{plan.body_start:.0f}s.\n\n"
            + ("# On screen (OUTPUT clock)\n" + "\n".join(marks) + "\n\n" if marks else "")
            + "# Transcript (OUTPUT-clock times)\n" + _transcript_text(tr, plan))
    meta: Metadata = provider.structured(with_style(META_SYSTEM, ep), text, Metadata, effort="medium")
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
