"""Edit decisions for one episode, as data: what to keep, what to show where, what to hear when.

Two clocks:
  master  the lav recording (transcript times, job.yaml times)
  output  the finished video, intro included

`pieces` are kept stretches of the master clock laid end to end after the intro. Everything else
(cut-ins, cards, captions, music, sound effects) is placed on the output clock, so render and audio
never need to know why something is where it is.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel

from ..ffmpeg import probe
from .anchors import AnchorError, find_phrase, resolve
from .discover import IMAGE_EXT, Media
from .spec import Episode, LowerThird, parse_time
from .sync import Sync
from .transcribe import Transcript, Word, caption_lines

PACE = {  # longest pause kept as-is, and what a longer pause is cut down to
    "raw": None,
    "natural": (2.0, 0.9),
    "tight": (0.8, 0.35),
}

# camera-control chatter at the head and tail of a take ("GoPro, start recording")
SLATE = re.compile(r"(gopro|camera|cameras)\s*(start|stop)\s*recording|(start|stop)\s*recording|"
                   r"are\s*(you|we|they)\s*(both\s*|all\s*)?recording|is\s*(it|that)\s*recording|we\s*rolling")


def slate_bounds(words: list[Word], head_s: float = 90.0, tail_s: float = 60.0) -> tuple[int, int]:
    """Index of the first and last words that belong to the episode, skipping slate chatter."""
    if not words:
        return 0, -1
    text, spans = "", []
    for i, w in enumerate(words):
        tok = re.sub(r"[^a-z]+", "", w.text.lower())
        spans.append((len(text), len(text) + len(tok), i))
        text += tok + " "
    def word_at(pos: int) -> int:
        return next(i for a, b, i in spans if b >= pos)
    first, last = 0, len(words) - 1
    t0, t1 = words[0].start, words[-1].end
    for m in SLATE.finditer(text):
        i0, i1 = word_at(m.start()), word_at(m.end() - 1)
        half = len(words) // 2
        if i1 < half and words[i1].end <= t0 + head_s and i1 + 1 > first and i0 <= first + 6:
            first = i1 + 1
        if i0 > half and words[i0].start >= t1 - tail_s and i1 >= last - 6 and i0 - 1 < last:
            last = i0 - 1
    return min(first, len(words) - 1), max(last, first)


# cut-in boxes: width as a fraction of the canvas, and the tallest they may get
SIZES = {"small": (0.32, 0.42), "medium": (0.50, 0.62), "large": (0.80, 0.86), "full": (1.0, 1.0)}


class Piece(BaseModel):
    m0: float
    m1: float
    out0: float

    @property
    def out1(self) -> float:
        return self.out0 + (self.m1 - self.m0)


class Overlay(BaseModel):
    id: str
    kind: Literal["image", "video", "card", "title", "lower_third", "logo"]
    src: str                      # image/video file, or the PNG the graphics stage renders
    out0: float
    out1: float
    x: int
    y: int
    w: int
    h: int
    z: int = 10
    transition: Literal["glitch", "fade", "cut"] = "glitch"
    shadow: bool = True
    src_in: float = 0.0
    audio: bool = False
    opacity: float = 1.0
    over_face: bool = False       # draw above the face windows (default: under, like the Premiere cuts)
    label: str = ""
    lines: list[str] = []         # text for cards / titles / lower thirds


class Cue(BaseModel):
    kind: Literal["sfx", "music", "grab"]
    file: str
    out0: float
    out1: float | None = None     # None = play to the end of the file
    src_in: float = 0.0
    gain_db: float = 0.0
    fade_in: float = 0.0
    fade_out: float = 0.0


class Caption(BaseModel):
    out0: float
    out1: float
    text: str


class EditPlan(BaseModel):
    width: int
    height: int
    fps: int
    intro: str | None = None      # rendered intro clip (with sound), played from output 0
    intro_dur: float = 0.0
    body_start: float = 0.0       # output time where the first piece starts
    duration: float = 0.0
    pieces: list[Piece]
    overlays: list[Overlay] = []
    cues: list[Cue] = []
    captions: list[Caption] = []
    speech: list[tuple[float, float]] = []   # output-time speech spans (music ducking)
    cuts: list[float] = []        # output times of jump cuts inside the body
    pip_rects: list[tuple[int, int, int, int]] = []
    screen_title: str = ""        # the episode title on screen (job.yaml's, or the AI's when it had none)
    warnings: list[str] = []

    def m2o(self, m: float) -> float | None:
        for p in self.pieces:
            if p.m0 - 1e-6 <= m <= p.m1 + 1e-6:
                return p.out0 + (m - p.m0)
        return None

    def m2o_snap(self, m: float) -> float:
        """Like m2o, but a time inside a removed pause moves to the next kept moment."""
        o = self.m2o(m)
        if o is not None:
            return o
        for p in self.pieces:
            if p.m0 > m:
                return p.out0
        return self.pieces[-1].out1 if self.pieces else self.body_start


# ------------------------------------------------------------------ helpers


def coverage(media: Media, sync: Sync, rid: str | None) -> tuple[float, float] | None:
    if rid is None or rid not in sync.results:
        return None
    r, s = media.rec(rid), sync.results[rid]
    return s.to_master(0.0), s.to_master(r.duration)


def tighten(words: list[Word], start: float, end: float, pace: str) -> list[tuple[float, float]]:
    rule = PACE[pace]
    if rule is None:
        return [(start, end)]
    max_gap, keep = rule
    spans, cur0 = [], start
    inside = [w for w in words if w.end > start and w.start < end]
    for a, b in itertools.pairwise(inside):
        gap = b.start - a.end
        if gap > max_gap:
            spans.append((cur0, a.end + keep / 2))
            cur0 = b.start - keep / 2
    spans.append((cur0, end))
    return [(a, b) for a, b in spans if b - a > 0.2]


def _image_size(path: Path) -> tuple[int, int]:
    if path.suffix.lower() in IMAGE_EXT:
        with Image.open(path) as im:
            return im.size
    info = probe(path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    return int(v["width"]), int(v["height"])


def box(size: str, position: str, iw: int, ih: int, W: int, H: int, pip: tuple[int, int, int, int] | None):
    """Fit an iw x ih picture into a size preset at a position; avoid the face window where we can."""
    fw, fh = SIZES[size]
    maxw, maxh = int(W * fw), int(H * fh)
    scale = min(maxw / iw, maxh / ih)
    w, h = int(iw * scale) // 2 * 2, int(ih * scale) // 2 * 2
    m = int(W * 0.015)
    if size == "full":
        return (W - w) // 2, (H - h) // 2, w, h
    below_pip = (pip[1] + pip[3] + m) if pip else m
    if position == "left":
        x, y = m, max(m, (H - h) // 2 + int(H * 0.04))
    elif position == "center":
        x, y = (W - w) // 2, (H - h) // 2
    elif position == "right":
        x, y = W - w - m, max(below_pip, H - h - m)
    elif position == "bottom-left":
        x, y = m, H - h - m
    else:  # bottom-right
        x, y = W - w - m, H - h - m
    return x, min(max(0, y), H - h), w, h


def _clear_spot(t0: float, t1: float, sticky: bool, blocks: list[tuple[float, float, str]], what: str,
                warnings: list[str], max_shift: float = 25.0, gap: float = 0.4) -> tuple[float, float]:
    """Move an auto-placed cut-in later until it overlaps nothing (title card, cards, other cut-ins).

    Sticky ones (`until:`) keep their end and shrink; the rest keep their length. Gives up after
    `max_shift` seconds and leaves it where the model put it, with a warning."""
    start0, dur = t0, t1 - t0
    for _ in range(len(blocks) + 1):
        hit = next(((b0, b1, lab) for b0, b1, lab in sorted(blocks) if t0 < b1 + gap and b0 - gap < t1), None)
        if hit is None:
            if t0 > start0:
                warnings.append(f"{what}: moved {t0 - start0:.1f}s later to clear the overlays around it")
            return t0, t1
        t0 = hit[1] + gap
        t1 = max(t1, t0 + 2.0) if sticky else t0 + dur
        if t0 - start0 > max_shift:
            break
    warnings.append(f"{what}: overlaps {hit[2]!r} and no clear spot within {max_shift:.0f}s; left as placed")
    return start0, start0 + dur


# ------------------------------------------------------------------ plan


def build(ep: Episode, media: Media, sync: Sync, tr: Transcript, intro: Path | None,
          placed: dict[int, float] | None = None, screen_title: str = "") -> EditPlan:
    show, job = ep.show, ep.job
    W, H, fps = show.canvas.width, show.canvas.height, show.canvas.fps
    words = tr.words
    warnings: list[str] = []

    # ---- body range on the master clock
    i_first, i_last = slate_bounds(words)
    first = words[i_first].start if words else 0.0
    last = words[i_last].end if words else tr.duration
    start = parse_time(job.trim.start) if parse_time(job.trim.start) is not None else None
    end = parse_time(job.trim.end) if parse_time(job.trim.end) is not None else None
    if start is None:
        start = (resolve(job.trim.start, words, what="trim.start") if job.trim.start not in ("auto", None)
                 else first - job.trim.head)
    if end is None:
        end = (resolve(job.trim.end, words, what="trim.end") if job.trim.end not in ("auto", None)
               else last + job.trim.tail)
    pov_cov = coverage(media, sync, media.pov)
    if pov_cov:
        if start < pov_cov[0]:
            warnings.append(f"background camera starts {pov_cov[0] - start:.1f}s after the episode would; trimmed")
            start = pov_cov[0]
        if end > pov_cov[1]:
            warnings.append(f"background camera stops {end - pov_cov[1]:.1f}s before the episode would; trimmed")
            end = pov_cov[1]
    start, end = max(0.0, start), min(end, tr.duration)

    # ---- intro and pieces
    intro_dur = 0.0
    if intro is not None and intro.is_file():
        intro_dur = float(probe(intro)["format"]["duration"])
    # everything on the output clock sits on the frame grid, so video chunks and audio pieces agree exactly
    body_start = round(max(0.0, intro_dur - (show.intro.overlap if show.intro else 0.0)) * fps) / fps
    spans = tighten(words, start, end, job.pace)
    pieces, t = [], body_start
    for a, b in spans:
        n = round((b - a) * fps)
        if n < 1:
            continue
        pieces.append(Piece(m0=a, m1=a + n / fps, out0=t))
        t = round((t + n / fps) * fps) / fps
    plan = EditPlan(width=W, height=H, fps=fps, intro=str(intro) if intro_dur else None, intro_dur=intro_dur,
                    screen_title=job.title or screen_title,
                    body_start=body_start, duration=t, pieces=pieces, warnings=warnings)
    plan.cuts = [p.out0 for p in pieces[1:]]
    if show.intro:
        for fx in show.intro.sfx:
            plan.cues.append(Cue(kind="sfx", file=str(show.path(fx.file)), out0=fx.at, src_in=fx.src_in,
                                 gain_db=fx.gain_db))

    # ---- face windows
    rects = []
    for i, rid in enumerate(media.faces[: len(show.pip.slots)]):
        slot, rec = show.pip.slots[i], media.rec(rid)
        w = int(W * slot.w) // 2 * 2
        h = int(w * rec.height / max(1, rec.width)) // 2 * 2
        rects.append((int(W * slot.x), int(H * slot.y), w, h))
    plan.pip_rects = rects
    pip0 = rects[0] if rects else None
    for rid in media.faces[len(show.pip.slots):]:
        warnings.append(f"face camera {rid} has no PiP slot in show.yaml; not shown")

    # ---- speech and captions on the output clock
    out_words = []
    for w in words:
        a, b = plan.m2o(w.start), plan.m2o(w.end)
        if a is not None and b is not None:
            out_words.append(Word(start=a, end=b, text=w.text, prob=w.prob))
    plan.captions = [Caption(out0=a, out1=b, text=s) for a, b, s in caption_lines(out_words, show.captions.max_chars)]
    spans_o: list[list[float]] = []
    for w in out_words:
        if spans_o and w.start - spans_o[-1][1] < 0.6:
            spans_o[-1][1] = w.end
        else:
            spans_o.append([w.start, w.end])
    plan.speech = [(a, b) for a, b in spans_o]

    ov: list[Overlay] = []
    trans = show.transitions.style
    body_end = plan.duration

    # ---- title card
    tc = show.title_card
    if tc:
        fields = {"episode": job.episode if job.episode is not None else "", "title": job.title or screen_title,
                  "show": show.name}
        lines = [ln.format(**fields).strip() for ln in tc.lines]
        # no title (and no AI to write one): "EP 20: " becomes "EP 20"; an empty "EP :" line goes
        lines = [ln.rstrip(":").strip() for ln in lines]
        lines = [ln for ln in lines if ln and ln.upper() != "EP"]
        if tc.uppercase:
            lines = [ln.upper() for ln in lines]
        t0 = body_start + tc.start
        ov.append(Overlay(id="title", kind="title", src="gfx/title.png", out0=t0, out1=min(body_end, t0 + tc.duration),
                          x=0, y=0, w=W, h=H, z=40, transition=trans, shadow=False, lines=lines, label="title card"))
        if tc.sfx:
            plan.cues.append(Cue(kind="sfx", file=str(show.path(tc.sfx)), out0=t0, gain_db=show.transitions.sfx_gain_db))

    # ---- lower thirds
    lts = job.lower_thirds
    if lts is None:
        lts = [{"who": h} for h in job.hosts[:1]]
    title_end = (body_start + tc.start + tc.duration) if tc else body_start
    for i, lt in enumerate(lts):
        lt = LowerThird(**lt) if isinstance(lt, dict) else lt
        person = show.people.get(lt.who)
        name = person.name if person else lt.who
        title = lt.title if lt.title is not None else (person.title if person else "")
        try:
            m = resolve(lt.at, words, what=f"lower_thirds[{i}].at")
        except AnchorError as e:
            warnings.append(str(e))
            m = None
        if m is not None:
            t0 = plan.m2o_snap(m)
        else:
            t0 = next((a for a, b in plan.speech if a >= title_end + 0.5), title_end + 0.5)
        slot = rects[min(i, len(rects) - 1)] if rects else (int(W * 0.03), int(H * 0.6), int(W * 0.3), 0)
        ov.append(Overlay(id=f"lt{i}", kind="lower_third", src=f"gfx/lt{i}.png", out0=t0,
                          out1=min(body_end, t0 + show.lower_third_seconds), x=slot[0], y=slot[1] + slot[3],
                          w=slot[2], h=int(H * 0.11), z=45, transition=trans, shadow=False,
                          lines=[name.upper(), title.upper()], label=f"lower third: {name}"))

    # ---- cut-ins
    # Times first, in list order (phrase anchors search forward from the previous cut-in), then
    # overlays: fixed ones (`at:` given) as asked, auto-placed ones (AI or `about:` match) moved
    # off the title card, text cards and other cut-ins they would land on.
    prev = start
    placed = placed or {}
    specs = []
    for i, ins in enumerate(job.inserts):
        what = f"inserts[{i}]" + (f" ({ins.file})" if ins.file else "")
        try:
            m = resolve(ins.at, words, after=prev, what=what + ".at")
        except AnchorError as e:
            warnings.append(f"{e}; skipped")
            continue
        auto = m is None
        if auto:
            m = placed.get(i)
            if m is None and ins.about:   # no AI: try the description's words in the transcript
                hit = find_phrase(words, ins.about, prev)
                m = hit[0] if hit else None
            if m is None:
                warnings.append(f"{what}: no `at`, and nothing placed it; skipped")
                continue
        t0 = plan.m2o_snap(m)
        try:
            u = resolve(ins.until, words, after=m, what=what + ".until")
        except AnchorError as e:
            warnings.append(str(e))
            u = None
        t1 = plan.m2o_snap(u) if u is not None else t0 + ins.duration
        if t1 <= t0 + 0.5:
            warnings.append(f"{what}: ends before it starts ({t0:.1f}-{t1:.1f}s); using duration {ins.duration}s")
            t1 = t0 + ins.duration
        specs.append((i, ins, what, auto, t0, t1, u is not None))
        prev = m

    def blockers() -> list[tuple[float, float, str]]:
        return [(o.out0, o.out1, o.label) for o in ov if o.kind in ("title", "card", "image", "video")]

    for i, ins, what, auto, t0, t1, sticky in sorted(specs, key=lambda sp: sp[3]):   # fixed first
        if auto:
            t0, t1 = _clear_spot(t0, t1, sticky, blockers(), what, warnings)
        else:
            for b0, b1, label in blockers():
                if t0 < b1 and b0 < t1:
                    warnings.append(f"{what} overlaps {label!r} ({b0:.1f}-{b1:.1f}s); kept where `at:` puts it")
                    break
        t1 = min(t1, body_end - 0.5)
        if ins.card is not None and ins.card.style == "title":
            ov.append(Overlay(id=f"card{i}", kind="title", src=f"gfx/card{i}.png", out0=t0, out1=t1, x=0, y=0,
                              w=W, h=H, z=35, transition=trans, shadow=False,
                              lines=[ln.upper() for ln in ins.card.lines], label=" / ".join(ins.card.lines)))
        elif ins.card is not None:
            cw, ch = int(W * 0.42), int(H * (0.10 + 0.075 * len(ins.card.lines)))
            x, y, w, h = box(ins.size if ins.size != "large" else "medium", ins.position, cw, ch, W, H, pip0)
            ov.append(Overlay(id=f"card{i}", kind="card", src=f"gfx/card{i}.png", out0=t0, out1=t1, x=x, y=y, w=w,
                              h=h, z=30, transition=trans, shadow=True, lines=ins.card.lines,
                              label=ins.about or " / ".join(ins.card.lines)))
        else:
            path = ep.resolve(ins.file)
            if not path.is_file():
                warnings.append(f"{what}: file not found: {path}; skipped")
                continue
            iw, ih = _image_size(path)
            x, y, w, h = box(ins.size, ins.position, iw, ih, W, H, pip0)
            kind = "image" if path.suffix.lower() in IMAGE_EXT else "video"
            ov.append(Overlay(id=f"ins{i}", kind=kind, src=str(path), out0=t0, out1=t1, x=x, y=y, w=w, h=h,
                              z=20, transition=trans, shadow=ins.size != "full", src_in=ins.src_in,
                              over_face=ins.over_face or ins.size == "full",
                              audio=ins.audio and kind == "video", label=ins.about or path.name))
            if kind == "video" and ins.audio:
                plan.cues.append(Cue(kind="grab", file=str(path), out0=t0, out1=t1, src_in=ins.src_in, gain_db=-8,
                                     fade_in=0.3, fade_out=0.3))
        for k, tt in enumerate((t0, t1)):
            sfx = show.transitions.sfx
            if sfx and trans != "cut":
                plan.cues.append(Cue(kind="sfx", file=str(show.path(sfx[(2 * i + k) % len(sfx)])), out0=tt - 0.05,
                                     gain_db=show.transitions.sfx_gain_db))

    # ---- logo bug
    lb = show.logo_bug
    if lb:
        path = show.path(lb.file)
        if path.is_file():
            iw, ih = _image_size(path)
            w = int(W * lb.width) // 2 * 2
            h = int(w * ih / iw) // 2 * 2
            m = int(W * lb.margin)
            x = m if "left" in lb.corner else W - w - m
            y = m if "top" in lb.corner else H - h - m
            ov.append(Overlay(id="logo", kind="logo", src=str(path), out0=body_start + lb.start, out1=body_end,
                              x=x, y=y, w=w, h=h, z=50, transition="fade", shadow=False, opacity=lb.opacity,
                              label="logo bug"))
        else:
            warnings.append(f"logo bug not found: {path}")

    # ---- music bed
    mb = show.music
    if mb.file and show.path(mb.file).is_file():
        f = str(show.path(mb.file))
        plan.cues.append(Cue(kind="music", file=f, out0=0.0, out1=min(body_end, intro_dur + mb.intro_seconds),
                             gain_db=0.0, fade_in=0.5, fade_out=mb.fade))
        if mb.outro_seconds > 0:
            plan.cues.append(Cue(kind="music", file=f, out0=max(0.0, body_end - mb.outro_seconds), out1=body_end,
                                 gain_db=0.0, fade_in=mb.fade, fade_out=1.5))
    elif mb.file:
        warnings.append(f"music bed not found: {show.path(mb.file)}")

    plan.overlays = sorted(ov, key=lambda o: (o.z, o.out0))
    plan.warnings = warnings
    return plan
