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
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel

from ..ffmpeg import probe
from .anchors import AnchorError, find_phrase, resolve
from .discover import IMAGE_EXT, Media
from .spec import Episode, LowerThird, parse_time
from .sync import Sync
from .transcribe import Transcript, Word, caption_lines, mmss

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


class Placed(BaseModel):
    """Where a cut-in without `at:` belongs, on the master clock (the AI's pick, or a text match of
    `about:`). The plan turns it into screen time and finds it a clear spot."""

    mode: Literal["moment", "topic_span"] = "moment"
    m0: float                  # the sentence it belongs to (moment), or where its topic starts (topic_span)
    m1: float | None = None    # where the topic ends (topic_span)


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

    def o2m(self, o: float) -> float | None:
        for p in self.pieces:
            if p.out0 - 1e-6 <= o <= p.out1 + 1e-6:
                return p.m0 + (o - p.out0)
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


BLOCKING = ("title", "card", "image", "video")   # what a cut-in must not land on (logo, lower thirds are fine)


def busy_windows(plan: EditPlan) -> list[tuple[float, float, str]]:
    return sorted((o.out0, o.out1, o.label) for o in plan.overlays if o.kind in BLOCKING)


def insert_index(overlay_id: str) -> int | None:
    m = re.fullmatch(r"(?:ins|card)(\d+)", overlay_id)
    return int(m.group(1)) if m else None


@dataclass
class Want:
    """A cut-in to schedule, on the output clock."""

    index: int
    what: str
    t: float                          # where it wants to start
    dur: float
    mode: str = "moment"              # moment | topic_span
    span_end: float | None = None     # topic_span: where its topic ends
    until: float | None = None        # sticky (`until:`): where it must end
    label: str = ""


def _free(busy: list[tuple[float, float, str]], lo: float, hi: float, pad: float) -> list[tuple[float, float]]:
    """Gaps in [lo, hi] at least `pad` seconds from everything in `busy`."""
    gaps, cur = [], lo
    for b0, b1, _ in sorted(busy):
        if b0 - pad > cur:
            gaps.append((cur, min(b0 - pad, hi)))
        cur = max(cur, b1 + pad)
        if cur >= hi:
            break
    if cur < hi:
        gaps.append((cur, hi))
    return [(a, b) for a, b in gaps if b > a]


def _nearest(gaps: list[tuple[float, float]], t: float, dur: float, lo_t: float, hi_t: float) -> float | None:
    """The start nearest t, within [lo_t, hi_t], where `dur` seconds fit a gap. Later beats earlier:
    a grab a beat after its cue reads as a reaction, a beat before it as a spoiler."""
    best, cost = None, None
    for a, b in gaps:
        s0, s1 = max(a, lo_t), min(b - dur, hi_t)
        if s1 < s0 - 1e-9:
            continue
        c0 = min(max(t, s0), s1)
        c = (t - c0) * 1.5 if c0 < t else c0 - t
        if cost is None or c < cost - 1e-9:
            best, cost = c0, c
    return best


def _sticky(gaps: list[tuple[float, float]], t: float, end: float, lo_t: float, hi_t: float,
            min_len: float = 2.0) -> float | None:
    """A start near t for a cut-in that must stay up until `end`, with [start, end] clear."""
    for a, b in gaps:
        if a < end <= b + 1e-9:
            s0, s1 = max(a, lo_t), min(end - min_len, hi_t)
            return min(max(t, s0), s1) if s1 >= s0 - 1e-9 else None
    return None


def _earliest(gaps: list[tuple[float, float]], dur: float, s0: float, s_last: float) -> float | None:
    for a, b in gaps:
        t0 = max(a, s0)
        if t0 <= s_last + 1e-9 and t0 + dur <= b + 1e-9:
            return t0
    return None


def schedule(wants: list[Want], busy: list[tuple[float, float, str]], lo: float, hi: float,
             warnings: list[str], fixed: dict[int, tuple[float, float]] | None = None, gap: float = 0.4,
             breath: float = 8.0, back: float = 1.5, ahead: float = 25.0) -> dict[int, tuple[float, float]]:
    """Find every auto-placed cut-in a clear spot on the output clock; nothing fixed moves.

    moment      (tied to a sentence) first, in list order: its cue time if clear, else the nearest clear
                start from `back` s before to `ahead` s after, later preferred. Only a little before:
                a grab seconds ahead of its cue gives it away (and may jump a section card).
    topic_span  (illustrates a stretch of talk) next: the first start inside its topic, after the cut-in
                listed before it and before the one listed after it, with `breath` s of air around it
                (or just `gap` s if the topic is crowded).
    Sticky cut-ins (`until:`) keep their end and may start later, never end later. `gap` is the least
    clearance to anything on screen. A cut-in with no clear spot stays where asked, with a warning."""
    taken = list(busy)
    out: dict[int, tuple[float, float]] = {}
    known = dict(fixed or {})

    def put(w: Want, t0: float, t1: float) -> None:
        out[w.index] = known[w.index] = (t0, t1)
        taken.append((t0, t1, w.label or w.what))

    spans = [w for w in wants if w.mode == "topic_span" and w.span_end is not None and w.until is None]
    for w in [w for w in wants if w not in spans] + spans:
        t = min(max(w.t, lo), hi)
        if w.until is not None:
            end = min(w.until, hi)
            t0 = _sticky(_free(taken, lo, hi, gap), t, end, t - back, t + ahead)
            if t0 is None:
                warnings.append(f"{w.what}: something else is on screen before its `until:` and no clear start "
                                f"within {ahead:.0f}s; left as placed")
                put(w, t, end)
                continue
            if t0 - t > 0.05:
                warnings.append(f"{w.what}: starts {t0 - t:.1f}s later to clear the overlays around it "
                                "(still ends at its `until:`)")
            put(w, t0, end)
            continue
        dur = min(w.dur, hi - lo)
        if w in spans:
            s0, s_last = t, max(t, min(w.span_end, hi) - dur)
            # stay between the cut-ins listed either side of it, when that leaves room
            before = [b for j, (_, b) in known.items() if j < w.index]
            after = [a for j, (a, _) in known.items() if j > w.index]
            n0, n1 = max([s0, *before]), min([s_last, *[a - dur for a in after]])
            if n0 <= n1:
                s0, s_last = n0, n1
            t0 = None
            for pad in (breath, gap):
                t0 = _earliest(_free(taken, lo, hi, pad), dur, s0, s_last)
                if t0 is not None:
                    break
            if t0 is not None:
                put(w, t0, t0 + dur)
                continue
            warnings.append(f"{w.what}: no clear {dur:.0f}s inside its topic ({mmss(s0)}-{mmss(s_last + dur)}); "
                            "placed near where it starts")
        t0 = _nearest(_free(taken, lo, hi, gap), t, dur, t - back, t + ahead)
        if t0 is None:
            warnings.append(f"{w.what}: no clear spot from {back:.0f}s before to {ahead:.0f}s after "
                            f"{mmss(t)}; left as placed")
            put(w, t, min(t + dur, hi))
            continue
        if abs(t0 - t) > 3.0:      # a nudge of a second or two is the point of scheduling; say so past that
            warnings.append(f"{w.what}: moved {t0 - t:+.1f}s to clear the overlays around it")
        put(w, t0, t0 + dur)
    return out


# ------------------------------------------------------------------ plan


def _title_lines(ep: Episode, title: str) -> list[str]:
    tc, job = ep.show.title_card, ep.job
    fields = {"episode": job.episode if job.episode is not None else "", "title": title, "show": ep.show.name}
    lines = [ln.format(**fields).strip() for ln in tc.lines]
    # no title (and no AI to write one): "EP 20: " becomes "EP 20"; an empty "EP :" line goes
    lines = [ln.rstrip(":").strip() for ln in lines]
    lines = [ln for ln in lines if ln and ln.upper() != "EP"]
    return [ln.upper() for ln in lines] if tc.uppercase else lines


def _what(i: int, ins) -> str:
    return f"inserts[{i}]" + (f" ({ins.file})" if ins.file else "")


def fixed_times(ep: Episode, words: list[Word], start: float,
                warnings: list[str] | None = None) -> tuple[dict[int, float], set[int]]:
    """Master times of the cut-ins whose `at:` is given, and the ones whose `at:` cannot be found.

    Phrase anchors search forward from the previous *fixed* cut-in in list order, so where the AI
    puts the others never changes where these land."""
    prev, fixed, bad = start, {}, set()
    for i, ins in enumerate(ep.job.inserts):
        try:
            m = resolve(ins.at, words, after=prev, what=_what(i, ins) + ".at")
        except AnchorError as e:
            if warnings is not None:
                warnings.append(f"{e}; skipped")
            bad.add(i)
            continue
        if m is not None:
            fixed[i] = prev = m
    return fixed, bad


def build(ep: Episode, media: Media, sync: Sync, tr: Transcript, intro: Path | None,
          placed: dict[int, Placed | float] | None = None, screen_title: str = "") -> EditPlan:
    """The whole plan: the base timeline, then the auto-placed cut-ins scheduled into it."""
    return finalize(ep, build_base(ep, media, sync, tr, intro), tr, placed, screen_title)


def build_base(ep: Episode, media: Media, sync: Sync, tr: Transcript, intro: Path | None) -> EditPlan:
    """Everything that needs no AI: pieces, captions, title card, lower thirds, cut-ins with `at:`, logo,
    music. The place stage shows the AI this timeline; finalize() adds the cut-ins it placed."""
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
                    screen_title=job.title, body_start=body_start, duration=t, pieces=pieces, warnings=warnings)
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
        lines = _title_lines(ep, job.title)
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

    # ---- cut-ins with `at:` (auto-placed ones are scheduled around these in finalize)
    fixed, _ = fixed_times(ep, words, start, warnings)
    for i, m in fixed.items():
        ins, what = job.inserts[i], _what(i, job.inserts[i])
        t0, t1, _ = _span(plan, ins, words, m, what, warnings)
        for b0, b1, label in sorted((o.out0, o.out1, o.label) for o in ov if o.kind in BLOCKING):
            if t0 < b1 and b0 < t1:
                warnings.append(f"{what} overlaps {label!r} ({b0:.1f}-{b1:.1f}s); kept where `at:` puts it")
                break
        _cut_in(ep, plan, ov, i, t0, min(t1, body_end - 0.5), warnings)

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


def _span(plan: EditPlan, ins, words: list[Word], m: float, what: str,
          warnings: list[str]) -> tuple[float, float, bool]:
    """Screen time of a cut-in that starts at master time m: until its `until:` (sticky), else
    `duration` long."""
    t0 = plan.m2o_snap(m)
    try:
        u = resolve(ins.until, words, after=m, what=what + ".until")
    except AnchorError as e:
        warnings.append(str(e))
        u = None
    t1 = plan.m2o_snap(u) if u is not None else t0 + ins.duration
    if t1 <= t0 + 0.5:
        warnings.append(f"{what}: ends before it starts ({t0:.1f}-{t1:.1f}s); using duration {ins.duration}s")
        return t0, t0 + ins.duration, False
    return t0, t1, u is not None


def _cut_in(ep: Episode, plan: EditPlan, ov: list[Overlay], i: int, t0: float, t1: float,
            warnings: list[str]) -> None:
    """The overlay (and its transition sounds) for inserts[i] on screen from t0 to t1."""
    show, ins = ep.show, ep.job.inserts[i]
    W, H = plan.width, plan.height
    trans = show.transitions.style
    pip0 = plan.pip_rects[0] if plan.pip_rects else None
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
            warnings.append(f"{_what(i, ins)}: file not found: {path}; skipped")
            return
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
    sfx = show.transitions.sfx
    if sfx and trans != "cut":
        for k, tt in enumerate((t0, t1)):
            plan.cues.append(Cue(kind="sfx", file=str(show.path(sfx[(2 * i + k) % len(sfx)])), out0=tt - 0.05,
                                 gain_db=show.transitions.sfx_gain_db))


def finalize(ep: Episode, base: EditPlan, tr: Transcript, placed: dict[int, Placed | float] | None = None,
             screen_title: str = "") -> EditPlan:
    """The base timeline plus the on-screen title and the cut-ins without `at:`, scheduled into clear
    spots. Pure and deterministic: the AI says which sentence or topic a grab belongs to, this says when."""
    plan = base.model_copy(deep=True)
    job, words, warnings = ep.job, tr.words, plan.warnings
    if not job.title and screen_title:
        plan.screen_title = screen_title
        for o in plan.overlays:
            if o.id == "title":
                o.lines = _title_lines(ep, screen_title)
    start = plan.pieces[0].m0 if plan.pieces else 0.0
    fixed, bad = fixed_times(ep, words, start)
    fixed_out = {k: (o.out0, o.out1) for o in plan.overlays if (k := insert_index(o.id)) is not None}
    placed = {i: (p if isinstance(p, Placed) else Placed(m0=float(p))) for i, p in (placed or {}).items()}
    wants = []
    for i, ins in enumerate(job.inserts):
        if i in fixed or i in bad:
            continue
        what, p = _what(i, ins), placed.get(i)
        if p is None and ins.about:   # no AI: try the description's words, after the fixed cut-in before it
            hit = find_phrase(words, ins.about, max([start, *(m for j, m in fixed.items() if j < i)]))
            p = Placed(m0=hit[0]) if hit else None
        if p is None:
            warnings.append(f"{what}: no `at`, and nothing placed it; skipped")
            continue
        t0, t1, sticky = _span(plan, ins, words, p.m0, what, warnings)
        span_end = plan.m2o_snap(p.m1) if p.mode == "topic_span" and p.m1 is not None else None
        wants.append(Want(index=i, what=what, t=t0, dur=t1 - t0, mode=p.mode, span_end=span_end,
                          until=t1 if sticky else None, label=ins.about or ins.file or ""))
    spots = schedule(wants, busy_windows(plan), plan.body_start, plan.duration - 0.5, warnings, fixed_out)
    ov = list(plan.overlays)
    for w in wants:
        if w.index in spots:
            t0, t1 = spots[w.index]
            _cut_in(ep, plan, ov, w.index, t0, min(t1, plan.duration - 0.5), warnings)
    plan.overlays = sorted(ov, key=lambda o: (o.z, o.out0))
    return plan
