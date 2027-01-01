"""Speech to text with word timestamps (faster-whisper), plus glossary fixes and caption files.

Times are seconds on the master-audio clock: the lav recording when there is one. Every time a person
sees (transcript.md, job.yaml `at:` values) is on that clock, so the job file never depends on how
much the edit later trims.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

from pydantic import BaseModel

from .. import ffmpeg


class Word(BaseModel):
    start: float
    end: float
    text: str
    prob: float = 1.0


class Segment(BaseModel):
    start: float
    end: float
    text: str
    words: list[Word]


class Transcript(BaseModel):
    source: str
    model: str
    language: str
    duration: float
    segments: list[Segment]

    @property
    def words(self) -> list[Word]:
        return [w for s in self.segments for w in s.words]

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=1))

    @classmethod
    def load(cls, path: Path) -> Transcript:
        return cls.model_validate_json(path.read_text())


def transcribe(
    audio: Path,
    *,
    model: str = "large-v3-turbo",
    language: str | None = "en",
    glossary: list[str] | None = None,
    device: str = "auto",
    compute_type: str = "int8",
    threads: int = 0,
    batch_size: int = 8,
    log=print,
) -> Transcript:
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    samples = ffmpeg.decode_audio(audio, sr=16000)
    duration = len(samples) / 16000
    threads = threads or max(1, (os.cpu_count() or 4) - 2)
    wm = WhisperModel(model, device=device, compute_type=compute_type, cpu_threads=threads)
    terms = ", ".join(glossary or [])
    t0 = time.time()
    opts = {"language": language, "word_timestamps": True, "vad_filter": True,
                "vad_parameters": {"min_silence_duration_ms": 400}, "condition_on_previous_text": False,
                "initial_prompt": f"Vocabulary: {terms}." if terms else None}
    if batch_size > 0:
        segs, info = BatchedInferencePipeline(model=wm).transcribe(samples, batch_size=batch_size, **opts)
    else:
        segs, info = wm.transcribe(samples, hotwords=terms or None, **opts)
    out: list[Segment] = []
    for s in segs:
        words: list[Word] = []
        for w in s.words or []:
            # Whisper marks a new word with a leading space; a token without one continues the last
            # word ("da" + ".live", "multi" + "-user", "2" + ".0")
            if words and w.word and not w.word.startswith(" "):
                words[-1] = Word(start=words[-1].start, end=w.end, text=words[-1].text + w.word.strip(),
                                 prob=min(words[-1].prob, w.probability))
            else:
                words.append(Word(start=w.start, end=w.end, text=w.word.strip(), prob=w.probability))
        out.append(Segment(start=s.start, end=s.end, text=s.text.strip(), words=words))
        if len(out) % 25 == 0:
            log(f"  transcribed {s.end / 60:5.1f} / {duration / 60:.1f} min ({time.time() - t0:.0f}s)")
    log(f"  transcribed {duration / 60:.1f} min of audio in {time.time() - t0:.0f}s ({model}, {threads} threads)")
    return Transcript(source=str(audio), model=model, language=info.language, duration=duration, segments=out)


_FRAGMENT = re.compile(r"^[.\-'’][\w]")


def join_fragments(tr: Transcript) -> Transcript:
    """Rejoin words Whisper split at a dot, hyphen or apostrophe in transcripts made before
    transcribe() kept them together: "da .live" -> "da.live", "multi -user" -> "multi-user",
    "2 .0" -> "2.0".
    Works across segment boundaries, since a split can straddle one."""
    flat = [(si, w) for si, seg in enumerate(tr.segments) for w in seg.words]
    merged: list[tuple[int, Word]] = []
    for si, w in flat:
        if merged and _FRAGMENT.match(w.text) and w.start - merged[-1][1].end < 0.35:
            psi, pw = merged[-1]
            merged[-1] = (psi, Word(start=pw.start, end=w.end, text=pw.text + w.text, prob=min(pw.prob, w.prob)))
        else:
            merged.append((si, w))
    for seg in tr.segments:
        seg.words = []
    for si, w in merged:
        tr.segments[si].words.append(w)
    for seg in tr.segments:
        if seg.words:
            seg.text = " ".join(w.text for w in seg.words)
    return tr


def apply_fixes(tr: Transcript, fixes: dict[str, str]) -> Transcript:
    """Case-insensitive whole-phrase replacements across word boundaries ("adapt to" -> "adaptTo()").

    Multi-word matches collapse into the first word (keeping its start and the last word's end), so
    captions and anchors see the corrected spelling with honest timing.
    """
    if not fixes:
        return tr
    rules = [(k.lower().split(), v) for k, v in sorted(fixes.items(), key=lambda kv: -len(kv[0].split()))]
    for seg in tr.segments:
        words, i, merged = seg.words, 0, []
        while i < len(words):
            for pattern, repl in rules:
                n = len(pattern)
                window = [_norm(w.text) for w in words[i : i + n]]
                if window == pattern:
                    tail = _trailing_punct(words[i + n - 1].text)
                    merged.append(Word(start=words[i].start, end=words[i + n - 1].end, text=repl + tail,
                                       prob=min(w.prob for w in words[i : i + n])))
                    i += n
                    break
            else:
                merged.append(words[i])
                i += 1
        seg.words = merged
        seg.text = " ".join(w.text for w in merged) if merged else seg.text
    return tr


def _norm(text: str) -> str:
    return re.sub(r"[^\w()']+", "", text.lower())


def _trailing_punct(text: str) -> str:
    m = re.search(r"[.,!?;:]+$", text)
    return m.group(0) if m else ""


class WordPatch(BaseModel):
    """Replace words w0..w1 (indices into Transcript.words) that read `old` with `new`."""

    w0: int
    w1: int
    old: str
    new: str


def apply_patches(tr: Transcript, patches: list[WordPatch]) -> tuple[Transcript, list[WordPatch]]:
    """Proofreading fixes by word index, applied only where the words still read `old`.

    Each replacement keeps the span's timing: a one-for-one swap keeps every word's own times; a
    different word count shares the span out by length. Returns the transcript and what was applied."""
    where = [(si, wi) for si, seg in enumerate(tr.segments) for wi in range(len(seg.words))]
    applied, taken = [], set()
    for p in sorted(patches, key=lambda p: -p.w0):
        if not (0 <= p.w0 <= p.w1 < len(where)) or where[p.w0][0] != where[p.w1][0]:
            continue
        if taken & set(range(p.w0, p.w1 + 1)):
            continue
        si, j0 = where[p.w0]
        j1 = where[p.w1][1]
        seg = tr.segments[si]
        run = seg.words[j0 : j1 + 1]
        if [_norm(w.text) for w in run] != [t for t in (_norm(x) for x in p.old.split()) if t]:
            continue
        new = p.new.split()
        if not new:
            continue
        tail = _trailing_punct(run[-1].text)
        if tail and not _trailing_punct(new[-1]):
            new[-1] += tail
        prob = min(w.prob for w in run)
        if len(new) == len(run):
            repl = [Word(start=w.start, end=w.end, text=t, prob=prob) for w, t in zip(run, new, strict=True)]
        else:
            t0, t1 = run[0].start, run[-1].end
            total = sum(len(t) for t in new)
            repl, t = [], t0
            for tok in new:
                dt = (t1 - t0) * len(tok) / total
                repl.append(Word(start=t, end=t + dt, text=tok, prob=prob))
                t += dt
        seg.words[j0 : j1 + 1] = repl
        seg.text = " ".join(w.text for w in seg.words)
        taken |= set(range(p.w0, p.w1 + 1))
        applied.append(p)
    return tr, applied[::-1]


# ---------------------------------------------------------------- caption and review files


def fmt_ts(t: float, sep: str = ",") -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def mmss(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m:02d}:{s:02d}"


class Sentence(BaseModel):
    """A word-timed sentence: what people read in transcript.md and what the AI places cut-ins by."""

    id: int
    start: float      # master-clock seconds
    end: float
    text: str
    w0: int           # index of its first and last word in the word list it was cut from
    w1: int


def sentences(words: list[Word], max_words: int = 28, gap: float = 1.2) -> list[Sentence]:
    """Split words into sentences on end punctuation, a pause over `gap` seconds or `max_words`.

    Whisper's segments run ~30 s, too coarse to place a grab or to read for timings."""
    out: list[Sentence] = []
    cur: list[int] = []

    def close() -> None:
        if cur:
            out.append(Sentence(id=len(out), start=words[cur[0]].start, end=words[cur[-1]].end,
                                text=" ".join(words[k].text for k in cur), w0=cur[0], w1=cur[-1]))
            cur.clear()

    for k, w in enumerate(words):
        if cur and (w.start - words[cur[-1]].end > gap or len(cur) >= max_words):
            close()
        cur.append(k)
        if w.text.endswith((".", "?", "!")):
            close()
    close()
    return out


def write_markdown(tr: Transcript, path: Path, title: str = "") -> None:
    """The file a person reads to place screen grabs: one line per sentence, master-clock times.

    The same sentences the AI reads, so a time you copy from here is the time it would pick."""
    lines = [f"# Transcript{': ' + title if title else ''}", "",
             "Times are on the master-audio clock. Use them (or a quoted phrase) in job.yaml `at:` values.", ""]
    for s in sentences(tr.words):
        lines.append(f"[{mmss(s.start)}] {s.text}")
    path.write_text("\n".join(lines) + "\n")


def caption_lines(words: list[Word], max_chars: int = 42, max_dur: float = 5.0, gap: float = 0.6) -> list[tuple[float, float, str]]:
    """Group words into caption lines: break on length, duration, pauses and sentence ends."""
    out, cur = [], []
    for k, w in enumerate(words):
        if cur:
            text = " ".join(x.text for x in cur + [w])
            # a sentence ending within the next word or two may run a little long rather than leave an orphan
            ends_soon = any(x.text.endswith((".", "?", "!")) for x in words[k : k + 2])
            limit = max_chars + 12 if ends_soon else max_chars
            if (len(text) > limit or w.end - cur[0].start > max_dur + (1.0 if ends_soon else 0.0)
                    or w.start - cur[-1].end > gap or cur[-1].text.endswith((".", "?", "!"))):
                out.append((cur[0].start, cur[-1].end, " ".join(x.text for x in cur)))
                cur = []
        cur.append(w)
    if cur:
        out.append((cur[0].start, cur[-1].end, " ".join(x.text for x in cur)))
    return out


def write_srt(lines: list[tuple[float, float, str]], path: Path) -> None:
    body = [f"{i}\n{fmt_ts(a)} --> {fmt_ts(b)}\n{t}\n" for i, (a, b, t) in enumerate(lines, 1)]
    path.write_text("\n".join(body))


def write_vtt(lines: list[tuple[float, float, str]], path: Path) -> None:
    body = [f"{fmt_ts(a, '.')} --> {fmt_ts(b, '.')}\n{t}\n" for a, b, t in lines]
    path.write_text("WEBVTT\n\n" + "\n".join(body))
