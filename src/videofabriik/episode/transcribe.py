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
        words = [Word(start=w.start, end=w.end, text=w.word.strip(), prob=w.probability) for w in (s.words or [])]
        out.append(Segment(start=s.start, end=s.end, text=s.text.strip(), words=words))
        if len(out) % 25 == 0:
            log(f"  transcribed {s.end / 60:5.1f} / {duration / 60:.1f} min ({time.time() - t0:.0f}s)")
    log(f"  transcribed {duration / 60:.1f} min of audio in {time.time() - t0:.0f}s ({model}, {threads} threads)")
    return Transcript(source=str(audio), model=model, language=info.language, duration=duration, segments=out)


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


def write_markdown(tr: Transcript, path: Path, title: str = "") -> None:
    """The file a person reads to place screen grabs: one line per sentence-ish segment, master times."""
    lines = [f"# Transcript{': ' + title if title else ''}", "",
             "Times are on the master-audio clock. Use them (or a quoted phrase) in job.yaml `at:` values.", ""]
    for s in tr.segments:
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
