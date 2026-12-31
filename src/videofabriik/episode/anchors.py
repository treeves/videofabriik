"""Turn `at:` values into master-clock seconds: "06:10" directly, "a phrase" by finding it in the transcript."""

from __future__ import annotations

import difflib
import re

from .spec import Anchor, parse_time
from .transcribe import Word


class AnchorError(ValueError):
    pass


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9()']+", "", text.lower().replace("’", "'"))


def tokens(text: str) -> list[str]:
    return [t for t in (norm(w) for w in re.split(r"\s+", text)) if t]


def find_phrase(words: list[Word], phrase: str, after: float = 0.0) -> tuple[float, float, float] | None:
    """Best match of `phrase` in the transcript -> (start, end, score). Prefers the first good match at or
    after `after` (so "Munich" for the second grab finds the next mention), else the best anywhere."""
    want = tokens(phrase)
    if not want or not words:
        return None
    toks = [norm(w.text) for w in words]
    n = len(want)
    target = " ".join(want)
    cands: list[tuple[float, int, int]] = []
    for size in {n, max(1, n - 1), n + 1}:
        for i in range(max(0, len(toks) - size) + 1):
            window = toks[i : i + size]
            if window[0] != want[0] and difflib.SequenceMatcher(None, window[0], want[0]).ratio() < 0.6:
                continue
            score = difflib.SequenceMatcher(None, " ".join(window), target).ratio()
            if score >= 0.75:
                cands.append((score, i, i + size - 1))
    if not cands:
        return None
    later = [c for c in cands if words[c[1]].start >= after - 0.01]
    pool = later or cands
    best_score = max(c[0] for c in pool)
    # earliest among the near-best, so ties resolve in reading order
    score, i, j = min((c for c in pool if c[0] >= best_score - 0.05), key=lambda c: words[c[1]].start)
    return words[i].start, words[j].end, score


def resolve(value: Anchor, words: list[Word], after: float = 0.0, what: str = "") -> float | None:
    """None/'auto' -> None (caller decides). Times pass through. Phrases must be found."""
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "auto")):
        return None
    t = parse_time(value)
    if t is not None:
        return t
    hit = find_phrase(words, str(value), after)
    if hit is None:
        hint = suggest(words, str(value))
        raise AnchorError(f"{what}: phrase {value!r} not found in the transcript" + (f"; closest: {hint}" if hint else ""))
    return hit[0]


def suggest(words: list[Word], phrase: str, k: int = 3) -> str:
    want = " ".join(tokens(phrase))
    n = max(1, len(tokens(phrase)))
    toks = [norm(w.text) for w in words]
    scored = []
    for i in range(0, max(0, len(toks) - n) + 1, 1):
        s = difflib.SequenceMatcher(None, " ".join(toks[i : i + n]), want).ratio()
        scored.append((s, i))
    scored.sort(reverse=True)
    out, used = [], set()
    for s, i in scored:
        if any(abs(i - u) < n + 2 for u in used):
            continue
        used.add(i)
        m, sec = divmod(int(words[i].start), 60)
        out.append(f"\"{' '.join(w.text for w in words[i : i + n])}\" at {m:02d}:{sec:02d}")
        if len(out) == k:
            break
    return "; ".join(out)
