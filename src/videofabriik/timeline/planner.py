"""Auto-cutter: song window -> slots on the beat grid -> clips assigned in story order -> Timeline.

1. Window: the best N-bar stretch of the song. It starts on a downbeat, prefers a phrase boundary
   (every 4 bars), and scores high on energy and a strong first hit.
2. Slots: cut positions on the grid. The `story` preset (from Tad's reference edits) uses 1-bar
   shots in busier stretches and 2-bar shots in calmer ones. `hype` uses 2-beat and 1-bar shots.
3. Assignment: monotonic dynamic programming over candidate units in capture order (skipping
   allowed), so the edit tells the trip in sequence. Long shots are split into chunks so one clip
   can supply several shots, with a penalty for back-to-back chunks of the same clip. Each score
   adds the best window's quality, a motion-vs-music energy match, and a bonus for slow-mo hero
   shots on loud slots.
4. Each pick gets its in-point (best window), a 9:16 framing (crop that follows the subject, or the
   whole frame on a blurred fill when the subject is too wide or it's a crowd), and the top 3
   alternates for the studio.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..analysis.clips import PERSON_FPS, ClipAnalysis
from ..analysis.music import MusicAnalysis
from ..analysis.reframe import crop_path, crop_width
from .model import Candidate, Crop, MediaRef, OutputFormat, Segment, SongRef, Timeline

FORMATS = {
    "short": OutputFormat(name="short", width=1080, height=1920, fps=30, max_seconds=60),
    "full": OutputFormat(name="full", width=1920, height=1080, fps=30),
}
HEAD_TRIM = 0.4  # skip phone-handling wobble at the start of a clip
TAIL_TRIM = 0.3


@dataclass
class Slot:
    start_beat: int
    beats: int
    seconds: float
    energy: float


@dataclass
class Pick:
    src_in: float
    quality: float


def downbeat_indices(music: MusicAnalysis) -> np.ndarray:
    beats = np.asarray(music.beats)
    return np.unique(np.abs(beats[None, :] - np.asarray(music.downbeats)[:, None]).argmin(axis=1))


def pick_window(music: MusicAnalysis, bars: int) -> int:
    """Start beat index of the best `bars`-long window."""
    beats = np.asarray(music.beats)
    energy = np.asarray(music.beat_energy)
    onset = np.asarray(music.beat_onset)
    n = bars * music.beats_per_bar
    # beat intervals >15% off the median are tracker glitches (e.g. double-time in an intro);
    # never put a window, and so a cut grid, over them
    ibi = np.diff(beats)
    irregular = np.abs(ibi - np.median(ibi)) / np.median(ibi) > 0.15
    best, best_score = None, -math.inf
    for k, b0 in enumerate(downbeat_indices(music)):
        if b0 + n >= len(beats):
            break
        if irregular[b0 : b0 + n].any():
            continue
        score = energy[b0 : b0 + n].mean() + 0.3 * onset[b0] + (0.15 if k % 4 == 0 else 0.0)
        if score > best_score:
            best, best_score = int(b0), score
    if best is None:
        raise ValueError(f"song is too short for a {bars}-bar window")
    return best


def make_slots(music: MusicAnalysis, b0: int, bars: int, preset: str = "story") -> list[Slot]:
    beats = np.asarray(music.beats)
    energy = np.asarray(music.beat_energy)
    bpb = music.beats_per_bar
    end = b0 + bars * bpb
    calm = np.percentile(energy[b0:end], 40)
    slots, b = [], b0
    while b < end:
        if preset == "hype":
            size = 2 if energy[b : b + bpb].mean() >= calm else bpb
        else:
            size = bpb if energy[b : b + 2 * bpb].mean() >= calm else 2 * bpb
        size = min(size, end - b)
        slots.append(Slot(b, size, float(beats[b + size] - beats[b]), float(energy[b : b + size].mean())))
        b += size
    return slots


class Scorer:
    """Per-sample quality curves, normalized across the whole project."""

    def __init__(self, analyses: dict[str, ClipAnalysis]):
        sharp = np.concatenate([np.log1p(a.sharpness) for a in analyses.values()])
        self.s_med = float(np.median(sharp))
        q75, q25 = np.percentile(sharp, [75, 25])
        self.s_iqr = float(q75 - q25) or 1.0
        motion = {mid: float(np.median(np.asarray(a.subj_motion) + 0.5 * np.asarray(a.cam_motion)))
                  for mid, a in analyses.items()}
        ranked = sorted(motion, key=motion.get)
        self.motion_level = {mid: i / max(len(ranked) - 1, 1) for i, mid in enumerate(ranked)}

    def curve(self, a: ClipAnalysis) -> np.ndarray:
        n = len(a.sharpness)
        sharp_z = np.clip((np.log1p(a.sharpness) - self.s_med) / self.s_iqr, -2, 2)
        t = np.arange(n) / a.sample_fps
        pidx = np.clip(np.round(t * PERSON_FPS).astype(int), 0, max(len(a.persons) - 1, 0))
        people = np.array([bool(a.persons[i].boxes) for i in pidx], float) if a.persons else np.zeros(n)
        subj = np.asarray(a.subj_motion)
        cam = np.asarray(a.cam_motion)
        q = (
            0.5 * sharp_z
            + 0.6 * people
            + 0.5 * np.clip(subj / 0.05, 0, 1)
            - np.clip(np.asarray(a.shake) / 0.02, 0, 3)
            - 4 * np.clip(np.asarray(a.clipped) - 0.25, 0, 1)
            - 2 * np.clip(cam - 0.15, 0, 1)  # whip pans
        )
        return q

    @staticmethod
    def best_window(q: np.ndarray, fps: float, shots: list[tuple[float, float]], d: float) -> Pick | None:
        k = max(1, round(d * fps))
        cs = np.concatenate([[0.0], np.cumsum(q)])
        best: Pick | None = None
        for s0, s1 in shots:
            lo, hi = s0 + HEAD_TRIM, s1 - TAIL_TRIM
            if hi - lo < d:
                continue
            starts = np.arange(math.ceil(lo * fps), math.floor((hi - d) * fps) + 1)
            starts = starts[starts + k <= len(q)]
            if not len(starts):
                continue
            means = (cs[starts + k] - cs[starts]) / k
            j = int(means.argmax())
            if best is None or means[j] > best.quality:
                best = Pick(src_in=round(starts[j] / fps, 3), quality=float(means[j]))
        return best


def framing(a: ClipAnalysis, m: MediaRef, src_in: float, d: float, aspect: float) -> Crop:
    cw = crop_width(m, aspect)
    if cw >= 0.999:
        return Crop(cx=0.5)
    path = crop_path(a, m, aspect)
    i0 = int(src_in * PERSON_FPS)
    i1 = max(i0 + 1, math.ceil((src_in + d) * PERSON_FPS))
    window = a.persons[i0:i1]
    cx = float(np.median(path[i0:i1])) if len(path[i0:i1]) else 0.5
    too_wide = group = crowd = 0
    for s in window:
        if not s.boxes:
            continue
        b = np.asarray(s.boxes)
        w = b[:, 2] - b[:, 0]
        h = b[:, 3] - b[:, 1]
        area = w * h * b[:, 4]
        order = np.argsort(area)[::-1]
        main = order[0]
        # a subject sprawled horizontally and wider than the window (lying in grass ~2.9:1,
        # mid-cartwheel). Upright or seated subjects (a face at a train window, ~0.9:1) get cropped,
        # even when their box is a little wider than the window.
        box_aspect = (w[main] * m.width) / max(h[main] * m.height, 1e-6)
        if w[main] > cw * 1.15 and box_aspect > 1.2:
            too_wide += 1
        # two or more people of similar size who can't share one window (the selfie)
        peers = order[area[order] >= 0.4 * area[main]]
        if len(peers) >= 2 and b[peers, 2].max() - b[peers, 0].min() > cw * 1.3:
            group += 1
        # a crowd with no dominant subject (München Hbf)
        if len(b) >= 5 and area[order[0]] < 2 * area[order[1]]:
            crowd += 1
    n = max(len(window), 1)
    mode = "fit" if max(too_wide, group, crowd) / n > 0.5 else "crop"
    return Crop(cx=round(cx, 4), mode=mode)


def plan(
    music: MusicAnalysis,
    song_path: str,
    media: list[MediaRef],
    analyses: dict[str, ClipAnalysis],
    fmt: OutputFormat,
    bars: int = 16,
    preset: str = "story",
    downbeat_shift: int = 0,
) -> Timeline:
    # downbeat_shift: move the whole grid by N beats when the tracker picked the wrong beat as "1"
    b0 = pick_window(music, bars) + downbeat_shift
    if b0 < 0 or b0 + bars * music.beats_per_bar >= len(music.beats):
        raise ValueError("downbeat_shift moves the window outside the song")
    slots = make_slots(music, b0, bars, preset)
    clips = [m for m in media if m.id in analyses]  # already in capture order from ingest
    scorer = Scorer(analyses)
    curves = {m.id: scorer.curve(analyses[m.id]) for m in clips}

    # Candidate units: each shot, split into chunks so a long clip can supply more than one shot
    # (fast presets need more shots than there are clips). Units stay in capture order.
    chunk = max(3.0, 2.5 * float(np.median([sl.seconds for sl in slots])))
    units: list[tuple[MediaRef, tuple[float, float]]] = []
    for m in clips:
        for s0, s1 in analyses[m.id].shots:
            k = max(1, int((s1 - s0) // chunk))
            edges = np.linspace(s0, s1, k + 1)
            units += [(m, (float(a), float(b))) for a, b in itertools.pairwise(edges)]
    if len(units) < len(slots):
        raise ValueError(f"{len(slots)} slots but only {len(units)} usable shots; use fewer bars or more clips")

    loud = float(np.median([sl.energy for sl in slots]))
    n, u = len(slots), len(units)
    score = np.full((u, n), -math.inf)
    picks: dict[tuple[int, int], Pick] = {}
    for j, (m, rng) in enumerate(units):
        a = analyses[m.id]
        for i, sl in enumerate(slots):
            # chunks are only a selection unit: the window may run past the chunk end within the shot
            shot = next(sh for sh in a.shots if sh[0] <= rng[0] < sh[1])
            pk = Scorer.best_window(curves[m.id], a.sample_fps, [(rng[0], max(rng[1], min(shot[1], rng[0] + sl.seconds + HEAD_TRIM + TAIL_TRIM)))], sl.seconds)
            if pk is None:
                continue
            bonus = 0.4 * (1 - abs(sl.energy - scorer.motion_level[m.id]))
            if m.slowmo_factor > 1 and sl.energy >= loud:
                bonus += 0.6
            score[j, i] = pk.quality + bonus
            picks[(j, i)] = pk

    # Monotonic alignment: best[i, j] = slot i takes unit j, units strictly increasing in capture
    # order; back-to-back chunks of the same clip pay a penalty so the edit keeps moving.
    same_clip_penalty = 1.5  # reuse is necessarily back-to-back (units are in capture order)
    media_idx = np.array([clips.index(m) for m, _ in units])
    best = np.full((n, u), -math.inf)
    back = np.full((n, u), -1, int)
    best[0] = score[:, 0]
    for i in range(1, n):
        for j in range(i, u):
            if not math.isfinite(score[j, i]):
                continue
            prev = best[i - 1, :j] - same_clip_penalty * (media_idx[:j] == media_idx[j])
            if not len(prev):
                continue
            k = int(prev.argmax())
            if math.isfinite(prev[k]):
                best[i, j] = prev[k] + score[j, i]
                back[i, j] = k
    j = int(best[n - 1].argmax())
    if not math.isfinite(best[n - 1, j]):
        raise ValueError("no feasible assignment: clips too short for the slots")
    chosen = [0] * n
    for i in range(n - 1, -1, -1):
        chosen[i] = j
        j = back[i, j]

    aspect = fmt.width / fmt.height
    segments = []
    for i, (sl, j) in enumerate(zip(slots, chosen, strict=True)):
        m = units[j][0]
        pk = picks[(j, i)]
        # alternates: best other clip per slot (one per clip), for quick swaps in the studio
        alt_best: dict[str, Candidate] = {}
        for k in range(u):
            mk = units[k][0]
            if mk.id == m.id or (k, i) not in picks:
                continue
            c = Candidate(media_id=mk.id, src_in=picks[(k, i)].src_in, score=round(float(score[k, i]), 3))
            if mk.id not in alt_best or c.score > alt_best[mk.id].score:
                alt_best[mk.id] = c
        alts = sorted(alt_best.values(), key=lambda c: c.score, reverse=True)[:3]
        segments.append(Segment(
            id=f"s{i:03d}",
            media_id=m.id,
            src_in=pk.src_in,
            start_beat=sl.start_beat,
            crop=framing(analyses[m.id], m, pk.src_in, sl.seconds, aspect),
            score=round(float(score[j, i]), 3),
            alternates=alts,
        ))

    end_beat = b0 + bars * music.beats_per_bar
    bar_seconds = music.beats_per_bar * 60.0 / music.tempo_bpm
    return Timeline(
        format=fmt,
        song=SongRef(path=song_path, start=music.beats[b0], end=music.beats[end_beat], fade_out=bar_seconds),
        beats=music.beats,
        downbeats=music.downbeats,
        beats_per_bar=music.beats_per_bar,
        segments=segments,
        end_beat=end_beat,
        downbeat_shift=downbeat_shift,
    )
