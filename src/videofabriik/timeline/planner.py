"""Auto-cutter: song window -> slots on the beat grid -> clips assigned in story order -> Timeline.

1. Window: the best N-bar stretch of the song. It starts on a downbeat, prefers a phrase boundary
   (every 4 bars), and scores high on energy and a strong first hit.
2. Slots: cut positions on the grid (rules in docs/EDITING-GUIDE.md).
   - `short-highlights` (Shorts): 4-beat shots, 2+2 in the loudest bars (alternating, never every
     bar), 8-beat holds only across two quiet bars inside one phrase. Bar 1 is the hook.
   - `story` (full-song, from Tad's long-form reference edits): 1-2 bar shots.
   - `hype`: 2-beat and 1-bar shots.
3. Assignment: monotonic dynamic programming over candidate units in capture order (skipping
   allowed), so the edit moves through the trip in sequence. With `hook=best`, slot 0 is a cold
   open: the strongest shot, taken out of order, and its clip isn't reused. Long shots are split
   into chunks so one clip can supply several shots. Back-to-back picks from the same clip, or the
   same activity (a time/GPS cluster), pay a penalty, so the montage shows many different things.
   Each score adds the best window's quality, a motion-vs-music energy match, a slow-mo bonus on
   slots of a bar or more (and a penalty on shorter ones), and, with `closer=calm`, a bonus for a
   calm final shot.
4. Each pick gets its in-point (best window), a 9:16 framing (crop that follows the subject, or the
   whole frame on a blurred fill when the subject is too wide or it's a crowd), and the top 3
   alternates for the studio.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from datetime import UTC, datetime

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


def make_slots(music: MusicAnalysis, b0: int, bars: int, preset: str = "story", hold_beats: int = 8,
               flurry_beats: int = 2) -> list[Slot]:
    beats = np.asarray(music.beats)
    energy = np.asarray(music.beat_energy)
    bpb = music.beats_per_bar
    end = b0 + bars * bpb

    def slot(b: int, size: int) -> Slot:
        return Slot(b, size, float(beats[b + size] - beats[b]), float(energy[b : b + size].mean()))

    if preset == "short-highlights":
        bar_e = np.array([energy[b0 + k * bpb : b0 + (k + 1) * bpb].mean() for k in range(bars)])
        hi, lo = np.percentile(bar_e, 65), np.percentile(bar_e, 30)
        slots, k, flurry = [], 0, False
        while k < bars:
            b = b0 + k * bpb
            if k == 0:  # the hook gets a full bar
                slots.append(slot(b, bpb))
                k += 1
            elif bar_e[k] >= hi:  # loud: alternate a split bar (2+2) and a whole bar, never metronomic
                flurry = not flurry
                if flurry and flurry_beats < bpb and bpb % flurry_beats == 0:
                    slots += [slot(b + o, flurry_beats) for o in range(0, bpb, flurry_beats)]
                else:
                    slots.append(slot(b, bpb))
                k += 1
            elif (hold_beats >= 2 * bpb and k + 1 < bars and bar_e[k] <= lo and bar_e[k + 1] <= lo
                  and (k + 1) % 4 != 0):  # two quiet bars inside one phrase: an 8-beat hold
                slots.append(slot(b, 2 * bpb))
                k += 2
            else:
                slots.append(slot(b, bpb))
                k += 1
        return slots

    calm = np.percentile(energy[b0:end], 40)
    slots, b = [], b0
    while b < end:
        if preset == "hype":
            size = 2 if energy[b : b + bpb].mean() >= calm else bpb
        else:
            size = bpb if energy[b : b + 2 * bpb].mean() >= calm else 2 * bpb
        size = min(size, end - b)
        slots.append(slot(b, size))
        b += size
    return slots


def moments(media: list[MediaRef], gap_minutes: float = 3.0, gap_meters: float = 150.0) -> dict[str, int]:
    """Cluster clips into activities: a new activity starts after a time gap or a move in place."""
    out, last, mid = {}, None, -1
    for m in media:  # capture order
        new = last is None or m.created is None or last.created is None
        if not new:
            dt = abs((_aware(m.created) - _aware(last.created)).total_seconds()) / 60
            new = dt > gap_minutes or _meters(last, m) > gap_meters
        if new:
            mid += 1
        out[m.id] = mid
        last = m
    return out


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _meters(a: MediaRef, b: MediaRef) -> float:
    if None in (a.lat, a.lon, b.lat, b.lon):
        return 0.0
    la1, lo1, la2, lo2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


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


@dataclass
class Follow:
    """One slot's pick from an AI shot list (timeline/shotlist.py)."""

    media_id: str
    start_hint: float | None = None
    role: str | None = None
    reason: str | None = None
    text: str | None = None


def plan_grid(music: MusicAnalysis, bars: int, preset: str, hold_beats: int = 8, flurry_beats: int = 2,
              downbeat_shift: int = 0) -> tuple[int, list[Slot]]:
    """The song window and its slots. Shared by plan() and the shot-list step, so both see one grid."""
    # downbeat_shift: move the whole grid by N beats when the tracker picked the wrong beat as "1"
    b0 = pick_window(music, bars) + downbeat_shift
    if b0 < 0 or b0 + bars * music.beats_per_bar >= len(music.beats):
        raise ValueError("downbeat_shift moves the window outside the song")
    return b0, make_slots(music, b0, bars, preset, hold_beats, flurry_beats)


def plan(
    music: MusicAnalysis,
    song_path: str,
    media: list[MediaRef],
    analyses: dict[str, ClipAnalysis],
    fmt: OutputFormat,
    bars: int = 16,
    preset: str = "story",
    downbeat_shift: int = 0,
    hook: str = "first",
    closer: str = "any",
    hold_beats: int = 8,
    flurry_beats: int = 2,
    moment_gap_minutes: float = 3.0,
    follow: dict[int, Follow] | None = None,
) -> Timeline:
    """follow: per-slot picks from an AI shot list. Each is honored when the clip can fill the
    slot (best window near its start_hint); otherwise the planner's own pick stays, with a note."""
    b0, slots = plan_grid(music, bars, preset, hold_beats, flurry_beats, downbeat_shift)
    clips = [m for m in media if m.id in analyses]  # already in capture order from ingest
    scorer = Scorer(analyses)
    curves = {m.id: scorer.curve(analyses[m.id]) for m in clips}
    activity = moments(clips, moment_gap_minutes)
    bpb = music.beats_per_bar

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

    n, u = len(slots), len(units)
    score = np.full((u, n), -math.inf)
    picks: dict[tuple[int, int], Pick] = {}
    for j, (m, rng) in enumerate(units):
        a = analyses[m.id]
        level = scorer.motion_level[m.id]
        for i, sl in enumerate(slots):
            # chunks are only a selection unit: the window may run past the chunk end within the shot
            shot = next(sh for sh in a.shots if sh[0] <= rng[0] < sh[1])
            pk = Scorer.best_window(curves[m.id], a.sample_fps, [(rng[0], max(rng[1], min(shot[1], rng[0] + sl.seconds + HEAD_TRIM + TAIL_TRIM)))], sl.seconds)
            if pk is None:
                continue
            bonus = 0.4 * (1 - abs(sl.energy - level))
            if m.slowmo_factor > 1:  # slow-mo needs time to read
                bonus += 0.6 if sl.beats >= bpb else -0.6
            if closer == "calm" and i == n - 1:
                bonus += 0.5 * (1 - level)
            score[j, i] = pk.quality + bonus
            picks[(j, i)] = pk

    # Cold open: slot 0 gets the strongest shot from anywhere in the trip; its clip isn't reused.
    # A hook needs a clear subject doing something: crowds and letterboxed "fit" shots are out,
    # and slow-mo, motion and people in frame count extra.
    first_dp = 0
    hook_unit = None
    if hook == "best":
        aspect = fmt.width / fmt.height
        hook_score = np.full(u, -math.inf)
        for j, (m, _) in enumerate(units):
            if (j, 0) not in picks:
                continue
            a = analyses[m.id]
            pk = picks[(j, 0)]
            if framing(a, m, pk.src_in, slots[0].seconds, aspect).mode == "fit":
                continue
            i0, i1 = int(pk.src_in * PERSON_FPS), int((pk.src_in + slots[0].seconds) * PERSON_FPS) + 1
            people = np.mean([bool(ps.boxes) for ps in a.persons[i0:i1]]) if a.persons[i0:i1] else 0.0
            hook_score[j] = (score[j, 0] + 0.5 * scorer.motion_level[m.id] + 0.5 * people
                             + (0.4 if m.slowmo_factor > 1 else 0.0))
        hook_unit = int(hook_score.argmax())
        if not math.isfinite(hook_score[hook_unit]):
            raise ValueError("no clip can fill the hook slot")
        hook_media = units[hook_unit][0].id
        for j, (m, _) in enumerate(units):
            if m.id == hook_media:
                score[j, 1:] = -math.inf
        first_dp = 1

    # Monotonic alignment over the remaining slots: best[i, j] = slot i takes unit j, units strictly
    # increasing in capture order. Back-to-back picks from one clip, or one activity, are penalized.
    # reuse of a clip is necessarily back-to-back (units are in capture order); highlights want
    # distinct activities, so they pay more for it
    same_clip_penalty = 4.0 if preset == "short-highlights" else 1.5
    same_activity_penalty = 0.5
    media_idx = np.array([clips.index(m) for m, _ in units])
    act_idx = np.array([activity[m.id] for m, _ in units])
    best = np.full((n, u), -math.inf)
    back = np.full((n, u), -1, int)
    best[first_dp] = score[:, first_dp]
    for i in range(first_dp + 1, n):
        for j in range(i - first_dp, u):
            if not math.isfinite(score[j, i]):
                continue
            same_clip = media_idx[:j] == media_idx[j]
            same_act = (act_idx[:j] == act_idx[j]) & ~same_clip
            prev = best[i - 1, :j] - same_clip_penalty * same_clip - same_activity_penalty * same_act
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
    for i in range(n - 1, first_dp - 1, -1):
        chosen[i] = j
        j = back[i, j]
    if hook_unit is not None:
        chosen[0] = hook_unit

    aspect = fmt.width / fmt.height
    assigned: list[tuple[MediaRef, Pick, float]] = [
        (units[j][0], picks[(j, i)], float(score[j, i])) for i, j in enumerate(chosen)
    ]
    roles: list[str | None] = [None] * n
    notes: list[str | None] = [None] * n
    texts: list[str | None] = [None] * n
    by_id = {m.id: m for m in clips}
    for i, f in (follow or {}).items():
        if not 0 <= i < n:
            continue
        m = by_id.get(f.media_id)
        if m is None:
            notes[i] = "shot list pick isn't in this project; planner's choice"
            continue
        a, sl = analyses[m.id], slots[i]
        ranges = a.shots
        if f.start_hint is not None:  # stay near the moment the model asked for
            h = f.start_hint
            ranges = [(max(s0, h - 1.0 - HEAD_TRIM), min(s1, h + sl.seconds + 1.0 + TAIL_TRIM))
                      for s0, s1 in a.shots if s0 <= h + sl.seconds and s1 >= h]
        pk = Scorer.best_window(curves[m.id], a.sample_fps, ranges, sl.seconds) or \
            Scorer.best_window(curves[m.id], a.sample_fps, a.shots, sl.seconds)
        if pk is None:
            notes[i] = f"shot list wanted {m.name}, too short for {sl.seconds:.1f}s; planner's choice"
            continue
        assigned[i] = (m, pk, pk.quality)
        roles[i], notes[i], texts[i] = f.role, f.reason, f.text

    segments = []
    for i, (sl, (m, pk, sc)) in enumerate(zip(slots, assigned, strict=True)):
        # alternates: best other clip per slot (one per clip), for quick swaps in the studio
        alt_best: dict[str, Candidate] = {}
        for k in range(u):
            mk = units[k][0]
            if mk.id == m.id or (k, i) not in picks or not math.isfinite(score[k, i]):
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
            score=round(sc, 3),
            role=roles[i],
            note=notes[i],
            text=texts[i],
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
