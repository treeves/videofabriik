import itertools
from datetime import UTC, datetime, timedelta

import numpy as np

from videofabriik.analysis.clips import ClipAnalysis, PersonSample
from videofabriik.analysis.music import MusicAnalysis
from videofabriik.timeline.model import MediaRef
from videofabriik.timeline.planner import FORMATS, make_slots, pick_window, plan


def _music(bpm=125.0, seconds=60.0, loud_from=8.0):
    period = 60 / bpm
    beats = [0.2 + i * period for i in range(int((seconds - 0.2) / period))]
    energy = [0.2 if b < loud_from else 0.9 for b in beats]
    return MusicAnalysis(
        source="song.wav", duration=seconds, tempo_bpm=bpm, beats_per_bar=4, beats=beats,
        downbeats=beats[::4], beat_energy=energy, beat_onset=[0.5] * len(beats),
    )


def _clip(i, seconds=12.0, slowmo=False, people=True):
    m = MediaRef(id=f"m{i}", path=f"/x/clip{i}.mp4", duration=seconds, fps=30, width=3840, height=2160,
                 created=datetime(2026, 10, 3, tzinfo=UTC) + timedelta(minutes=i),
                 slowmo_factor=8.0 if slowmo else 1.0)
    n = int(seconds * 10)
    rng = np.random.default_rng(i)
    a = ClipAnalysis(
        media_id=m.id, duration=seconds, sample_fps=10,
        sharpness=list(1500 + 300 * rng.random(n)), luma=[0.5] * n, clipped=[0.0] * n,
        cam_motion=[0.01] * n, subj_motion=list(0.03 * rng.random(n)), shake=[0.002] * n,
        persons=[PersonSample(t=k / 2, boxes=[[0.45, 0.2, 0.55, 0.9, 0.9]] if people else [])
                 for k in range(int(seconds * 2))],
        transitions=[], shots=[(0.0, seconds)],
    )
    return m, a


def test_window_prefers_the_loud_part_and_starts_on_a_downbeat():
    music = _music()
    b0 = pick_window(music, bars=4)
    assert music.beats[b0] >= 8.0
    assert b0 % 4 == 0


def test_story_slots_are_whole_bars_and_tile_the_window():
    music = _music()
    b0 = pick_window(music, bars=8)
    slots = make_slots(music, b0, 8, "story")
    assert all(s.beats in (4, 8) for s in slots)
    assert slots[0].start_beat == b0
    assert sum(s.beats for s in slots) == 32


def test_plan_keeps_capture_order_and_frames_tile():
    music = _music()
    pairs = [_clip(i, slowmo=(i == 3)) for i in range(8)]
    media = [m for m, _ in pairs]
    analyses = {m.id: a for m, a in pairs}
    tl = plan(music, "song.wav", media, analyses, FORMATS["short"], bars=4)

    order = [int(s.media_id[1:]) for s in tl.segments]
    assert order == sorted(order) and len(set(order)) == len(order)
    frames = tl.segment_frames()
    assert frames[0][1] == 0
    assert all(a[2] == b[1] for a, b in itertools.pairwise(frames))
    for seg, f0, f1 in frames:
        assert seg.src_in >= 0.4  # head trim respected
        assert seg.src_in + (f1 - f0) / 30 <= 12.0 - 0.3 + 1e-6
        assert seg.crop and seg.crop.mode == "crop"


def test_window_skips_irregular_beats():
    music = _music(loud_from=0.0)  # uniformly loud, so only regularity decides
    beats = list(music.beats)
    beats[5] = (beats[4] + beats[5]) / 2  # a double-time glitch in bar 2
    music.beats = beats
    b0 = pick_window(music, bars=4)
    assert b0 >= 8  # starts after the glitch


def test_short_highlights_slots_follow_the_pacing_rules():
    from videofabriik.timeline.planner import make_slots

    music = _music(seconds=90.0, loud_from=0.0)
    # bar-level energy: quiet pair, loud stretch, quiet pair, mid...
    bar_energy = [0.9, 0.2, 0.2, 0.9, 0.9, 0.9, 0.9, 0.5, 0.5, 0.2, 0.2, 0.9, 0.9, 0.5, 0.5, 0.5] * 3
    music.beat_energy = [bar_energy[i // 4 % len(bar_energy)] for i in range(len(music.beats))]
    slots = make_slots(music, 0, 16, "short-highlights", hold_beats=8, flurry_beats=2)
    assert slots[0].beats == 4  # hook
    assert {s.beats for s in slots} <= {2, 4, 8}
    assert sum(s.beats for s in slots) == 64
    for s in slots:
        if s.beats == 8:  # holds stay inside a 4-bar phrase
            assert (s.start_beat // 4) % 4 != 3
    assert any(s.beats == 2 for s in slots) and any(s.beats == 8 for s in slots)
    # a 2+2 bar is never followed by another 2+2 bar
    split_bars = sorted({s.start_beat // 4 for s in slots if s.beats == 2})
    assert all(b - a > 1 for a, b in itertools.pairwise(split_bars))
    # no holds when the brief caps shots at one bar
    assert all(s.beats <= 4 for s in make_slots(music, 0, 16, "short-highlights", hold_beats=4))


def test_hook_best_cold_opens_on_the_strongest_clip():
    music = _music()
    pairs = [_clip(i) for i in range(10)]
    pairs[6] = _clip(6, slowmo=True)  # a slow-mo hero late in the trip
    media = [m for m, _ in pairs]
    analyses = {m.id: a for m, a in pairs}
    tl = plan(music, "song.wav", media, analyses, FORMATS["short"], bars=4,
              preset="short-highlights", hook="best", closer="calm")
    assert tl.segments[0].media_id == "m6"
    rest = [int(s.media_id[1:]) for s in tl.segments[1:]]
    assert 6 not in rest and rest == sorted(rest)


def test_moments_split_on_time_and_place():
    from videofabriik.timeline.planner import moments

    base = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    mk = lambda i, minutes, lat: MediaRef(id=f"m{i}", path="x", duration=5, fps=30, width=1, height=1,
                                          created=base + timedelta(minutes=minutes), lat=lat, lon=13.4)
    media = [mk(0, 0, 52.519), mk(1, 1, 52.519), mk(2, 10, 52.519), mk(3, 11, 52.530)]
    got = moments(media, gap_minutes=3)
    assert got["m0"] == got["m1"] != got["m2"] != got["m3"]


def test_brief_loads_from_yaml(tmp_path):
    from videofabriik.timeline.brief import Brief

    p = tmp_path / "brief.yaml"
    p.write_text("intent: highlights\nformat: full\nbars: 24\npacing:\n  hold_beats: 4\nhook: first\n")
    b = Brief.load(p)
    assert (b.format, b.bars, b.pacing.hold_beats, b.hook, b.resolved_preset) == ("full", 24, 4, "first", "story")
    assert Brief().resolved_preset == "short-highlights"
