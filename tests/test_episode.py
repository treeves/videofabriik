"""Episode pipeline: anchors, tightening, plan placement, sync, captions, job/show loading."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from videofabriik.episode import anchors
from videofabriik.episode import plan as plan_mod
from videofabriik.episode import sync as sync_mod
from videofabriik.episode.spec import load_episode, parse_time
from videofabriik.episode.transcribe import Segment, Transcript, Word, apply_fixes, caption_lines


def _words(text: str, start: float = 0.0, step: float = 0.4, gaps: dict[int, float] | None = None) -> list[Word]:
    out, t = [], start
    for i, w in enumerate(text.split()):
        t += (gaps or {}).get(i, 0.0)
        out.append(Word(start=t, end=t + step * 0.8, text=w))
        t += step
    return out


def test_parse_time():
    assert parse_time("06:10") == 370
    assert parse_time("1:02:03") == 3723
    assert parse_time(75) == 75.0
    assert parse_time("the munich meetup") is None
    assert parse_time(None) is None


def test_find_phrase_prefers_next_mention():
    w = _words("we went to Munich last year and Munich is lovely in October and Munich again")
    first = anchors.find_phrase(w, "Munich")
    assert first[0] == pytest.approx(w[3].start)
    later = anchors.find_phrase(w, "munich", after=w[4].start)
    assert later[0] == pytest.approx(w[7].start)
    fuzzy = anchors.find_phrase(w, "lovely in octobre")
    assert fuzzy is not None and fuzzy[0] == pytest.approx(w[9].start)
    assert anchors.find_phrase(w, "barcelona marathon") is None


def test_resolve_errors_name_closest():
    w = _words("this is the experience workspace demo")
    with pytest.raises(anchors.AnchorError, match="closest"):
        anchors.resolve("quantum toaster", w, what="inserts[0].at")


def test_fixes_merge_words():
    tr = Transcript(source="x", model="m", language="en", duration=5, segments=[
        Segment(start=0, end=3, text="", words=_words("the adapt to conference."))])
    tr = apply_fixes(tr, {"adapt to conference": "adaptTo() conference"})
    assert [w.text for w in tr.words] == ["the", "adaptTo() conference."]


def test_tighten_cuts_long_pauses_only():
    w = _words("one two three four five six", gaps={3: 5.0})   # 5 s pause before "four"
    spans = plan_mod.tighten(w, 0.0, w[-1].end, "natural")
    assert len(spans) == 2
    kept_gap = spans[1][0] - spans[0][1]
    assert kept_gap > 4.0                       # the removed stretch
    assert plan_mod.tighten(w, 0.0, w[-1].end, "raw") == [(0.0, w[-1].end)]


def test_caption_lines_break_on_sentences_and_length():
    w = _words("Hello there. This is a much longer sentence that keeps going and going past the limit")
    lines = caption_lines(w, max_chars=30)
    assert lines[0][2] == "Hello there."
    assert all(len(t) <= 30 for _, _, t in lines)


def test_sync_finds_offset_and_drift():
    rng = np.random.default_rng(3)
    sr = sync_mod.FINE_RATE
    dur = 120
    # speech-like bursts: noise gated by a slow random envelope
    env = np.repeat(rng.random(dur * 10) > 0.5, sr // 10).astype(np.float32)
    master = (rng.standard_normal(dur * sr).astype(np.float32) * env) * 0.3
    offset = 7.25           # the camera started 7.25 s after the recorder
    rec = master[int(offset * sr):] + rng.standard_normal(len(master) - int(offset * sr)).astype(np.float32) * 0.05
    res = sync_mod.sync_recording(sync_mod._envelope(master, sr), master, sync_mod._envelope(rec, sr), rec, "cam")
    assert res.offset == pytest.approx(offset, abs=0.002)
    assert abs(res.drift) < 5e-5
    assert res.to_rec(res.to_master(30.0)) == pytest.approx(30.0)


def test_box_keeps_aspect_and_bounds():
    x, y, w, h = plan_mod.box("large", "left", 1920, 1080, 2560, 1440, (1497, 43, 1024, 576))
    assert abs(w / h - 16 / 9) < 0.02
    assert 0 <= x and x + w <= 2560 and 0 <= y and y + h <= 1440
    x, y, w, h = plan_mod.box("small", "right", 1000, 1000, 2560, 1440, (1497, 43, 1024, 576))
    assert y >= 43 + 576                      # pushed below the face window


def test_load_episode_merges_show_and_job(tmp_path, monkeypatch):
    monkeypatch.setenv("VF_HOME", str(tmp_path))
    show = tmp_path / "shows" / "s1"
    show.mkdir(parents=True)
    (show / "show.yaml").write_text(yaml.safe_dump({
        "name": "Show One", "glossary": ["AEM"], "captions": {"burn_in": False, "style": "clean"},
        "people": {"tad": {"name": "Tad Reeves", "title": "Principal Architect"}}}))
    job = tmp_path / "jobs" / "e1"
    job.mkdir(parents=True)
    (job / "job.yaml").write_text(yaml.safe_dump({
        "show": "s1", "title": "Test", "captions": {"burn_in": True}, "glossary": ["adaptTo()"],
        "inserts": [{"file": "grabs/a.png", "at": "01:00"}, {"card": {"lines": ["Hi"]}, "at": "a phrase"}]}))
    ep = load_episode("e1")
    assert ep.show.captions.burn_in is True and ep.show.captions.style == "clean"
    assert ep.show.glossary == ["AEM", "adaptTo()"]
    assert ep.job.inserts[1].card.lines == ["Hi"]
    assert ep.show.root == show


def test_slate_chatter_is_trimmed():
    w = _words("All right GoPro, start recording. Are you both recording? GoPro, start recording. Hi there "
               "welcome to the show and thanks a lot for listening GoPro, stop recording.")
    i0, i1 = plan_mod.slate_bounds(w)
    assert w[i0].text == "Hi"
    assert w[i1].text == "listening"
