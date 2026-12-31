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


# ------------------------------------------------------------------ AI steps with a stand-in model


class FakeGrok:
    """Answers like Grok would, without a key: records what it was asked."""

    name, model = "grok", "grok-4.7"

    def __init__(self):
        self.calls = []

    def structured(self, system, text, schema, images=None, effort="medium"):
        from videofabriik.episode import ai

        self.calls.append({"schema": schema.__name__, "text": text, "images": len(images or [])})
        if schema is ai.Prep:
            return ai.Prep(screen_title="Experience Workspace / adaptTo()",
                           placements=[ai.Placement(index=0, at=12.0, reason="mentions the bridge"),
                                       ai.Placement(index=7, at=1.0, reason="not a real cut-in")])
        if schema is ai.Metadata:
            return ai.Metadata(titles=["A", "B", "C"], description="Lead paragraph.",
                               chapters=[ai.Chapter(at=4, title="Hello"), ai.Chapter(at=8, title="Too close"),
                                         ai.Chapter(at=60, title="Workspace"), ai.Chapter(at=9999, title="Past end")],
                               tags=["aem"], thumbnail_text="WORKSPACE")
        raise AssertionError(schema)


def _ep_with(tmp_path, monkeypatch, job: dict, examples: list[dict] | None = None):
    monkeypatch.setenv("VF_HOME", str(tmp_path))
    show = tmp_path / "shows" / "s1"
    show.mkdir(parents=True)
    (show / "show.yaml").write_text(yaml.safe_dump({"name": "Show One", "ai": {"provider": "grok"}}))
    if examples is not None:
        (show / "examples.yaml").write_text(yaml.safe_dump({"episodes": examples}))
    jd = tmp_path / "jobs" / "e1"
    (jd / "grabs").mkdir(parents=True)
    from PIL import Image

    Image.new("RGB", (64, 48), (200, 100, 50)).save(jd / "grabs" / "bridge.jpg")
    (jd / "job.yaml").write_text(yaml.safe_dump({"show": "s1", **job}))
    return load_episode("e1")


def test_prep_titles_and_places_with_images(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    ep = _ep_with(tmp_path, monkeypatch, {"title": "", "date": "2026-09-06",
                                          "inserts": [{"file": "grabs/bridge.jpg", "about": "the bridge"},
                                                      {"card": {"lines": ["x"]}, "at": "00:05"}]})
    assert ai.needs_prep(ep) == (True, [0])
    tr = Transcript(source="x", model="m", language="en", duration=30, segments=[
        Segment(start=1, end=3, text="hello there", words=_words("hello there", 1.0))])
    llm = FakeGrok()
    res = ai.prep(ep, tr, llm)
    assert res.screen_title == "Experience Workspace / adaptTo()"
    assert [p.index for p in res.placements] == [0]          # index 7 is not an unplaced cut-in: dropped
    assert llm.calls[0]["images"] == 1 and "screen_title wanted: yes" in llm.calls[0]["text"]


def test_examples_exclude_episodes_after_the_recording(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    eps = [{"date": "20260909", "title": "Ep20 as published", "description": "leak"},
           {"date": "20260701", "title": "Earlier one", "description": "fine",
            "chapters": [{"at": 45, "title": "Topic"}]}]
    ep = _ep_with(tmp_path, monkeypatch, {"title": "t", "date": "2026-09-06"}, eps)
    text = ai.examples(ep)
    assert "Earlier one" in text and "00:45 Topic" in text
    assert "leak" not in text


def test_metadata_chapters_are_youtube_valid(tmp_path, monkeypatch):
    from videofabriik.episode import ai
    from videofabriik.episode.plan import EditPlan, Piece

    ep = _ep_with(tmp_path, monkeypatch, {"title": "t", "links": ["https://example.org"]}, [])
    plan = EditPlan(width=640, height=360, fps=30, pieces=[Piece(m0=0, m1=120, out0=0)], duration=120)
    tr = Transcript(source="x", model="m", language="en", duration=120, segments=[
        Segment(start=1, end=3, text="hello", words=_words("hello", 1.0))])
    meta = ai.metadata(ep, tr, plan, FakeGrok())
    assert [c.at for c in meta.chapters] == [0.0, 60]        # snapped to 0, too-close and past-end dropped
    md = ai.youtube_md(ep, meta, "grok (grok-4.7)")
    assert "In this video:\n00:00 Hello\n01:00 Workspace" in md


def test_untitled_episode_without_ai_keeps_a_clean_title_card(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    ep = _ep_with(tmp_path, monkeypatch, {"title": "", "episode": 21})
    ep.show.ai.provider = None
    llm, why = ai.provider_for(ep)
    assert llm is None and "provider" in why


def test_sentences_split_on_punctuation_gaps_and_length():
    from videofabriik.episode.ai import sentences

    w = _words("one two three. four five six seven", gaps={5: 2.0})
    got = sentences(w, max_words=28, gap=1.2)
    assert [t for _, t in got] == ["one two three.", "four five", "six seven"]
    assert got[1][0] == pytest.approx(w[3].start)
    assert len(sentences(_words(" ".join(["x"] * 60)), max_words=28)) == 3


def test_clear_spot_moves_auto_cut_ins_off_overlays():
    from videofabriik.episode.plan import _clear_spot

    warn: list[str] = []
    blocks = [(10.0, 17.0, "title card"), (20.0, 26.0, "a card")]
    assert _clear_spot(12.0, 18.0, False, blocks, "x", warn) == pytest.approx((26.4, 32.4))
    assert "moved" in warn[-1]
    t0, t1 = _clear_spot(12.0, 60.0, True, blocks, "rec", warn)      # sticky: keeps its end
    assert t0 == pytest.approx(26.4) and t1 == 60.0
    assert _clear_spot(30.0, 35.0, False, blocks, "free", warn) == (30.0, 35.0)
    far = [(10.0, 50.0, "long recording")]
    assert _clear_spot(12.0, 15.0, False, far, "y", warn) == (12.0, 15.0)   # > 25 s away: left as placed
    assert "no clear spot" in warn[-1]


def test_prep_prompt_drops_slate_and_lists_keep_clear(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    ep = _ep_with(tmp_path, monkeypatch, {"title": "", "inserts": [
        {"card": {"lines": ["Let's talk"]}, "at": "00:20", "duration": 5},
        {"file": "grabs/bridge.jpg", "about": "the bridge"}]})
    words = _words("GoPro, start recording. Hi there and welcome. We crossed the bridge today.", start=1.0)
    tr = Transcript(source="x", model="m", language="en", duration=60,
                    segments=[Segment(start=1, end=10, text="", words=words)])
    llm = FakeGrok()
    ai.prep(ep, tr, llm)
    text = llm.calls[0]["text"]
    assert "GoPro" not in text and "Hi there and welcome." in text
    assert "the title card" in text and "already placed: Let's talk" in text
    assert "Experience Workspace / adaptTo() / DC" not in ai.PREP_SYSTEM       # no Ep20 answer in the prompt


def test_package_is_cached_for_deliver(tmp_path, monkeypatch):
    from videofabriik.episode import ai
    from videofabriik.episode import job as job_mod
    from videofabriik.episode.plan import EditPlan, Piece

    ep = _ep_with(tmp_path, monkeypatch, {"title": "t", "episode": 3})
    work = ep.dir / "work"
    work.mkdir()
    (work / "plan.json").write_text(EditPlan(width=640, height=360, fps=30, duration=120,
                                             pieces=[Piece(m0=0, m1=120, out0=0)]).model_dump_json())
    Transcript(source="x", model="m", language="en", duration=120, segments=[
        Segment(start=1, end=3, text="hello", words=_words("hello", 1.0))]).save(work / "transcript.json")
    llm = FakeGrok()
    monkeypatch.setattr(ai, "provider_for", lambda ep: (llm, ""))
    r = job_mod.Runner(ep.dir, echo=lambda m: None)
    r.package()
    r.package()
    assert sum(c["schema"] == "Metadata" for c in llm.calls) == 1
    assert "written by grok (grok-4.7)" in (ep.dir / "out" / "youtube.md").read_text()
    r.package(force=True)
    assert sum(c["schema"] == "Metadata" for c in llm.calls) == 2


def test_join_fragments_rejoins_split_words_across_segments():
    from videofabriik.episode.transcribe import join_fragments

    a = _words("it's kind of like DA.", 0.0, step=0.3)
    b = [Word(start=a[-1].end + 0.1, end=a[-1].end + 0.3, text="2"),
         Word(start=a[-1].end + 0.3, end=a[-1].end + 0.5, text=".0,"),
         Word(start=a[-1].end + 0.6, end=a[-1].end + 0.8, text="if"),
         Word(start=a[-1].end + 0.9, end=a[-1].end + 1.1, text="multi"),
         Word(start=a[-1].end + 1.1, end=a[-1].end + 1.3, text="-user"),
         Word(start=a[-1].end + 1.4, end=a[-1].end + 1.6, text="docs"),
         Word(start=a[-1].end + 1.6, end=a[-1].end + 1.7, text=".da"),
         Word(start=a[-1].end + 1.7, end=a[-1].end + 1.9, text=".live")]
    tr = Transcript(source="x", model="m", language="en", duration=10, segments=[
        Segment(start=0, end=2, text="", words=a), Segment(start=2, end=5, text="", words=b)])
    tr = join_fragments(tr)
    assert tr.segments[1].text == "2.0, if multi-user docs.da.live"
    assert tr.segments[0].words[-1].text == "DA."
