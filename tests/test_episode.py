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
    """Answers like Grok would, without a key: records what it was asked. Places every listed cut-in at
    `sentence` (default: the last sentence it was shown), plus one bogus index it should drop."""

    name, model = "grok", "grok-4.7"

    def __init__(self, sentence: int | None = None, mode: str = "moment", end: int | None = None,
                 fixes: list | None = None):
        self.calls = []
        self.sentence, self.mode, self.end, self.fixes = sentence, mode, end, fixes or []

    def prep_calls(self) -> int:
        return sum(c["schema"] == "Prep" for c in self.calls)

    def structured(self, system, text, schema, images=None, effort="medium"):
        import re

        from videofabriik.episode import ai

        self.calls.append({"schema": schema.__name__, "text": text, "images": len(images or []), "system": system})
        if schema is ai.Prep:
            ids = [int(x) for x in re.findall(r"^\[S(\d+) ", text, re.MULTILINE)]
            listed = [int(x) for x in re.findall(r"^(\d+): ", text, re.MULTILINE)]
            sid = self.sentence if self.sentence is not None else ids[-1]
            return ai.Prep(screen_title="Experience Workspace / adaptTo()",
                           placements=[*(ai.Placement(index=i, mode=self.mode, sentence_id=sid, end_sentence_id=self.end,
                                                      reason="mentions the bridge") for i in listed),
                                       ai.Placement(index=7, mode="moment", sentence_id=0, end_sentence_id=None,
                                                    reason="not a real cut-in")])
        if schema is ai.Proofread:
            return ai.Proofread(fixes=self.fixes)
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
    base = plan_mod.EditPlan(width=640, height=360, fps=30, pieces=[plan_mod.Piece(m0=0, m1=30, out0=2)], duration=32)
    title, got = ai.prep(ep, tr, llm, base)
    assert title == "Experience Workspace / adaptTo()"
    assert list(got) == [0]                                  # index 7 is not an unplaced cut-in: dropped
    assert got[0]["mode"] == "moment" and got[0]["m0"] == pytest.approx(1.0) and got[0]["sentence"] == 0
    assert llm.calls[0]["images"] == 1 and "screen_title wanted: yes" in llm.calls[0]["text"]
    assert "[S0 00:03-00:03] hello there" in llm.calls[0]["text"]       # output clock: the piece starts at 2 s


def test_prep_topic_span_keeps_the_stretch_in_order(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    ep = _ep_with(tmp_path, monkeypatch, {"title": "t", "inserts": [{"file": "grabs/bridge.jpg", "about": "a panel"}]})
    words = _words("One thing. Two things. Three things. Four.", 1.0)
    tr = Transcript(source="x", model="m", language="en", duration=30,
                    segments=[Segment(start=1, end=6, text="", words=words)])
    base = plan_mod.EditPlan(width=640, height=360, fps=30, pieces=[plan_mod.Piece(m0=0, m1=30, out0=0)], duration=30)
    _, got = ai.prep(ep, tr, FakeGrok(sentence=3, mode="topic_span", end=1), base)   # given backwards
    assert got[0]["mode"] == "topic_span" and (got[0]["sentence"], got[0]["end_sentence"]) == (1, 3)
    assert got[0]["m0"] == pytest.approx(words[2].start) and got[0]["m1"] == pytest.approx(words[-1].end)
    _, got = ai.prep(ep, tr, FakeGrok(sentence=2, mode="topic_span", end=None), base)
    assert got[0]["mode"] == "moment"                        # a span with no end is a moment
    placed = ai.to_placed({"0": got[0], "1": 12.5})          # old placed.json stored bare seconds
    assert placed[0].mode == "moment" and placed[1].m0 == 12.5


def test_examples_exclude_episodes_after_the_recording(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    eps = [{"date": "20260909", "title": "Ep20 as published", "description": "leak"},
           {"date": "20260701", "title": "Earlier one", "description": "fine",
            "chapters": [{"at": 45, "title": "Topic"}]}]
    ep = _ep_with(tmp_path, monkeypatch, {"title": "t", "date": "2026-09-06"}, eps)
    text = ai.examples(ep)
    assert "Earlier one" in text and "00:45 Topic" in text
    assert "leak" not in text


def test_typical_length_uses_earlier_description_bodies(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    body = "Lead sentence here!  Discussing:\n\n* one\n* two"
    eps = [{"date": "20260909", "title": "later", "description": "x" * 5000},
           {"date": "20260701", "title": "a", "description": body + "\n\nIn this video:\n00:45 Topic\n01:30 More"},
           {"date": "20260601", "title": "b", "description": body + "\n\nArbory Digital: https://example.org"}]
    ep = _ep_with(tmp_path, monkeypatch, {"title": "t", "date": "2026-09-06"}, eps)
    ep.show.description_footer = "Arbory Digital: https://example.org\n"
    assert ai.description_body(eps[1]["description"]) == body
    assert ai.description_body(eps[2]["description"], ep.show.description_footer) == body
    assert ai._typical_length(ep) == len(body)              # the later 5000-character one is not counted
    text = ai.examples(ep)
    assert text.count("00:45 Topic") == 1 and "Arbory Digital" not in text   # no parsed chapters: kept as written
    mid = "Lead.\n0:00 - Tickets\n2:16 – Sessions: what to see\n\nSubscribe for more!"
    assert ai.description_body(mid) == "Lead.\n\nSubscribe for more!"      # chapter lines mid-description too


def test_show_style_goes_into_the_prompts(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    ep = _ep_with(tmp_path, monkeypatch, {"title": "t"})
    assert "mountain" not in ai.PREP_SYSTEM + ai.META_SYSTEM and "Discussing" not in ai.META_SYSTEM
    ep.show.ai.style = "Recorded on a mountain bike. Descriptions end with a Discussing: list."
    assert ai.with_style(ai.META_SYSTEM, ep).endswith("About this show:\n" + ep.show.ai.style)


def test_metadata_chapters_are_youtube_valid(tmp_path, monkeypatch):
    from videofabriik.episode import ai
    from videofabriik.episode.plan import EditPlan, Piece

    ep = _ep_with(tmp_path, monkeypatch, {"title": "t", "links": ["https://example.org"]}, [])
    plan = EditPlan(width=640, height=360, fps=30, pieces=[Piece(m0=0, m1=120, out0=0)], duration=120)
    tr = Transcript(source="x", model="m", language="en", duration=120, segments=[
        Segment(start=1, end=3, text="hello", words=_words("hello", 1.0))])
    plan.overlays = [plan_mod.Overlay(id="card2", kind="title", src="x.png", out0=61, out1=66, x=0, y=0, w=640,
                                      h=360, lines=["LET'S TALK", "ADAPTTO()"], label="Let's talk / adaptTo()")]
    llm = FakeGrok()
    meta = ai.metadata(ep, tr, plan, llm)
    assert "01:01 section card: LET'S TALK / ADAPTTO()" in llm.calls[0]["text"]
    assert [c.at for c in meta.chapters] == [0.0, 60]        # snapped to 0, too-close and past-end dropped
    md = ai.youtube_md(ep, meta, "grok (grok-4.7)")
    assert "In this video:\n00:00 Hello\n01:00 Workspace" in md


def test_untitled_episode_without_ai_keeps_a_clean_title_card(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    ep = _ep_with(tmp_path, monkeypatch, {"title": "", "episode": 21})
    ep.show.ai.provider = None
    llm, why = ai.provider_for(ep)
    assert llm is None and "provider" in why


def test_sentences_split_on_punctuation_gaps_and_length(tmp_path):
    from videofabriik.episode.transcribe import sentences, write_markdown

    w = _words("one two three. four five six seven", gaps={5: 2.0})
    got = sentences(w, max_words=28, gap=1.2)
    assert [s.text for s in got] == ["one two three.", "four five", "six seven"]
    assert [s.id for s in got] == [0, 1, 2] and (got[1].w0, got[1].w1) == (3, 4)
    assert got[1].start == pytest.approx(w[3].start) and got[1].end == pytest.approx(w[4].end)
    assert len(sentences(_words(" ".join(["x"] * 60)), max_words=28)) == 3
    tr = Transcript(source="x", model="m", language="en", duration=10, segments=[Segment(start=0, end=5, text="", words=w)])
    write_markdown(tr, tmp_path / "t.md")
    assert "[00:00] one two three.\n[00:01] four five\n[00:04] six seven" in (tmp_path / "t.md").read_text()


def test_schedule_moments_go_to_the_nearest_clear_spot():
    from videofabriik.episode.plan import Want, schedule

    warn: list[str] = []
    title = [(10.0, 17.0, "title card")]
    got = schedule([Want(0, "a", t=15.0, dur=5.0)], title, 0, 600, warn)
    assert got[0] == pytest.approx((17.4, 22.4))            # 4 s back is not enough room: just after
    got = schedule([Want(0, "b", t=16.0, dur=5.0)], [(20.0, 30.0, "card")], 0, 600, warn)
    assert got[0] == pytest.approx((14.6, 19.6))            # 1.4 s earlier beats 14.4 s later
    got = schedule([Want(0, "b2", t=28.1, dur=6.0)], [(31.6, 38.6, "section card")], 0, 600, warn)
    assert got[0] == pytest.approx((39.0, 45.0))            # never 3 s ahead of its cue: after the card
    got = schedule([Want(0, "c", t=40.0, dur=5.0), Want(1, "d", t=41.0, dur=5.0)], title, 0, 600, warn)
    assert got[0] == (40.0, 45.0) and got[1] == pytest.approx((45.4, 50.4))   # cut-ins clear each other too
    assert warn[-1] == "d: moved +4.4s to clear the overlays around it"     # only moves past 3 s are reported
    far = [(10.0, 80.0, "long recording")]
    assert schedule([Want(0, "e", t=30.0, dur=5.0)], far, 0, 600, warn)[0] == (30.0, 35.0)
    assert "no clear spot" in warn[-1]


def test_schedule_sticky_keeps_its_end():
    from videofabriik.episode.plan import Want, schedule

    warn: list[str] = []
    got = schedule([Want(0, "rec", t=12.0, dur=28.0, until=40.0)], [(10.0, 17.0, "title card")], 0, 600, warn)
    assert got[0] == pytest.approx((17.4, 40.0)) and "still ends" in warn[-1]
    got = schedule([Want(0, "rec", t=12.0, dur=28.0, until=40.0)], [(35.0, 39.5, "card")], 0, 600, warn)
    assert got[0] == (12.0, 40.0) and "left as placed" in warn[-1]     # never pushed past its `until:`


def test_schedule_topic_span_lands_between_its_neighbours_with_air():
    from videofabriik.episode.plan import Want, schedule

    # Ep20: DA editor (listed before) 4:34-4:44, chat harness (listed after) 6:08; the checks panel
    # illustrates the Experience Workspace talk from 4:10 to 6:00
    warn: list[str] = []
    fixed = {0: (274.0, 284.0), 2: (368.0, 378.0)}
    busy = [(a, b, "x") for a, b in fixed.values()]
    got = schedule([Want(1, "checks", t=250.0, dur=7.0, mode="topic_span", span_end=360.0)], busy, 0, 700, warn,
                   fixed)
    assert got[1] == pytest.approx((292.0, 299.0)) and not warn       # 4:52: 8 s after the DA editor
    crowded = busy + [(300.0, 355.0, "recording")]
    got = schedule([Want(1, "checks", t=250.0, dur=7.0, mode="topic_span", span_end=360.0)], crowded, 0, 700,
                   warn, fixed)
    assert got[1] == pytest.approx((284.4, 291.4))                    # no room for air: just clear of it


def test_fixed_anchors_ignore_auto_placed_cut_ins(tmp_path, monkeypatch):
    ep = _ep_with(tmp_path, monkeypatch, {"title": "t", "inserts": [
        {"file": "grabs/bridge.jpg", "about": "the bridge"},
        {"card": {"lines": ["Munich"]}, "at": "Munich meetup"}]})
    words = _words("the Munich meetup is soon and the bridge was great and the Munich meetup again", 0.0)
    fixed, bad = plan_mod.fixed_times(ep, words, 0.0)
    assert fixed == {1: pytest.approx(words[1].start)} and not bad    # first mention, whatever the AI does


def test_prep_prompt_shows_the_kept_talk_and_what_is_on_screen(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    ep = _ep_with(tmp_path, monkeypatch, {"title": "", "inserts": [
        {"card": {"lines": ["Let's talk"]}, "at": "00:20", "duration": 5},
        {"file": "grabs/bridge.jpg", "about": "the bridge"}]})
    words = _words("GoPro, start recording. Hi there and welcome. We crossed the bridge today.", start=1.0)
    tr = Transcript(source="x", model="m", language="en", duration=60,
                    segments=[Segment(start=1, end=10, text="", words=words)])
    base = plan_mod.EditPlan(width=640, height=360, fps=30, duration=60,
                             pieces=[plan_mod.Piece(m0=words[3].start - 0.2, m1=60, out0=0)])
    base.overlays = [plan_mod.Overlay(id="title", kind="title", src="t.png", out0=0.5, out1=2.0, x=0, y=0, w=640,
                                      h=360, label="title card"),
                     plan_mod.Overlay(id="card0", kind="card", src="c.png", out0=20, out1=25, x=0, y=0, w=10, h=10,
                                      label="Let's talk")]
    llm = FakeGrok()
    ai.prep(ep, tr, llm, base)
    text = llm.calls[0]["text"]
    assert "GoPro" not in text and "Hi there and welcome." in text     # only what the edit keeps
    assert "00:00-00:02 title card" in text and "00:20-00:25 Let's talk" in text
    assert "[S0 00:00-00:01 BUSY: title card] Hi there and welcome." in text
    assert "1: grabs/bridge.jpg — the bridge" in text and "0: " not in text.split("Already")[0]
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
    tr = Transcript.load(work / "transcript.json")       # a same-length edit (h -> j) still busts the cache
    tr.segments[0].words[0].text = "jello"
    tr.save(work / "transcript.json")
    r.package()
    assert sum(c["schema"] == "Metadata" for c in llm.calls) == 3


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


def test_word_patches_keep_timing_and_check_the_old_words():
    from videofabriik.episode.transcribe import WordPatch, apply_patches

    w = _words("this is a gentic work on an experienced workspace page", 0.0, step=0.5)
    tr = Transcript(source="x", model="m", language="en", duration=10, segments=[Segment(start=0, end=6, text="", words=w)])
    tr, done = apply_patches(tr, [
        WordPatch(w0=2, w1=3, old="a gentic", new="agentic"),                  # two words -> one
        WordPatch(w0=6, w1=8, old="an experienced workspace", new="an Experience Workspace"),
        WordPatch(w0=0, w1=0, old="that", new="THIS"),                         # does not match: ignored
        WordPatch(w0=40, w1=41, old="x", new="y")])                            # out of range: ignored
    assert len(done) == 2
    ws = tr.words
    assert [x.text for x in ws] == ["this", "is", "agentic", "work", "on", "an", "Experience", "Workspace", "page"]
    assert (ws[2].start, ws[2].end) == (w[2].start, w[3].end)                  # the span's timing, shared out
    assert (ws[6].start, ws[6].end) == (w[7].start, w[7].end)                  # one-for-one keeps each word's


def test_proofread_maps_fixes_to_word_indices(tmp_path, monkeypatch):
    from videofabriik.episode import ai

    ep = _ep_with(tmp_path, monkeypatch, {"title": "t"})
    w = _words("Hello there. We use a gentic tools daily. Bye.", 0.0)
    tr = Transcript(source="x", model="m", language="en", duration=10, segments=[Segment(start=0, end=6, text="", words=w)])
    llm = FakeGrok(fixes=[ai.Fix(sentence_id=1, old="a gentic", new="agentic"),
                          ai.Fix(sentence_id=0, old="a gentic", new="agentic"),     # wrong sentence
                          ai.Fix(sentence_id=2, old="Bye.", new="Bye.")])          # no change
    patches, missed = ai.proofread(ep, tr, llm)
    assert [(p.w0, p.w1, p.new) for p in patches] == [(4, 5, "agentic")]
    assert len(missed) == 2 and "[S1] We use a gentic tools daily." in llm.calls[0]["text"]
