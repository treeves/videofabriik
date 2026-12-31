import json
import subprocess

import pytest
from test_planner import _clip, _music

from videofabriik.analysis import storyboard
from videofabriik.config import ffmpeg_bin
from videofabriik.llm import LLMError, get_provider
from videofabriik.llm.base import Highlight, ShotDescription, ShotList, ShotPick
from videofabriik.project import Project
from videofabriik.timeline import shotlist
from videofabriik.timeline.brief import Brief
from videofabriik.timeline.model import MediaRef
from videofabriik.timeline.planner import FORMATS, Follow, plan, plan_grid


class FakeLLM:
    """Stands in for Claude/Grok: deterministic answers, counts calls."""

    name, model = "fake", "fake-1"

    def __init__(self, picks: list[ShotPick] | None = None):
        self.calls = 0
        self.picks = picks or []
        self.last_request = ""

    def describe_shot(self, frames, context):
        self.calls += 1
        assert frames and all(jpeg[:2] == b"\xff\xd8" for _, jpeg in frames)  # real JPEGs
        return ShotDescription(
            caption=f"clip with {len(frames)} frames", activity="testing", place="lab", subjects="no people",
            action_level=2, visual_appeal=3, hook_potential=1, mood="calm",
            highlights=[Highlight(start=0.2, end=0.8, what="pattern")], issues=[],
        )

    def pick_shots(self, request):
        self.last_request = request
        return ShotList(title="Test", picks=self.picks, notes="fake")


def _tiny_project(tmp_path, n=2):
    root = tmp_path / "proj"
    (root / "proxies").mkdir(parents=True)
    media = []
    for i in range(n):
        out = root / "proxies" / f"p{i}.mp4"
        subprocess.run([ffmpeg_bin(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=1.2",
                        "-pix_fmt", "yuv420p", str(out)], check=True)
        media.append(MediaRef(id=f"m{i}", path=str(out), proxy=str(out), duration=1.2, fps=30, width=320, height=180))
    proj = Project(root)
    proj.save_media(media)
    return proj


def test_storyboard_describes_each_clip_once_and_caches(tmp_path):
    proj = _tiny_project(tmp_path)
    llm = FakeLLM()
    cards = storyboard.build(proj, llm)
    assert [c.id for c in cards] == ["c01", "c02"] and llm.calls == 2
    again = storyboard.build(proj, llm)
    assert llm.calls == 2 and again[1].description.activity == "testing"
    assert (storyboard.cache_dir(proj, "fake", "fake-1") / "m0.json").exists()


def _cards(n):
    desc = FakeLLM().describe_shot([(0.0, b"\xff\xd8")], "")
    return [storyboard.StoryboardCard(id=f"c{i + 1:02d}", media_id=f"m{i}", file=f"clip{i}.mp4", duration=12.0,
                                      captured=None, gps=None, slowmo=1.0, description=desc) for i in range(n)]


def test_shotlist_validation_keeps_good_picks_and_reports_the_rest():
    grid = [shotlist.GridSlot(index=i, start_beat=4 * i, beats=4, seconds=1.9, energy=0.5, role_hint="")
            for i in range(3)]
    raw = ShotList(title=None, notes="", picks=[
        ShotPick(slot=0, clip="c01", role="hook", start_hint=None, on_screen_text=None, reason="a"),
        ShotPick(slot=0, clip="c02", role="highlight", start_hint=None, on_screen_text=None, reason="dup"),
        ShotPick(slot=1, clip="c99", role="highlight", start_hint=None, on_screen_text=None, reason="bad id"),
        ShotPick(slot=7, clip="c02", role="highlight", start_hint=None, on_screen_text=None, reason="no slot"),
    ])
    cleaned, warnings = shotlist.validate(raw, grid, _cards(2))
    assert [p.slot for p in cleaned.picks] == [0]
    assert len(warnings) == 5  # duplicate, unknown clip, out of range, and slots 1-2 missing


def test_shotlist_request_carries_brief_grid_and_storyboard():
    music = _music()
    _b0, slots = plan_grid(music, 4, "short-highlights")
    picks = [ShotPick(slot=i, clip=f"c{i + 1:02d}", role="highlight", start_hint=None, on_screen_text=None,
                      reason="r") for i in range(len(slots))]
    llm = FakeLLM(picks)
    result = shotlist.make(Brief(intent="things we did"), "/x/song.wav", slots, _cards(len(slots)), llm)
    req = json.loads(llm.last_request)
    assert req["brief"]["intent"] == "things we did" and len(req["slots"]) == len(slots)
    assert req["slots"][0]["role_hint"] == "hook" and req["slots"][-1]["role_hint"] == "closer"
    assert result.fingerprint() == [(s.start_beat, s.beats) for s in slots] and not result.warnings


def test_planner_follows_shot_list_picks_and_falls_back_when_a_clip_cannot_fit():
    music = _music()
    pairs = [_clip(i) for i in range(8)]
    pairs.append(_clip(8, seconds=1.0))  # too short for any slot
    media = [m for m, _ in pairs]
    analyses = {m.id: a for m, a in pairs}
    follow = {0: Follow("m5", start_hint=6.0, role="hook", reason="best moment", text="Germany!"),
              1: Follow("m8", role="highlight", reason="won't fit")}
    tl = plan(music, "song.wav", media, analyses, FORMATS["short"], bars=4, preset="short-highlights",
              hook="best", follow=follow)
    s0, s1 = tl.segments[0], tl.segments[1]
    assert s0.media_id == "m5" and abs(s0.src_in - 6.0) <= 1.0 + 1e-6
    assert (s0.role, s0.note, s0.text) == ("hook", "best moment", "Germany!")
    assert s1.media_id != "m8" and "planner's choice" in s1.note


def test_providers_explain_missing_credentials(monkeypatch, tmp_path):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "XAI_API_KEY", "CURSOR_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no ant profile either
    with pytest.raises(LLMError, match="ant auth login"):
        get_provider("claude")
    with pytest.raises(LLMError, match="XAI_API_KEY"):
        get_provider("grok")
    with pytest.raises(LLMError, match="CURSOR_API_KEY"):
        get_provider("cursor")


def test_cursor_provider_parses_structured_output(monkeypatch):
    from videofabriik.llm.cursor import CursorProvider

    monkeypatch.setenv("CURSOR_API_KEY", "cursor_test")
    import cursor_sdk  # noqa: F401  (the adapter imports Agent from here at call time)

    class _Result:
        status = "finished"
        result = ""
        error_code = None
        error_message = None

        def __init__(self):
            self.structured_output = {"reply": "Ride on", "words": 2}

    class _Run:
        def wait(self):
            return _Result()

    class _Agent:
        def send(self, message, options=None):
            assert options is not None and options.output_schema["type"] == "object"
            assert "Answer briefly." in message and "Say hello." in message
            return _Run()

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _Ping(__import__("pydantic").BaseModel):
        reply: str
        words: int

    monkeypatch.setattr("cursor_sdk.Agent.create", lambda options: _Agent())
    llm = CursorProvider()
    got = llm.structured("Answer briefly.", "Say hello.", _Ping)
    assert got.reply == "Ride on" and got.words == 2
