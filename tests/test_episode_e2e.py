"""Whole episode pipeline on tiny synthetic footage: discover (explicit roles), sync, a stub transcript,
plan, graphics, audio, chunked render and deliver. Catches broken ffmpeg graphs early."""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf
import yaml
from PIL import Image

from videofabriik import ffmpeg
from videofabriik.episode import job as job_mod
from videofabriik.episode.transcribe import Segment, Transcript, Word

SR = 48000


def _bursts(seconds: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gate = np.repeat(rng.random(int(seconds * 10)) > 0.45, SR // 10).astype(np.float32)
    return (rng.standard_normal(len(gate)).astype(np.float32) * gate * 0.2)


def _video(path, size, seconds, audio: np.ndarray | None, delay: float, color: str):
    args = ["-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30:duration={seconds}"]
    if audio is not None:
        wav = path.parent.parent / f"{path.stem}.src.wav"   # outside sources/, so discovery ignores it
        sf.write(wav, audio[int(delay * SR):], SR)
        args += ["-i", str(wav), "-c:a", "aac", "-shortest"]
    ffmpeg.run([*args, "-vf", f"drawbox=c={color}@0.3:t=fill", "-c:v", "libx264", "-preset", "ultrafast",
                "-pix_fmt", "yuv420p", str(path)])


@pytest.fixture()
def episode(tmp_path, monkeypatch):
    monkeypatch.setenv("VF_HOME", str(tmp_path))
    show = tmp_path / "shows" / "tiny"
    (show / "kit" / "sfx").mkdir(parents=True)
    ffmpeg.run(["-y", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=1.5", "-c:v", "libx264",
                "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(show / "kit" / "intro.mp4")])
    sf.write(show / "kit" / "sfx" / "hit.wav", _bursts(0.5, 9), SR)
    sf.write(show / "kit" / "bed.wav", np.tile(np.sin(np.linspace(0, 2 * np.pi * 220, SR)) * 0.3, 20)
             .astype(np.float32), SR)
    Image.new("RGBA", (200, 160), (255, 255, 255, 200)).save(show / "kit" / "logo.png")
    (show / "show.yaml").write_text(yaml.safe_dump({
        "name": "Tiny Show", "people": {"tad": {"name": "Tad Reeves", "title": "Principal Architect"}},
        "canvas": {"width": 640, "height": 360, "fps": 30},
        "background": {"zoom": 1.2, "cx": 0.56},
        "intro": {"file": "kit/intro.mp4", "src_out": 1.0, "sfx": [{"file": "kit/sfx/hit.wav", "at": 0.1}]},
        "logo_bug": {"file": "kit/logo.png"},
        "title_card": {"duration": 2.0, "sfx": "kit/sfx/hit.wav"},
        "lower_third_seconds": 1.5,
        "music": {"file": "kit/bed.wav", "intro_seconds": 3, "outro_seconds": 2},
        "captions": {"burn_in": True},
        "output": {"preset": "ultrafast"},
    }))
    jd = tmp_path / "jobs" / "e1"
    (jd / "sources").mkdir(parents=True)
    (jd / "grabs").mkdir()
    lav = _bursts(14.0)
    sf.write(jd / "sources" / "lav.wav", lav, SR)
    _video(jd / "sources" / "pov.mp4", "640x360", 13, lav, 0.7, "green")
    _video(jd / "sources" / "face.mp4", "320x180", 12, lav, 1.3, "red")
    _video(jd / "grabs" / "screen.mp4", "320x240", 4, None, 0, "blue")
    Image.new("RGB", (400, 300), (200, 120, 40)).save(jd / "grabs" / "photo.jpg")
    (jd / "job.yaml").write_text(yaml.safe_dump({
        "show": "tiny", "episode": 1, "title": "Synthetic / Test", "pace": "natural",
        "sources": {"pov": "pov.mp4", "faces": ["face.mp4"], "audio": "lav.wav"},
        "inserts": [
            {"file": "grabs/photo.jpg", "at": "the photo", "duration": 2, "size": "medium"},
            {"file": "grabs/screen.mp4", "at": "00:08", "until": "the end", "size": "large"},
            {"card": {"lines": ["A Card", "with two lines"]}, "at": "a card", "duration": 1.5},
            {"card": {"style": "title", "lines": ["Section", "subtitle"]}, "at": "00:09.5", "duration": 1.0},
        ],
    }))

    words = []
    script = ["hello", "and", "welcome", "to", "the", "show", "here", "is", "the", "photo", "we", "took", "and", "now", "a", "card", "with", "details", "then", "a", "long", "pause", "follows", "and", "we", "keep", "talking", "until", "the", "end", "of", "it", "all"]
    t = 2.2
    for i, w in enumerate(script):
        if i == 17:
            t += 3.0                       # a pause the natural pace removes
        words.append(Word(start=t, end=t + 0.25, text=w))
        t += 0.3
    fake = Transcript(source="lav.wav", model="stub", language="en", duration=14.0,
                      segments=[Segment(start=words[0].start, end=words[-1].end, text=" ".join(script), words=words)])
    monkeypatch.setattr(job_mod, "transcribe", lambda *a, **k: fake)
    return jd


def test_episode_end_to_end(episode):
    r = job_mod.Runner(episode, jobs=2, threads=2, echo=lambda m: None)
    r.run()
    out = episode / "out"
    video = out / "e1.mp4"
    info = ffmpeg.probe(video)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (int(v["width"]), int(v["height"])) == (640, 360)
    assert any(s["codec_type"] == "audio" for s in info["streams"])
    plan = json.loads((episode / "work" / "plan.json").read_text())
    assert len(plan["pieces"]) == 2                    # the 3 s pause was cut
    assert abs(float(info["format"]["duration"]) - plan["duration"]) < 0.25
    sy = json.loads((episode / "work" / "sync.json").read_text())["results"]
    assert sy["pov"]["offset"] == pytest.approx(0.7, abs=0.01)
    assert sy["face"]["offset"] == pytest.approx(1.3, abs=0.01)
    kinds = {o["kind"] for o in plan["overlays"]}
    assert {"title", "lower_third", "image", "video", "card", "logo"} <= kinds
    for f in ("e1.en.srt", "e1.en.vtt", "youtube.md", "report.md", "e1.otio", "contact-sheet.jpg"):
        assert (out / f).is_file(), f

    # a rerun with nothing changed does no work
    r2 = job_mod.Runner(episode, jobs=2, threads=2, echo=lambda m: None)
    before = {k: v["done"] for k, v in r2.state.items()}
    r2.run()
    assert {k: v["done"] for k, v in r2.state.items()} == before


def test_episode_end_to_end_with_ai(episode, monkeypatch):
    """No title and a cut-in with only `about:`: the (fake) model titles the episode and names the sentence
    the grab belongs to; the plan puts it there (clear of the title card)."""
    from test_episode import FakeGrok

    from videofabriik.episode import ai as ai_mod

    data = yaml.safe_load((episode / "job.yaml").read_text())
    data["title"] = ""
    data["inserts"] = [{"file": "grabs/photo.jpg", "about": "the photo we took", "duration": 2}]
    (episode / "job.yaml").write_text(yaml.safe_dump(data))
    llm = FakeGrok()
    monkeypatch.setattr(ai_mod, "provider_for", lambda ep: (llm, ""))
    r = job_mod.Runner(episode, jobs=1, threads=2, echo=lambda m: None)
    r.run(until="plan")
    plan = json.loads((episode / "work" / "plan.json").read_text())
    title = next(o for o in plan["overlays"] if o["id"] == "title")
    assert title["lines"][-1] == "EP 1: EXPERIENCE WORKSPACE / ADAPTTO()"
    placed = json.loads((episode / "work" / "placed.json").read_text())
    assert placed["by"] == "grok (grok-4.7)" and placed["screen_title"] == "Experience Workspace / adaptTo()"
    pick = placed["placements"]["0"]
    assert pick["mode"] == "moment" and pick["sentence"] == 1        # the last sentence: after the long pause
    ins = next(o for o in plan["overlays"] if o["id"] == "ins0")
    p = next(p for p in plan["pieces"] if p["m0"] <= pick["m0"] <= p["m1"] + 1e-6)
    assert abs(ins["out0"] - (p["out0"] + pick["m0"] - p["m0"])) < 0.05   # at that sentence's first word
    assert "[S1 " in llm.calls[0]["text"] and "BUSY: title card" in llm.calls[0]["text"]


def test_place_asks_only_about_new_cut_ins_and_pins(episode, monkeypatch):
    """Pinning one grab, or adding one, must not re-roll the others; --pin writes the picks into job.yaml."""
    from test_episode import FakeGrok

    from videofabriik.episode import ai as ai_mod

    data = yaml.safe_load((episode / "job.yaml").read_text())
    data["inserts"] = [{"file": "grabs/photo.jpg", "about": "the photo", "duration": 1},
                       {"card": {"lines": ["A Card"]}, "about": "a card", "duration": 1},
                       {"file": "grabs/screen.mp4", "about": "the screen", "duration": 1}]
    job_yaml = episode / "job.yaml"
    job_yaml.write_text("# my notes stay\n" + yaml.safe_dump(data, sort_keys=False))
    llm = FakeGrok(sentence=0)
    monkeypatch.setattr(ai_mod, "provider_for", lambda ep: (llm, ""))
    quiet = {"jobs": 1, "threads": 2, "echo": lambda m: None}
    job_mod.Runner(episode, **quiet).run(until="plan")
    assert llm.prep_calls() == 1
    first = json.loads((episode / "work" / "placed.json").read_text())["placements"]

    data["inserts"][0]["at"] = "00:03"                    # pin one by hand: the other two keep their picks
    job_yaml.write_text(yaml.safe_dump(data, sort_keys=False))
    job_mod.Runner(episode, **quiet).run(until="plan")
    assert llm.prep_calls() == 1
    again = json.loads((episode / "work" / "placed.json").read_text())["placements"]
    assert again == {k: v for k, v in first.items() if k != "0"}

    data["inserts"].insert(0, {"file": "grabs/screen.mp4", "about": "the screen, again", "duration": 1})
    job_yaml.write_text(yaml.safe_dump(data, sort_keys=False))   # a new grab at the top: only it is asked about
    job_mod.Runner(episode, **quiet).run(until="plan")
    assert llm.prep_calls() == 2
    assert "0: grabs/screen.mp4 — the screen, again" in llm.calls[-1]["text"]
    assert "2: " not in llm.calls[-1]["text"].split("Already")[0]

    job_yaml.write_text("# my notes stay\n" + job_yaml.read_text())
    r = job_mod.Runner(episode, **quiet)
    before = {row["index"]: row["out0"] for row in r.placements()}
    text = job_yaml.read_text()
    assert len(r.pin(dry_run=True)) == 3 and job_yaml.read_text() == text      # dry run writes nothing
    changes = r.pin()
    assert len(changes) == 3 and (episode / "job.yaml.bak").is_file()
    text = job_yaml.read_text()
    assert text.startswith("# my notes stay") and text.count("at: ") == 4
    r2 = job_mod.Runner(episode, **quiet)
    r2.run(until="plan")
    assert llm.prep_calls() == 2                          # everything pinned: nothing to ask
    after = {row["index"]: row["out0"] for row in r2.placements()}
    assert all(abs(after[i] - before[i]) < 0.02 for i in before)
    assert all(row["source"] == "job.yaml" for row in r2.placements())
