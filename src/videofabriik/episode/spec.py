"""The two files a person writes: show.yaml (once per show) and job.yaml (once per episode).

    $VF_HOME/                       default ~/videofabriik-jobs
      shows/<show>/show.yaml        brand, layout, people, defaults
      shows/<show>/kit/             intro, logo, music, sfx, fonts (your files; never in git)
      shows/<show>/rendered/        `vf show render-kit` output: intro with sound, PiP mask, shadows
      jobs/<job>/job.yaml           this episode: title, grabs, captions, overrides
      jobs/<job>/sources/           camera files and the lav recording, as copied off the cards
      jobs/<job>/grabs/             screenshots, photos, screen recordings to cut in
      jobs/<job>/work/              caches (safe to delete)
      jobs/<job>/out/               the deliverables

A job value overrides the show's value for the same key; anything left out falls back to the show,
then to the defaults below. Times anywhere in job.yaml are on the master-audio clock (the lav
recording), as printed in out/transcript.md; quoted phrases work too and survive re-timing.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

# ------------------------------------------------------------------ show


class Person(BaseModel):
    name: str
    title: str = ""


class Canvas(BaseModel):
    width: int = 2560
    height: int = 1440
    fps: int = 30


class PipSlot(BaseModel):
    """One face window, in fractions of the canvas. y is the top edge; height follows the source aspect."""

    x: float
    y: float
    w: float


class Pip(BaseModel):
    slots: list[PipSlot] = Field(default_factory=lambda: [PipSlot(x=0.585, y=0.03, w=0.40),
                                                         PipSlot(x=0.015, y=0.40, w=0.34)])
    edge: Literal["rough", "clean"] = "rough"
    shadow: bool = True
    # lift a backlit face (forest canopy behind the rider): 0 = off, 1 = strong
    face_lift: float = 0.35


class Background(BaseModel):
    """How the background camera fills the frame: zoom > 1 crops in (hide a handlebar, a mount),
    cx/cy pick which part stays (0.5 = centre; cx 0.6 keeps more of the right side)."""

    zoom: float = 1.0
    cx: float = 0.5
    cy: float = 0.5


class IntroSfx(BaseModel):
    file: str
    at: float = 0.0
    src_in: float = 0.0
    gain_db: float = -4.0


class Intro(BaseModel):
    file: str
    src_in: float = 0.0
    src_out: float | None = None
    sfx: list[IntroSfx] = Field(default_factory=list)
    # how far the episode starts under the intro's tail (a glitch hand-off rather than a hard cut)
    overlap: float = 0.0


class LogoBug(BaseModel):
    file: str
    corner: Literal["top-left", "top-right", "bottom-left", "bottom-right"] = "top-left"
    width: float = 0.045      # fraction of canvas width
    margin: float = 0.012
    opacity: float = 0.85
    start: float = 3.0        # seconds into the episode (after the intro)


class TitleCard(BaseModel):
    lines: list[str] = Field(default_factory=lambda: ["UPDATE FROM THE FOREST", "EP {episode}: {title}"])
    start: float = 0.5
    duration: float = 14.0
    uppercase: bool = True
    sfx: str | None = None     # a hit when the card glitches in


class Transitions(BaseModel):
    style: Literal["glitch", "fade", "cut"] = "glitch"
    duration: float = 0.4
    sfx: list[str] = Field(default_factory=list)   # cycled through at each insert in/out
    sfx_gain_db: float = -10.0


class MusicBed(BaseModel):
    file: str | None = None
    intro_seconds: float = 90.0   # bed under the opening, then out
    outro_seconds: float = 12.0   # and back in for the close
    level_db: float = -24.0       # under speech
    open_db: float = -12.0        # where nobody talks (before first word, after last)
    fade: float = 3.0


class AudioCfg(BaseModel):
    # light: lav mics are clean already (high-pass, gentle denoise, compressor, loudness)
    # none: loudness only (use when an Adobe Podcast / other enhanced file is the source)
    chain: Literal["light", "none"] = "light"
    target_lufs: float = -14.0


class Captions(BaseModel):
    burn_in: bool = False
    style: Literal["clean", "bold"] = "clean"
    sidecar: list[Literal["srt", "vtt"]] = Field(default_factory=lambda: ["srt", "vtt"])
    max_chars: int = 42


class TranscribeCfg(BaseModel):
    model: str = "large-v3-turbo"   # faster-whisper model name; distil-large-v3 / medium.en are faster
    device: str = "auto"            # auto | cpu | cuda
    compute_type: str = "int8"
    batch_size: int = 8             # batched inference: much faster on many cores; 0 = sequential


class AICfg(BaseModel):
    provider: str | None = None    # cursor | claude | grok; None = skip the AI steps
    model: str | None = None
    effort: str | None = None
    # what the show is and how its packaging reads (house format, title asides); the prompts themselves
    # stay generic, so a second show needs only its own show.yaml
    style: str = ""
    # proofread the transcript before captions and cut-ins (misheard names and terms); off until you have
    # looked at what it changes on an episode or two
    proofread: bool = False


class Output(BaseModel):
    """x264 on detailed forest footage: veryfast is ~13x quicker than medium at the same size at this
    bitrate (CRF 20 gave 54 Mb/s on Ep20 at 1440p; CRF 22 ~35, still twice YouTube's ask), so it is the default."""

    height: int = 1440
    codec: Literal["h264", "hevc"] = "h264"
    crf: int = 22
    preset: str = "veryfast"


class Show(BaseModel):
    name: str
    channel: str = ""
    people: dict[str, Person] = Field(default_factory=dict)
    canvas: Canvas = Canvas()
    background: Background = Background()
    pip: Pip = Pip()
    intro: Intro | None = None
    outro: Intro | None = None
    logo_bug: LogoBug | None = None
    title_card: TitleCard | None = TitleCard()
    lower_third_seconds: float = 6.0
    fonts: dict[str, str] = Field(default_factory=lambda: {"heading": "Poppins-Bold.ttf", "body": "Poppins-Medium.ttf"})
    colors: dict[str, str] = Field(default_factory=lambda: {"text": "#FFFFFF", "accent": "#8DC63F", "card": "#0B1F14"})
    transitions: Transitions = Transitions()
    music: MusicBed = MusicBed()
    audio: AudioCfg = AudioCfg()
    captions: Captions = Captions()
    transcribe: TranscribeCfg = TranscribeCfg()
    glossary: list[str] = Field(default_factory=list)
    fixes: dict[str, str] = Field(default_factory=dict)
    ai: AICfg = AICfg()
    output: Output = Output()
    description_footer: str = ""

    root: Path = Path(".")   # set on load; kit paths resolve against it

    def path(self, rel: str) -> Path:
        p = Path(os.path.expanduser(rel))
        return p if p.is_absolute() else self.root / p

    def font(self, role: str) -> Path:
        """Fonts: show kit first (kit/fonts/), then the repo's tools/fonts (Poppins, OFL)."""
        from ..config import REPO_ROOT

        name = self.fonts.get(role, self.fonts.get("body", "Poppins-Medium.ttf"))
        for cand in (self.path(name), self.root / "kit" / "fonts" / name, REPO_ROOT / "tools" / "fonts" / name):
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"font {name!r} not found in the show kit or tools/fonts (run scripts/bootstrap.sh)")


# ------------------------------------------------------------------ job

Anchor = str | float | int | None
_TIME = re.compile(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)\s*$")


def parse_time(v: Anchor) -> float | None:
    """'13:05', '1:02:03', '75.5', 75 -> seconds; anything else (a phrase, 'auto', None) -> None."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = _TIME.match(v)
    if m:
        h, mm, ss = m.groups()
        return int(h or 0) * 3600 + int(mm) * 60 + float(ss)
    try:
        return float(v)
    except ValueError:
        return None


class Card(BaseModel):
    lines: list[str]
    style: Literal["panel", "title"] = "panel"   # panel: boxed text; title: bottom-left like the title card


class Insert(BaseModel):
    """A screen grab, photo, screen recording or text card cut in over the ride."""

    file: str | None = None
    card: Card | None = None
    at: Anchor = None          # 'mm:ss' | "a phrase he says" | None = let the AI place it
    until: Anchor = None       # sticky: stays up until this time/phrase (else `duration`)
    duration: float = 7.0
    size: Literal["small", "medium", "large", "full"] = "large"
    position: Literal["left", "center", "right", "bottom-right", "bottom-left"] = "left"
    about: str = ""            # what it shows; helps the AI place it and describes it in the report
    src_in: float = 0.0        # for video grabs: where to start in the clip
    audio: bool = False        # play a video grab's own sound (ducked under the voice)
    over_face: bool = False    # cover the face window too (default: the face stays on top)


class LowerThird(BaseModel):
    who: str                   # key in show.people, or a literal name
    title: str | None = None
    at: Anchor = "auto"        # auto = after the title card, when they are speaking


class Sources(BaseModel):
    """Optional: name the files for each role. Left out, discovery decides (see discover.py)."""

    pov: str | None = None
    faces: list[str] = Field(default_factory=list)
    audio: str | None = None


class Fetch(BaseModel):
    """Pull the footage from cloud storage before anything else (rclone remote:path).

    fetch:
      sources: "onedrive:_video/2026-09-06 Update from the Forest/sources"
      grabs: "onedrive:_video/2026-09-06 Update from the Forest/grabs"
    """

    sources: str | None = None
    grabs: str | None = None
    include: list[str] = Field(default_factory=list)   # rclone --include patterns, e.g. ["*.MP4", "*.m4a"]


class Trim(BaseModel):
    start: Anchor = "auto"     # auto = just before the first word
    end: Anchor = "auto"       # auto = just after the last word
    head: float = 0.4          # air kept before the first word / after the last
    tail: float = 3.0


class Job(BaseModel):
    show: str
    title: str = ""
    episode: int | str | None = None
    date: str | None = None
    status: Literal["draft", "ready"] = "draft"
    hosts: list[str] = Field(default_factory=lambda: ["tad"])
    sources: Sources = Sources()
    fetch: Fetch = Fetch()
    trim: Trim = Trim()
    pace: Literal["raw", "natural", "tight"] = "natural"
    lower_thirds: list[LowerThird] | None = None
    inserts: list[Insert] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)
    notes: str = ""
    # per-episode overrides of show settings (same shape as in show.yaml)
    captions: dict | None = None
    music: dict | None = None
    audio: dict | None = None
    ai: dict | None = None
    output: dict | None = None
    pip: dict | None = None
    background: dict | None = None
    transcribe: dict | None = None
    title_card: dict | bool | None = None
    glossary: list[str] = Field(default_factory=list)
    fixes: dict[str, str] = Field(default_factory=dict)

    @field_validator("date", mode="before")
    @classmethod
    def _date(cls, v):
        return None if v is None else str(v)   # YAML reads 2026-09-06 as a date


def vf_home() -> Path:
    return Path(os.path.expanduser(os.environ.get("VF_HOME", "~/videofabriik-jobs")))


def load_show(name_or_path: str | Path) -> Show:
    p = Path(name_or_path)
    if not p.exists():
        p = vf_home() / "shows" / str(name_or_path)
    if p.is_dir():
        p = p / "show.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"show not found: {name_or_path} (looked for {p})")
    data = yaml.safe_load(p.read_text()) or {}
    show = Show.model_validate(data)
    show.root = p.parent
    return show


class Episode(BaseModel):
    """A job with its show settings merged in: what every stage reads."""

    dir: Path
    job: Job
    show: Show

    @property
    def sources_dir(self) -> Path:
        return self.dir / "sources"

    @property
    def grabs_dir(self) -> Path:
        return self.dir / "grabs"

    @property
    def work(self) -> Path:
        d = self.dir / "work"
        d.mkdir(exist_ok=True)
        return d

    @property
    def out(self) -> Path:
        d = self.dir / "out"
        d.mkdir(exist_ok=True)
        return d

    @property
    def slug(self) -> str:
        return self.dir.name

    def resolve(self, rel: str) -> Path:
        """A job-relative path (grabs/x.png), falling back to grabs/ and sources/ for bare names."""
        p = Path(os.path.expanduser(rel))
        if p.is_absolute():
            return p
        for cand in (self.dir / p, self.grabs_dir / p, self.sources_dir / p):
            if cand.exists():
                return cand
        return self.dir / p


def _merge(base: BaseModel, override: dict | None) -> BaseModel:
    if not override:
        return base
    data = base.model_dump()
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(data.get(k), dict):
            data[k] = {**data[k], **v}
        else:
            data[k] = v
    return type(base).model_validate(data)


def load_episode(job_dir: str | Path) -> Episode:
    d = Path(job_dir)
    if not d.exists() and not d.is_absolute():
        d = vf_home() / "jobs" / str(job_dir)
    if d.is_file():
        d = d.parent
    jf = d / "job.yaml"
    if not jf.is_file():
        raise FileNotFoundError(f"no job.yaml in {d}")
    job = Job.model_validate(yaml.safe_load(jf.read_text()) or {})
    show = load_show(job.show)
    root = show.root
    for key in ("captions", "music", "audio", "ai", "output", "pip", "transcribe", "background"):
        setattr(show, key, _merge(getattr(show, key), getattr(job, key)))
    if job.title_card is False:
        show.title_card = None
    elif isinstance(job.title_card, dict) and show.title_card:
        show.title_card = _merge(show.title_card, job.title_card)
    show.glossary = list(dict.fromkeys(show.glossary + job.glossary))
    show.fixes = {**show.fixes, **job.fixes}
    show.root = root
    return Episode(dir=d.resolve(), job=job, show=show)


JOB_TEMPLATE = """\
# videofabriik episode job. Drop camera files + the lav recording in sources/,
# screenshots / photos / screen recordings in grabs/, fill this in, set status: ready.
show: {show}
episode: {episode}
title: "{title}"            # the on-screen episode title ("EP n: <title>")
date: {date}
status: draft               # the overnight queue only runs jobs marked ready
hosts: [tad]                # who is on camera (lower thirds come from show.yaml people)

pace: natural               # raw (keep everything) | natural (trim long dead air) | tight (jump cuts)

captions:
  burn_in: false            # true = subtitles drawn into the video; SRT/VTT are written either way

# Cut-ins. `at` is a time on the master-audio clock ("06:10", see out/transcript.md)
# or a phrase you say ("the Munich meetup"). Leave `at` out and the AI places it from `about`.
inserts: []
#  - file: grabs/ew-demo.mp4
#    at: "06:10"
#    until: "back to the ride"   # sticky: stays up until then (otherwise `duration` seconds)
#    size: large                 # small | medium | large | full
#    position: left              # left | center | right | bottom-right | bottom-left
#  - file: grabs/munich.jpg
#    about: "AEM meetup in Munich, 1 October"
#  - card: {{lines: ["AEM Meetup Munich", "Thu 1 Oct 2026 · 18:00 CEST"]}}
#    at: "Munich"
#    duration: 8

links: []                   # go into the YouTube description
notes: ""                   # anything the AI should know when writing the title, description, chapters

# words the transcriber should spell right, and fixes for what it gets wrong
glossary: []
fixes: {{}}
"""
