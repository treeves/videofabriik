"""Find out what was dropped in sources/: which file is the lav, which camera looks at the rider.

Rules, in order:
  * job.yaml `sources:` names win.
  * Audio-only files are master-audio candidates; the longest wins. A name with esv2/enhanced/
    podcast in it is an already-cleaned file (Adobe Podcast and friends): it becomes the master
    and the audio chain drops to loudness only.
  * GoPro chapters (GH010534.MP4, GH020534.MP4, ...) join into one recording.
  * Each video recording is sampled for people. A camera that sees a large person most of the time
    is a face camera; the rest are POV. The biggest POV recording is the background.
  * No lav at all: the face camera's own audio is the master.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from .. import ffmpeg
from ..media.ingest import VIDEO_EXT, _rate
from .spec import Episode

AUDIO_EXT = {".m4a", ".wav", ".mp3", ".aac", ".flac", ".ogg", ".opus", ".aiff", ".aif"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
ENHANCED = re.compile(r"esv2|enhanced|podcast|cleaned", re.IGNORECASE)
GOPRO = re.compile(r"^G([HXL])(\d{2})(\d{4})", re.IGNORECASE)


class Recording(BaseModel):
    id: str
    files: list[str]                 # chapters in order
    chapters: list[float] = []       # duration of each file
    duration: float
    width: int = 0
    height: int = 0
    fps: float = 0.0
    has_audio: bool = True
    role: str = "unknown"            # pov | face | audio
    person_area: float = 0.0         # median largest-person box area (fraction of frame)
    person_seen: float = 0.0         # fraction of sampled frames with a person
    created: str | None = None

    @property
    def is_video(self) -> bool:
        return self.width > 0


class Media(BaseModel):
    recordings: list[Recording]
    master: str                      # recording id of the master audio
    enhanced: bool = False
    pov: str | None = None
    faces: list[str] = []
    warnings: list[str] = []

    def rec(self, rid: str) -> Recording:
        return next(r for r in self.recordings if r.id == rid)


def _probe(path: Path) -> dict:
    info = ffmpeg.probe(path)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    return {
        "duration": float(info["format"].get("duration", 0)),
        "width": int(v["width"]) if v else 0,
        "height": int(v["height"]) if v else 0,
        "fps": _rate(v.get("avg_frame_rate") or v.get("r_frame_rate")) if v else 0.0,
        "has_audio": a is not None,
        "created": info["format"].get("tags", {}).get("creation_time"),
    }


def _sample_frames(src: str, duration: float, n: int = 10, width: int = 640) -> np.ndarray:
    frames = []
    for i in range(n):
        t = duration * (i + 0.5) / n
        proc = ffmpeg.run(["-ss", f"{t:.2f}", "-i", src, "-frames:v", "1", "-vf", f"scale={width}:-2",
                           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture=True)
        buf = np.frombuffer(proc.stdout, np.uint8)
        if buf.size:
            h = buf.size // (width * 3)
            frames.append(buf[: h * width * 3].reshape(h, width, 3))
    if not frames:
        return np.zeros((0, 1, 1, 3), np.uint8)
    h = min(f.shape[0] for f in frames)
    return np.stack([f[:h] for f in frames])


def concat_list(ep: Episode, rec: Recording) -> str:
    """ffmpeg input for a recording: the file, or a concat list for chaptered GoPro files."""
    if len(rec.files) == 1:
        return rec.files[0]
    lst = ep.work / f"{rec.id}.concat.txt"
    lst.write_text("".join(f"file '{f}'\n" for f in rec.files))
    return str(lst)


def input_args(src: str) -> list[str]:
    return ["-f", "concat", "-safe", "0", "-i", src] if src.endswith(".concat.txt") else ["-i", src]


def discover(ep: Episode, log=print) -> Media:
    files = sorted(p for p in ep.sources_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    groups: dict[str, list[Path]] = {}
    for p in files:
        ext = p.suffix.lower()
        if ext not in VIDEO_EXT | AUDIO_EXT:
            continue
        m = GOPRO.match(p.stem)
        key = f"G{m[1].upper()}{m[3]}" if m and ext in VIDEO_EXT else p.stem
        groups.setdefault(key, []).append(p)

    recs: list[Recording] = []
    for key, paths in groups.items():
        paths.sort(key=lambda p: (GOPRO.match(p.stem)[2] if GOPRO.match(p.stem) else "00", p.name))
        infos = [_probe(p) for p in paths]
        rid = re.sub(r"[^A-Za-z0-9_-]+", "_", key).strip("_")[:40] or "rec"
        recs.append(Recording(
            id=rid, files=[str(p) for p in paths], chapters=[i["duration"] for i in infos],
            duration=sum(i["duration"] for i in infos),
            width=infos[0]["width"], height=infos[0]["height"], fps=infos[0]["fps"],
            has_audio=infos[0]["has_audio"], created=infos[0]["created"],
            role="audio" if infos[0]["width"] == 0 else "unknown"))
    if not recs:
        raise FileNotFoundError(f"no camera or audio files in {ep.sources_dir}")

    by_name = {Path(f).name: r for r in recs for f in r.files}
    warnings: list[str] = []
    s = ep.job.sources

    # master audio
    audio_recs = [r for r in recs if not r.is_video]
    enhanced = False
    if s.audio:
        master = by_name[s.audio]
    elif audio_recs:
        clean = [r for r in audio_recs if ENHANCED.search(Path(r.files[0]).name)]
        master = max(clean or audio_recs, key=lambda r: r.duration)
        enhanced = bool(clean)
    else:
        master = None
    if master is not None:
        enhanced = enhanced or bool(ENHANCED.search(Path(master.files[0]).name))
        master.role = "audio"

    # camera roles
    videos = [r for r in recs if r.is_video]
    if s.pov or s.faces:
        for r in videos:
            names = {Path(f).name for f in r.files}
            r.role = "pov" if s.pov in names else "face" if names & set(s.faces) else "unused"
    else:
        from ..analysis.subjects import detect_people

        for r in videos:
            frames = _sample_frames(r.files[0], r.chapters[0])  # the first chapter is enough to tell
            boxes = detect_people(frames) if len(frames) else []
            areas = [max(((b[2] - b[0]) * (b[3] - b[1]) for b in fb), default=0.0) for fb in boxes]
            r.person_area = float(np.median(areas)) if areas else 0.0
            r.person_seen = float(np.mean([a > 0.02 for a in areas])) if areas else 0.0
            r.role = "face" if r.person_area >= 0.12 and r.person_seen >= 0.5 else "pov"
            log(f"  {r.id}: {r.width}x{r.height} {r.duration / 60:.1f} min, person area {r.person_area:.2f} "
                f"seen {r.person_seen:.0%} -> {r.role}")

    povs = sorted([r for r in videos if r.role == "pov"], key=lambda r: -r.duration * r.width)
    faces = sorted([r for r in videos if r.role == "face"], key=lambda r: -r.duration)
    if not povs and len(faces) > 1:
        warnings.append("no POV camera found; using the least face-filled face camera as background")
        faces.sort(key=lambda r: r.person_area)
        povs, faces = [faces[0]], faces[1:]
    if master is None:
        donor = faces[0] if faces else povs[0] if povs else None
        if donor is None or not donor.has_audio:
            raise FileNotFoundError("no audio: add the lav recording to sources/")
        master = donor
        warnings.append(f"no separate lav recording; using {donor.id}'s own audio as master")

    for r in povs[1:]:
        warnings.append(f"extra POV recording {r.id} not used (one background camera per episode for now)")
    return Media(recordings=recs, master=master.id, enhanced=enhanced,
                 pov=povs[0].id if povs else None, faces=[f.id for f in faces], warnings=warnings)
