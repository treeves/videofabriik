"""Ingest: catalog every clip (metadata, capture time, GPS, VFR, slow-mo, HDR) and make proxies.

Originals are never modified. Proxies are 540p (short side), constant 30 fps, H.264 all-intra
(every frame a keyframe), so analysis decodes fast, and studio previews can be cut and joined
by stream copy at any frame.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from ..ffmpeg import probe, run
from ..project import Project
from ..timeline.model import MediaRef

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".mts", ".m2ts", ".avi", ".webm"}
PROXY_SHORT_SIDE = 540
PROXY_FPS = 30


def media_id(path: Path) -> str:
    """Fast content id: size + first and last MiB. Survives renames and moves."""
    size = path.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(1 << 20))
        if size > 2 << 20:
            f.seek(-(1 << 20), 2)
            h.update(f.read(1 << 20))
    return h.hexdigest()[:12]


def parse_iso6709(s: str | None) -> tuple[float | None, float | None]:
    """'+52.5191+013.4074/' (Android) or '+47.5799+012.1665+512.000/' (Apple) -> (lat, lon)."""
    if s and (m := re.match(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", s)):
        return float(m[1]), float(m[2])
    return None, None


def slowmo_factor(capture_fps: float, playback_fps: float) -> float:
    if capture_fps and playback_fps and capture_fps / playback_fps > 1.5:
        return round(capture_fps / playback_fps, 2)
    return 1.0


def _rate(s: str | None) -> float:
    num, _, den = (s or "0/1").partition("/")
    d = float(den or 1)
    return float(num) / d if d else 0.0


def _created(tags: dict[str, str], path: Path) -> datetime | None:
    for key in ("com.apple.quicktime.creationdate", "creation_time"):
        if v := tags.get(key):
            try:
                return datetime.fromisoformat(v)
            except ValueError:
                pass
    if m := re.search(r"(20\d{6})[_-](\d{6})", path.name):  # Samsung/Pixel: 20261003_133958 (local time)
        return datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S")
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def describe(path: Path) -> MediaRef:
    info = probe(path)
    fmt = info["format"]
    tags = {k.lower(): v for k, v in fmt.get("tags", {}).items()}
    v = next(
        s for s in info["streams"]
        if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
    )
    rotation = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    if "rotate" in v.get("tags", {}):
        rotation = int(v["tags"]["rotate"])
    w, h = int(v["width"]), int(v["height"])
    if abs(rotation) % 180 == 90:
        w, h = h, w

    nominal, avg = _rate(v.get("r_frame_rate")), _rate(v.get("avg_frame_rate"))
    playback = avg or nominal
    trc = v.get("color_transfer", "")
    lat, lon = parse_iso6709(tags.get("location") or tags.get("com.apple.quicktime.location.iso6709"))

    return MediaRef(
        id=media_id(path),
        path=str(path.resolve()),
        duration=float(fmt.get("duration") or v.get("duration") or 0),
        fps=round(playback, 3),
        width=w,
        height=h,
        rotation=rotation,
        codec=v.get("codec_name", ""),
        vfr=bool(nominal and avg and abs(nominal - avg) / nominal > 0.01),
        slowmo_factor=slowmo_factor(float(tags.get("com.android.capture.fps") or 0), playback),
        created=_created(tags, path),
        lat=lat,
        lon=lon,
        hdr="hlg" if trc == "arib-std-b67" else "pq" if trc == "smpte2084" else "sdr",
        has_audio=any(s["codec_type"] == "audio" for s in info["streams"]),
        size_bytes=int(fmt.get("size") or path.stat().st_size),
    )


def proxy_filter(m: MediaRef) -> str:
    chain = []
    if m.hdr != "sdr":
        # HLG/PQ -> SDR BT.709. Not exercised yet: test-project-1 has no HDR clips.
        chain.append(
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv"
        )
    chain.append(f"fps={PROXY_FPS}")
    side = PROXY_SHORT_SIDE
    chain.append(f"scale=-2:{side}:flags=bicubic" if m.landscape else f"scale={side}:-2:flags=bicubic")
    chain.append("format=yuv420p")
    return ",".join(chain)


def make_proxy(m: MediaRef, out: Path, threads: int = 6) -> None:
    tmp = out.with_suffix(".tmp.mp4")
    run([
        "-y", "-i", m.path, "-map", "0:v:0", "-an", "-sn", "-dn",
        "-vf", proxy_filter(m),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-g", "1", "-keyint_min", "1", "-bf", "0", "-sc_threshold", "0",
        "-threads", str(threads), "-movflags", "+faststart", str(tmp),
    ])
    tmp.replace(out)


def find_clips(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*")
        if p.suffix.lower() in VIDEO_EXT and p.is_file() and not p.name.startswith(".")
    )


def ingest(
    project: Project, workers: int = 4, on_progress: Callable[[MediaRef, str], None] | None = None
) -> list[MediaRef]:
    known = {m.id: m for m in project.load_media()}
    media: list[MediaRef] = []
    for path in find_clips(project.clips_dir):
        m = describe(path)
        if prev := known.get(m.id):
            m.proxy = prev.proxy
        media.append(m)

    todo = [m for m in media if not (m.proxy and Path(m.proxy).exists())]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for m in todo:
            out = project.proxies_dir / f"{m.id}.mp4"
            futures[pool.submit(make_proxy, m, out)] = (m, out)
        for fut in as_completed(futures):
            m, out = futures[fut]
            fut.result()
            m.proxy = str(out)
            if on_progress:
                on_progress(m, "proxy")

    media.sort(key=lambda m: (_sort_time(m.created), m.name))
    project.save_media(media)
    return media


def _sort_time(dt: datetime | None) -> float:
    if dt is None:
        return float("inf")
    return dt.timestamp() if dt.tzinfo else dt.replace(tzinfo=UTC).timestamp()
