"""Render a Timeline with ffmpeg: segments in parallel -> stream-copy concat -> song mix -> MP4.

Each segment is cut from the original clip with an accurate seek and gets an exact frame count from
Timeline.segment_frames(), so cuts land on the frame the beat grid says. All segments share encoder
settings, so the concat is a lossless stream copy.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..ffmpeg import run
from ..timeline.model import MediaRef, OutputFormat, Segment, Timeline

X264 = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-g", "60", "-keyint_min", "60", "-sc_threshold", "0", "-bf", "2"]


def frame_filter(seg: Segment, m: MediaRef, fmt: OutputFormat) -> str:
    tw, th = fmt.width, fmt.height
    head = f"fps={fmt.fps}"
    if seg.crop and seg.crop.mode == "fit":
        bw, bh = tw // 4, th // 4
        return (
            f"{head},split=2[a][b];"
            f"[a]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},gblur=sigma=12,"
            f"eq=brightness=-0.06:saturation=0.85,scale={tw}:{th}[bg];"
            f"[b]scale={tw}:{th}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p"
        )
    aspect = tw / th
    w, h = m.width, m.height
    cx = seg.crop.cx if seg.crop else 0.5
    cy = seg.crop.cy if seg.crop else 0.5
    if w / h > aspect:  # source wider than target: full height, slide horizontally
        cw, ch = int(round(h * aspect / 2) * 2), h
    else:  # source taller: full width, slide vertically
        cw, ch = w, int(round(w / aspect / 2) * 2)
    x = min(max(round(cx * w - cw / 2), 0), w - cw)
    y = min(max(round(cy * h - ch / 2), 0), h - ch)
    return f"{head},crop={cw}:{ch}:{x}:{y},scale={tw}:{th}:flags=lanczos,setsar=1,format=yuv420p"


def render_segment(seg: Segment, m: MediaRef, frames: int, fmt: OutputFormat, out: Path, threads: int = 4) -> None:
    run([
        "-y", "-ss", f"{seg.src_in:.3f}", "-i", m.path, "-an", "-sn", "-dn",
        "-vf", frame_filter(seg, m, fmt), "-frames:v", str(frames), "-r", str(fmt.fps),
        *X264, "-threads", str(threads), "-video_track_timescale", str(fmt.fps * 1000), str(out),
    ])


def render(
    timeline: Timeline,
    media: dict[str, MediaRef],
    out: Path,
    workers: int = 6,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    fmt = timeline.format
    out = out.resolve()  # the concat list resolves relative paths against its own folder
    tmp = out.parent / f".{out.stem}_parts"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    parts = timeline.segment_frames()
    files = [tmp / f"{i:04d}.mp4" for i in range(len(parts))]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(render_segment, seg, media[seg.media_id], f1 - f0, fmt, f)
            for (seg, f0, f1), f in zip(parts, files, strict=True)
        ]
        for done, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if on_progress:
                on_progress(done, len(futs))

    listing = tmp / "list.txt"
    listing.write_text("".join(f"file '{f}'\n" for f in files))
    video = tmp / "video.mp4"
    run(["-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(video)])

    total = parts[-1][2] / fmt.fps
    song = timeline.song
    fade = min(song.fade_out, total / 3)
    afilter = (
        f"loudnorm=I={song.loudness_lufs}:TP=-1.5:LRA=11,aresample=48000,"
        f"afade=t=in:st=0:d=0.03,afade=t=out:st={total - fade:.3f}:d={fade:.3f}"
    )
    run([
        "-y", "-i", str(video), "-ss", f"{song.start:.4f}", "-t", f"{total:.4f}", "-i", song.path,
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", afilter,
        "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-t", f"{total:.4f}",
        "-movflags", "+faststart", str(out),
    ])
    shutil.rmtree(tmp, ignore_errors=True)
    return out
