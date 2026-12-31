"""Composite the episode in chunks with ffmpeg, then join them by stream copy and lay the mix under.

A chunk is one continuous stretch of the master clock (a piece, or up to CHUNK_S of one), so every
chunk reads each camera from a single seek. Each chunk's ffmpeg command is hashed: re-running after
moving one cut-in re-renders only the chunks it touches. Chunks run in parallel (`jobs`), and a
crashed overnight run picks up where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel

from .. import ffmpeg
from ..config import ffmpeg_bin
from .discover import Media, concat_list, input_args
from .plan import EditPlan, Overlay
from .spec import Episode
from .sync import Sync

CHUNK_S = 45.0
GLITCH_S = 0.12      # whole-frame chroma split at transitions


class Chunk(BaseModel):
    index: int
    m0: float
    o0: float
    frames: int


class EncodeCfg(BaseModel):
    codec: str = "h264"
    crf: int = 22
    preset: str = "veryfast"
    threads: int = 0
    hwaccel: str = "none"     # none | vaapi (decode only; encode stays x264 for identical chunks)


def chunks(plan: EditPlan) -> list[Chunk]:
    F = plan.fps
    out, i = [], 0
    for p in plan.pieces:
        f0 = round(p.out0 * F)
        f1 = round(p.out1 * F)
        n = max(1, math.ceil((f1 - f0) / (CHUNK_S * F)))
        step = (f1 - f0) / n
        for k in range(n):
            a, b = f0 + round(k * step), f0 + round((k + 1) * step)
            if b > a:
                out.append(Chunk(index=i, m0=p.m0 + (a - f0) / F, o0=a / F, frames=b - a))
                i += 1
    return out


def encoder_args(cfg: EncodeCfg, fps: int) -> list[str]:
    common = ["-pix_fmt", "yuv420p", "-r", str(fps), "-g", str(fps * 2), "-video_track_timescale", str(fps * 1000)]
    if cfg.codec == "hevc":
        return ["-c:v", "libx265", "-preset", cfg.preset, "-crf", str(cfg.crf + 4), "-tag:v", "hvc1",
                "-x265-params", "log-level=error", *common]
    return ["-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf), "-profile:v", "high", *common]


def bg_filter(show, W: int, H: int, threads: int = 0) -> str:
    """Scale-to-cover plus the show's background zoom and framing, as an ffmpeg filter chain."""
    b = show.background
    z = max(1.0, b.zoom)
    Wz, Hz = int(round(W * z / 2) * 2), int(round(H * z / 2) * 2)
    tx = min(1.0, max(0.0, (b.cx * z - 0.5) / (z - 1))) if z > 1 else 0.5
    ty = min(1.0, max(0.0, (b.cy * z - 0.5) / (z - 1))) if z > 1 else 0.5
    th = f":threads={threads}" if threads else ""
    return (f"scale={Wz}:{Hz}:force_original_aspect_ratio=increase:flags=bicubic{th},"
            f"crop={W}:{H}:(iw-{W})*{tx:.4f}:(ih-{H})*{ty:.4f},setsar=1")


def _between(spans: list[tuple[float, float]]) -> str:
    return "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in spans) or "0"


def _face_curve(lift: float) -> str:
    """Shadow/midtone lift for a backlit face; 0 disables."""
    if lift <= 0:
        return "null"
    a = min(0.95, 0.25 + 0.12 * lift)
    b = min(0.97, 0.50 + 0.10 * lift)
    return f"curves=master='0/0 0.25/{a:.3f} 0.5/{b:.3f} 1/1',eq=saturation={1 + 0.08 * lift:.3f}"


def chunk_command(ep: Episode, media: Media, sync: Sync, plan: EditPlan, gfx: dict[str, str], ch: Chunk,
                  out: Path, cfg: EncodeCfg) -> list[str]:
    F, W, H = plan.fps, plan.width, plan.height
    d = ch.frames / F
    o0, o1 = ch.o0, ch.o0 + d
    hw = ["-hwaccel", "vaapi"] if cfg.hwaccel == "vaapi" else []
    hw += ["-threads", str(cfg.threads)] if cfg.threads else []
    sth = f":threads={cfg.threads}" if cfg.threads else ""
    inputs: list[list[str]] = []
    graph: list[str] = []

    def add_input(args: list[str]) -> int:
        inputs.append(args)
        return len(inputs) - 1

    # background: POV, or the first face full-frame when there is no POV
    bg_id = media.pov or (media.faces[0] if media.faces else None)
    faces = [f for f in media.faces if f != bg_id] if media.pov is None else list(media.faces)
    rec = media.rec(bg_id)
    t = sync.results[bg_id].to_rec(ch.m0)
    pad = max(0.0, -t)
    k = add_input([*hw, "-ss", f"{max(0.0, t):.3f}", "-t", f"{d + 0.5:.3f}", *input_args(concat_list(ep, rec))])
    graph.append(f"[{k}:v]fps={F},{bg_filter(ep.show, W, H, cfg.threads)},setpts=PTS-STARTPTS+{pad:.3f}/TB,tpad=start_duration={pad:.3f}:stop_mode=clone:"
                 f"stop_duration={d:.3f},trim=duration={d:.4f},format=yuv420p[b0]")
    cur, n = "b0", 0

    def step() -> str:
        nonlocal n
        n += 1
        return f"b{n}"

    # cut-ins sit under the face windows (the house style); `over_face` / full-size ones go on top
    flashes: list[tuple[float, float]] = [(c - o0, c - o0 + GLITCH_S) for c in plan.cuts if o0 < c < o1]
    live = [o for o in plan.overlays if o.out1 > o0 and o.out0 < o1]
    under = [o for o in live if o.kind in ("image", "video") and not o.over_face]
    for o in under:
        cur = _overlay(o, o.out0 - o0, o.out1 - o0, d, F, gfx, add_input, graph, cur, step, flashes, sth)

    # face windows
    lift = ep.show.pip.face_lift
    for i, fid in enumerate(faces[: len(plan.pip_rects)]):
        x, y, w, h = plan.pip_rects[i]
        frec, fs = media.rec(fid), sync.results[fid]
        ft = fs.to_rec(ch.m0)
        if ft >= frec.duration or ft + d <= 0:
            continue
        start_off = max(0.0, -ft)
        if f"pip{i}.shadow" in gfx:
            sp = int(gfx[f"pip{i}.shadow_pad"])
            s = add_input(["-loop", "1", "-framerate", str(F), "-t", f"{d:.3f}", "-i", gfx[f"pip{i}.shadow"]])
            nxt = step()
            graph.append(f"[{cur}][{s}:v]overlay={x - sp + 10}:{y - sp + 14}:shortest=1[{nxt}]")
            cur = nxt
        fk = add_input([*hw, "-ss", f"{max(0.0, ft):.3f}", "-t", f"{d - start_off + 0.5:.3f}",
                        *input_args(concat_list(ep, frec))])
        mk = add_input(["-loop", "1", "-framerate", str(F), "-t", f"{d:.3f}", "-i", gfx[f"pip{i}.mask"]])
        graph.append(f"[{fk}:v]fps={F},scale={w}:{h}:flags=bicubic{sth},setsar=1,{_face_curve(lift)},format=yuva420p,"
                     f"setpts=PTS-STARTPTS+{start_off:.3f}/TB[f{i}]")
        graph.append(f"[{mk}:v]format=gray,scale={w}:{h}[m{i}]")
        graph.append(f"[f{i}][m{i}]alphamerge[fa{i}]")
        nxt = step()
        graph.append(f"[{cur}][fa{i}]overlay={x}:{y}:eof_action=pass[{nxt}]")
        cur = nxt

    # everything else over the faces: cards, titles, lower thirds, logo (z-order already sorted)
    for o in live:
        if o in under:
            continue
        s, e = o.out0 - o0, o.out1 - o0           # chunk-relative; may run past either edge
        cur = _overlay(o, s, e, d, F, gfx, add_input, graph, cur, step, flashes, sth)

    # captions
    if ep.show.captions.burn_in:
        ass = ep.work / "captions" / f"chunk{ch.index:04d}.ass"
        from .captions import write_ass

        write_ass(ep.show, plan, ass, o0, o1)
        from ..config import REPO_ROOT

        fonts = REPO_ROOT / "tools" / "fonts"
        nxt = step()
        esc = str(ass).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        graph.append(f"[{cur}]subtitles=filename='{esc}':fontsdir='{fonts}'[{nxt}]")
        cur = nxt

    if flashes:
        nxt = step()
        win = _between(flashes)
        graph.append(f"[{cur}]chromashift=cbh=14:crh=-14:cbv=4:crv=-4:edge=wrap:enable='{win}',"
                     f"noise=alls=22:allf=t:enable='{win}'[{nxt}]")
        cur = nxt
    graph.append(f"[{cur}]format=yuv420p[vout]")

    args = []
    for a in inputs:
        args += a
    ft = ["-filter_threads", str(cfg.threads)] if cfg.threads else []
    return [*ft, *args, "-filter_complex", ";".join(graph), "-map", "[vout]", "-an", "-frames:v", str(ch.frames),
            *encoder_args(cfg, F), "-threads", str(cfg.threads or 0), "-y", str(out)]


def _overlay(o: Overlay, s: float, e: float, d: float, F: int, gfx: dict[str, str], add_input, graph: list[str],
             cur: str, step, flashes: list, sth: str = "") -> str:
    D = 0.4 if o.transition == "glitch" else 0.25
    vis0, vis1 = max(0.0, s), min(d, e)
    # shadow under the picture
    if f"{o.id}.shadow" in gfx:
        sp = int(gfx[f"{o.id}.shadow_pad"])
        k = add_input(["-loop", "1", "-framerate", str(F), "-t", f"{d:.3f}", "-i", gfx[f"{o.id}.shadow"]])
        graph.append(f"[{k}:v]format=rgba{_fades(s, e, d, D)}[sh_{o.id}]")
        nxt = step()
        graph.append(f"[{cur}][sh_{o.id}]overlay={o.x - sp + 12}:{o.y - sp + 16}:enable='between(t,{vis0:.3f},"
                     f"{vis1:.3f})'[{nxt}]")
        cur = nxt

    src = gfx.get(o.id, o.src)
    if o.kind == "video":
        skip = max(0.0, -s)
        k = add_input(["-ss", f"{o.src_in + skip:.3f}", "-t", f"{vis1 - vis0 + 0.5:.3f}", "-i", src])
        prep = f"[{k}:v]fps={F},scale={o.w}:{o.h}:flags=bicubic{sth},setsar=1,format=rgba,setpts=PTS-STARTPTS+{vis0:.3f}/TB"
    else:
        k = add_input(["-loop", "1", "-framerate", str(F), "-t", f"{d:.3f}", "-i", src])
        size = "" if o.id in gfx else f"scale={o.w}:{o.h}:flags=lanczos,"   # graphics stage pre-scales
        prep = f"[{k}:v]{size}format=rgba"
    if o.transition == "cut":
        fades = ""
    elif o.kind == "logo":
        fades = _fades(s, 1e9, d, 0.6) + f",colorchannelmixer=aa={o.opacity:.2f}"
    else:
        fades = _fades(s, e, d, 0.10 if o.transition == "glitch" else 0.3)
    glitch = ""
    bx, by = o.x, o.y
    if o.kind == "title":   # title PNGs are cropped to their text; the offset rides along in gfx
        tx, ty = (int(v) for v in gfx.get(f"{o.id}.xy", "0,0").split(","))
        bx, by = o.x + tx, o.y + ty
    xexpr = str(bx)
    if o.transition == "glitch":
        win = f"between(t,{s:.3f},{s + D:.3f})+between(t,{e - D:.3f},{e:.3f})"
        glitch = f",rgbashift=rh=-18:bh=18:gv=6:edge=smear:enable='{win}'"
        xexpr = f"{bx}+({win})*28*sin(t*171)*sin(t*37)"
        for a in (s, e - GLITCH_S):
            if 0 <= a < d and o.kind not in ("logo",):
                flashes.append((a, a + GLITCH_S))
    graph.append(f"{prep}{fades}{glitch}[ov_{o.id}]")
    nxt = step()
    pos = f"x='{xexpr}':y={by}"
    graph.append(f"[{cur}][ov_{o.id}]overlay={pos}:eof_action=pass:enable='between(t,{vis0:.3f},{vis1:.3f})'[{nxt}]")
    return nxt


def _fades(s: float, e: float, d: float, fd: float) -> str:
    """Alpha fade in at s and out at e, only where those moments fall inside this chunk."""
    out = ""
    if 0 <= s < d:
        out += f",fade=t=in:st={s:.3f}:d={fd:.2f}:alpha=1"
    if 0 < e - fd < d:
        out += f",fade=t=out:st={e - fd:.3f}:d={fd:.2f}:alpha=1"
    return out


def _run(cmd: list[str], log_path: Path) -> tuple[bool, str]:
    full = [ffmpeg_bin(), "-hide_banner", "-nostdin", "-loglevel", "error", *cmd]
    proc = subprocess.run(full, capture_output=True, check=False)
    if proc.returncode != 0:
        log_path.write_text(" ".join(full) + "\n\n" + proc.stderr.decode())
        return False, proc.stderr.decode()[-1500:]
    return True, ""


def render_intro(ep: Episode, cfg: EncodeCfg) -> Path | None:
    """The show intro at this canvas, silent (its sound effects are cues in the mix), cached in the show."""
    intro = ep.show.intro
    if intro is None:
        return None
    src = ep.show.path(intro.file)
    if not src.is_file():
        raise FileNotFoundError(f"show intro not found: {src}")
    F, W, H = ep.show.canvas.fps, ep.show.canvas.width, ep.show.canvas.height
    out_dur = (intro.src_out or float(ffmpeg.probe(src)["format"]["duration"])) - intro.src_in
    frames = round(out_dur * F)
    key = hashlib.sha1(json.dumps([str(src), src.stat().st_size, intro.src_in, frames, W, H, F,
                                   encoder_args(cfg, F)]).encode()).hexdigest()[:10]
    out = ep.show.root / "rendered" / f"intro-{W}x{H}-{F}-{key}.mp4"
    if out.is_file():
        return out
    out.parent.mkdir(exist_ok=True)
    ok, err = _run(["-ss", f"{intro.src_in:.3f}", "-i", str(src), "-vf",
                    (f"fps={F},scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
                    f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p"),
                    "-frames:v", str(frames), "-an", *encoder_args(cfg, F), "-y", str(out)], out.with_suffix(".log"))
    if not ok:
        raise ffmpeg.FFmpegError(f"intro render failed: {err}")
    return out


def render(ep: Episode, media: Media, sync: Sync, plan: EditPlan, gfx: dict[str, str], audio: Path,
           out_path: Path, cfg: EncodeCfg, jobs: int = 0, log=print) -> Path:
    # Measured on fw13 (12c/24t laptop): one chunk with 8 threads ran 25 fps; two chunks at 6 threads
    # each ran 7 fps apiece, 12 threads alone 11 fps. Decoder, filter and encoder each take `threads`,
    # so parallel chunks oversubscribe and thermals do the rest. Default: one chunk, <= 8 threads.
    cores = os.cpu_count() or 4
    jobs = jobs or 1
    if not cfg.threads:
        cfg = cfg.model_copy(update={"threads": max(2, min(8, cores // jobs))})
    cdir = ep.work / "chunks"
    cdir.mkdir(exist_ok=True)
    (ep.work / "captions").mkdir(exist_ok=True)
    todo = []
    plan_chunks = chunks(plan)
    files = []
    for ch in plan_chunks:
        tmp = cdir / f"chunk{ch.index:04d}.mp4"
        cmd = chunk_command(ep, media, sync, plan, gfx, ch, tmp, cfg)
        # thread counts differ between hosts but not in what the chunk shows: leave them out of the key
        thr = ("-threads", "-filter_threads")
        stable = [re.sub(r":threads=\d+", "", a) for i, a in enumerate(cmd[:-1])
                  if a not in thr and (i == 0 or cmd[i - 1] not in thr)]
        key = hashlib.sha1(json.dumps(stable).encode()).hexdigest()[:12]
        final = cdir / f"chunk{ch.index:04d}-{key}.mp4"
        files.append(final)
        if not final.is_file():
            cmd[-1] = str(tmp)
            todo.append((ch, cmd, tmp, final))
    log(f"  {len(plan_chunks)} chunks, {len(todo)} to render, {jobs} at a time, {cfg.threads} threads each")
    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(_run, cmd, cdir / f"chunk{ch.index:04d}.err.txt"): (ch, tmp, final)
                for ch, cmd, tmp, final in todo}
        for f in as_completed(futs):
            ch, tmp, final = futs[f]
            ok, err = f.result()
            if ok:
                tmp.rename(final)
                done += 1
                el = time.time() - t0
                log(f"  chunk {ch.index + 1}/{len(plan_chunks)} done ({done}/{len(todo)}, {el:.0f}s, "
                    f"~{el / done * (len(todo) - done):.0f}s left)")
            else:
                failed.append(ch.index)
                log(f"  chunk {ch.index} FAILED: {err[-400:]}")
    if failed:
        raise ffmpeg.FFmpegError(f"{len(failed)} chunks failed (see {cdir}/*.err.txt): {failed[:10]}")

    intro = Path(plan.intro) if plan.intro else None
    lst = ep.work / "chunks" / "concat.txt"
    lines = ([f"file '{intro}'"] if intro else []) + [f"file '{f}'" for f in files]
    lst.write_text("\n".join(lines) + "\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg.run(["-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(audio), "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-shortest",
                "-movflags", "+faststart", str(out_path)])
    # sweep chunks from older versions of the plan
    keep = set(files)
    for f in cdir.glob("chunk*-*.mp4"):
        if f not in keep:
            f.unlink()
    return out_path
