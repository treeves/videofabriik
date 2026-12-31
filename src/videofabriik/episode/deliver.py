"""Everything beside the video: contact sheet, thumbnail candidates, an OTIO timeline for touch-ups
in Kdenlive or Resolve, and a report of what the job decided and why."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .. import ffmpeg
from .ai import Metadata
from .discover import Media
from .plan import EditPlan
from .spec import Episode
from .sync import Sync
from .transcribe import mmss


def contact_sheet(video: Path, out: Path, cols: int = 6, rows: int = 7) -> None:
    """One frame per cell by seeking (not decoding the whole episode), timestamps burned in."""
    from concurrent.futures import ThreadPoolExecutor

    dur = float(ffmpeg.probe(video)["format"]["duration"])
    n = cols * rows
    times = [dur * (i + 0.5) / n for i in range(n)]
    with ThreadPoolExecutor(4) as pool:
        frames = list(pool.map(lambda t: _frame(str(video), t, 320), times))
    w = 320
    h = next((f.height for f in frames if f is not None), 180)
    sheet = Image.new("RGB", (cols * w, rows * h))
    font = ImageFont.load_default(16)
    for i, (t, f) in enumerate(zip(times, frames, strict=True)):
        if f is None:
            continue
        x, y = (i % cols) * w, (i // cols) * h
        sheet.paste(f.resize((w, h)), (x, y))
        d = ImageDraw.Draw(sheet)
        d.rectangle([x, y, x + 62, y + 20], fill=(0, 0, 0))
        d.text((x + 4, y + 2), mmss(t), font=font, fill=(255, 220, 0))
    sheet.save(out, quality=85)


def _frame(src: str, t: float, width: int) -> Image.Image | None:
    try:
        proc = ffmpeg.run(["-ss", f"{max(0.0, t):.2f}", "-i", src, "-frames:v", "1", "-vf", f"scale={width}:-2",
                           "-f", "image2pipe", "-c:v", "png", "-"], capture=True)
        return Image.open(io.BytesIO(proc.stdout)).convert("RGB")
    except (ffmpeg.FFmpegError, OSError):
        return None


def _sharpness(img: Image.Image) -> float:
    import numpy as np

    g = np.asarray(img.convert("L").resize((320, 180)), dtype=np.float32)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var()) * (0.5 + float(g.mean()) / 255)


def thumbnails(ep: Episode, plan: EditPlan, meta: Metadata, media: Media, sync: Sync, n: int = 3) -> list[Path]:
    """1280x720 candidates: POV frame darkened, the face large on the right, thumbnail words on the left."""
    if not media.faces:
        return []
    face, pov = media.rec(media.faces[0]), media.rec(media.pov) if media.pov else None
    fs = sync.results[face.id]
    # candidate moments: the middle of long speech spans (people look animated mid-sentence)
    spans = sorted(plan.speech, key=lambda s: s[0] - s[1])[: n * 4]
    cands = []
    for a, b in spans:
        t = (a + b) / 2
        m = next((p.m0 + (t - p.out0) for p in plan.pieces if p.out0 <= t < p.out1), None)
        if m is None:
            continue
        img = _frame(face.files[0], fs.to_rec(m), 1280)
        if img is not None:
            cands.append((_sharpness(img), m, img))
    cands.sort(key=lambda c: -c[0])
    show = ep.show
    head = ImageFont.truetype(str(show.font("heading")), 104)
    small = ImageFont.truetype(str(show.font("body")), 36)
    words = (meta.thumbnail_text or ep.job.title or show.name).replace("/", " ").upper().split()
    lines, cur = [], ""
    for w in words:                                    # wrap into a 560 px column
        trial = f"{cur} {w}".strip()
        if head.getlength(trial) > 560 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    lines.append(cur)
    from ..ffmpeg import run as ff_run
    from .render import _face_curve, bg_filter

    out = []
    for k, (_s, m, _img) in enumerate(cands[:n]):
        # background: the ride, framed like the episode, darkened
        bg = None
        if pov is not None:
            try:
                proc = ff_run(["-ss", f"{max(0.0, sync.results[pov.id].to_rec(m)):.2f}", "-i", pov.files[0],
                               "-frames:v", "1", "-vf", bg_filter(show, 1280, 720), "-f", "image2pipe",
                               "-c:v", "png", "-"], capture=True)
                bg = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
            except (ffmpeg.FFmpegError, OSError):
                bg = None
        canvas = (bg or Image.new("RGB", (1280, 720), (20, 40, 25))).resize((1280, 720))
        canvas = Image.blend(canvas, Image.new("RGB", (1280, 720), (0, 0, 0)), 0.5).filter(ImageFilter.GaussianBlur(3))
        # the face: lifted like the PiP, cropped tall and big on the right
        try:
            proc = ff_run(["-ss", f"{max(0.0, fs.to_rec(m)):.2f}", "-i", face.files[0], "-frames:v", "1", "-vf",
                           f"scale=1280:-2,{_face_curve(show.pip.face_lift)}", "-f", "image2pipe", "-c:v", "png", "-"],
                          capture=True)
            fimg = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
        except (ffmpeg.FFmpegError, OSError):
            continue
        fw, fh = fimg.size
        cw = int(fh * 0.92)                            # near-square crop around the centre
        fimg = fimg.crop(((fw - cw) // 2, 0, (fw + cw) // 2, fh)).resize((660, int(660 * fh / cw)))
        canvas.paste(fimg, (1280 - 660, (720 - fimg.height) // 2))
        # fade the face's left edge into the dark background (opaque at the seam, clear 220 px in)
        fade = Image.linear_gradient("L").rotate(-90, expand=True).resize((220, 720))   # 255 left -> 0 right
        canvas.paste(Image.new("RGB", (220, 720), (0, 0, 0)), (1280 - 660, 0), fade.point(lambda v: int(v * 0.8)))
        d = ImageDraw.Draw(canvas)
        y = 360 - len(lines[:4]) * 58
        for ln in lines[:4]:
            d.text((44 + 5, y + 5), ln, font=head, fill=(0, 0, 0))
            d.text((44, y), ln, font=head, fill=(255, 255, 255))
            y += 116
        d.text((46, 662), show.name.upper(), font=small, fill=(141, 198, 63))
        p = ep.out / f"thumbnail-{k + 1}.jpg"
        canvas.save(p, quality=90)
        out.append(p)
    return out


def export_otio(ep: Episode, plan: EditPlan, media: Media, sync: Sync, out: Path) -> Path:
    """Cut list as OpenTimelineIO: V1 background pieces, V2+ face pieces, V3+ cut-ins, A1 the mix.

    Kdenlive and Resolve import the cuts and media links; the PiP layout itself (scale/position) is
    a render decision and is noted in each clip's metadata rather than carried as a transform."""
    import opentimelineio as otio

    F = plan.fps
    rt = lambda s: otio.opentime.RationalTime(round(s * F), F)
    tl = otio.schema.Timeline(name=f"{ep.show.name} — {ep.job.title}")
    tl.global_start_time = rt(0)

    def track(name, kind=otio.schema.TrackKind.Video):
        t = otio.schema.Track(name=name, kind=kind)
        tl.tracks.append(t)
        return t

    def ref(path: str) -> otio.schema.ExternalReference:
        return otio.schema.ExternalReference(target_url=Path(path).resolve().as_uri())

    v1 = track("V1 background")
    if plan.intro:
        v1.append(otio.schema.Clip(name="intro", media_reference=ref(plan.intro),
                                   source_range=otio.opentime.TimeRange(rt(0), rt(plan.body_start))))
    bg = media.pov or (media.faces[0] if media.faces else None)
    for rid, t in [(bg, v1)] + [(f, track(f"V{i + 2} face {f}")) for i, f in enumerate(media.faces) if f != bg]:
        rec, s = media.rec(rid), sync.results[rid]
        if t is not v1 and plan.body_start > 0:
            t.append(otio.schema.Gap(source_range=otio.opentime.TimeRange(rt(0), rt(plan.body_start))))
        for p in plan.pieces:
            start = s.to_rec(p.m0)
            clip = otio.schema.Clip(name=f"{rid} {mmss(p.m0)}", media_reference=ref(rec.files[0]),
                                    source_range=otio.opentime.TimeRange(rt(max(0.0, start)), rt(p.m1 - p.m0)))
            if t is not v1:
                i = media.faces.index(rid)
                if i < len(plan.pip_rects):
                    clip.metadata["videofabriik"] = {"pip_rect": plan.pip_rects[i]}
            t.append(clip)
    ins = track("V cut-ins")
    cursor = 0.0
    for o in sorted((o for o in plan.overlays if o.kind in ("image", "video")), key=lambda o: o.out0):
        if o.out0 > cursor:
            ins.append(otio.schema.Gap(source_range=otio.opentime.TimeRange(rt(0), rt(o.out0 - cursor))))
        clip = otio.schema.Clip(name=o.label, media_reference=ref(o.src),
                                source_range=otio.opentime.TimeRange(rt(o.src_in), rt(o.out1 - o.out0)))
        clip.metadata["videofabriik"] = {"rect": [o.x, o.y, o.w, o.h]}
        ins.append(clip)
        cursor = o.out1
    a1 = track("A1 mix", otio.schema.TrackKind.Audio)
    mix = ep.work / "audio" / "mix.wav"
    a1.append(otio.schema.Clip(name="mix", media_reference=ref(str(mix)),
                               source_range=otio.opentime.TimeRange(rt(0), rt(plan.duration))))
    for c in plan.cuts:
        v1.markers.append(otio.schema.Marker(name="jump cut", marked_range=otio.opentime.TimeRange(rt(c), rt(0))))
    otio.adapters.write_to_file(tl, str(out))
    return out


def output_checks(video: Path, plan: EditPlan) -> list[str]:
    """Facts about the delivered file, so a run can be trusted without opening it."""
    import json as _json
    import re as _re

    info = ffmpeg.probe(video)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    vd = float(v.get("duration", info["format"]["duration"]))
    ad = float(a.get("duration", 0)) if a else 0.0
    proc = ffmpeg.run(["-i", str(video), "-vn", "-af", "loudnorm=print_format=json", "-f", "null", "-"],
                      capture=True, loglevel="info")
    m = _re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr.decode())
    lufs = _json.loads(m.group(0)) if m else {}
    size = video.stat().st_size
    return [
        f"file: {size / 1e9:.2f} GB, {size * 8 / max(vd, 1) / 1e6:.1f} Mb/s average",
        (f"video {v['width']}x{v['height']} {v.get('codec_name')} {vd:.2f}s; audio {ad:.2f}s "
        f"(A/V difference {abs(vd - ad) * 1000:.0f} ms); plan {plan.duration:.2f}s"),
        f"loudness {lufs.get('input_i', '?')} LUFS integrated, true peak {lufs.get('input_tp', '?')} dBTP",
    ]


def report(ep: Episode, plan: EditPlan, state: dict, out: Path, checks: list[str] | None = None) -> Path:
    kept = sum(p.m1 - p.m0 for p in plan.pieces)
    span = (plan.pieces[-1].m1 - plan.pieces[0].m0) if plan.pieces else 0
    lines = [f"# {ep.show.name}: {ep.job.title}", "",
             f"- video: {mmss(plan.duration)} ({plan.width}x{plan.height} @ {plan.fps}), intro {plan.body_start:.1f}s",
             f"- kept {kept / 60:.1f} of {span / 60:.1f} min of the ride ({ep.job.pace} pace, {len(plan.pieces)} pieces)",
             f"- captions: {len(plan.captions)} lines, burned in: {ep.show.captions.burn_in}",
             *[f"- {c}" for c in checks or []], "",
             "## On screen", "", "| from | to | what |", "|---|---|---|"]
    for o in plan.overlays:
        lines.append(f"| {mmss(o.out0)} | {mmss(o.out1)} | {o.kind}: {o.label} |")
    if plan.warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in plan.warnings]
    lines += ["", "## Stages", "", "| stage | seconds | host | finished |", "|---|---|---|---|"]
    for k, v in state.items():
        lines.append(f"| {k} | {v.get('seconds')} | {v.get('host')} | {v.get('done')} |")
    out.write_text("\n".join(lines) + "\n")
    return out
