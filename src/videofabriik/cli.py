"""`vf` command line. Each stage reads/writes JSON in the work dir so stages can be rerun independently."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from . import config

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="videofabriik: beat-synced montages and editor-free episode jobs")
console = Console()
config.load_env()

from .episode.cli import job_app, show_app

app.add_typer(job_app, name="job")
app.add_typer(show_app, name="show")


@app.command()
def doctor() -> None:
    """Check that the toolchain is usable."""
    import subprocess

    t = Table(show_header=False)
    ff = config.ffmpeg_bin()
    ver = subprocess.run([ff, "-hide_banner", "-version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]
    t.add_row("ffmpeg", f"{ff}\n{ver}")
    encs = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False).stdout
    for e in ["libx264", "libx265", "libsvtav1", "aac"]:
        t.add_row(f"  encoder {e}", "[green]ok[/]" if f" {e} " in encs else "[red]missing[/]")
    filt = subprocess.run([ff, "-hide_banner", "-filters"], capture_output=True, text=True, check=False).stdout
    for f in ["zscale", "libplacebo", "xfade", "vidstabtransform"]:
        t.add_row(f"  filter {f}", "[green]ok[/]" if f" {f} " in filt else "[yellow]missing[/]")

    for mod in ["torch", "beat_this", "librosa", "scenedetect", "cv2", "opentimelineio"]:
        try:
            m = __import__(mod)
            t.add_row(mod, f"[green]{getattr(m, '__version__', 'ok')}[/]")
        except Exception as exc:  # noqa: BLE001
            t.add_row(mod, f"[red]{exc}[/]")
    try:
        import opentimelineio as otio

        t.add_row("  otio adapters", ", ".join(otio.adapters.available_adapter_names()))
    except Exception as exc:  # noqa: BLE001
        t.add_row("  otio adapters", f"[red]{exc}[/]")

    adobe = Path("/mnt/c/Program Files/Adobe")
    pp = sorted(p.name for p in adobe.glob("Adobe Premiere Pro*")) if adobe.exists() else []
    t.add_row("Premiere (Windows)", ", ".join(pp) or "[yellow]not found[/]")
    t.add_row("work dir", str(config.work_dir()))
    console.print(t)


@app.command("analyze-song")
def analyze_song_cmd(song: Path, out: Path | None = None) -> None:
    """Beats, downbeats, tempo and energy curve for a song (any audio/video file)."""
    from .analysis.music import analyze_song

    with console.status("tracking beats…"):
        res = analyze_song(song)
    out = out or config.work_dir() / "analysis" / f"{song.stem}.music.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res.model_dump_json(indent=1))
    console.print(
        f"[bold]{song.name}[/]  {res.duration:.1f}s  {res.tempo_bpm} BPM  {res.beats_per_bar}/4  "
        f"{len(res.beats)} beats, {len(res.downbeats)} bars  ->  {out}"
    )


@app.command("study-reference")
def study_reference(video: Path, audio: Path | None = None, threshold: float = 0.5) -> None:
    """Learn editing style from a finished montage: cut timing vs the beat grid."""
    from .analysis.cuts import study
    from .analysis.music import analyze_song
    from .analysis.shots import detect_transitions

    with console.status("tracking beats…"):
        music = analyze_song(audio or video)
    with console.status("detecting shot boundaries (TransNetV2)…"):
        transitions, fps = detect_transitions(video, threshold=threshold)
    res = study(video, music, transitions, fps)

    out = config.work_dir() / "analysis" / f"{video.stem}.study.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"music": music.model_dump(), "study": res.model_dump()}, indent=1))

    lo, hi = res.offset_ms_iqr
    t = Table(title=f"Edit study: {video.name}", show_header=False)
    t.add_row("song", f"{music.duration:.1f}s, {music.tempo_bpm} BPM, {music.beats_per_bar} beats/bar")
    t.add_row("cuts", f"{res.n_cuts}: {res.n_hard} hard, {res.n_soft} dissolve/fade  (median shot {res.median_shot_seconds}s)")
    t.add_row("hard-cut offset from beat", f"median {res.offset_ms_median:+} ms ({res.offset_frames_median:+} frames @ {fps:g}), IQR {lo:+}…{hi:+} ms")
    t.add_row("hard cuts within ±33 / ±67 ms of a beat", f"{res.pct_within_33ms}% / {res.pct_within_67ms}%")
    t.add_row("hard cuts nearer a half-beat", f"{res.pct_near_halfbeat}%")
    t.add_row("on-beat cuts by beat of bar", "  ".join(f"beat {k}: {v}" for k, v in res.beat_in_bar.items()))
    t.add_row("shot length (beats)", "  ".join(f"{k}:{v}" for k, v in res.shot_beats_histogram.items()))
    t.add_row("energy vs shot length (Spearman)", f"{res.energy_shotlen_corr:+}")
    console.print(t)
    console.print(f"saved -> {out}")


@app.command()
def ingest(project: Path, clips: Path | None = None, workers: int = 4) -> None:
    """Catalog a project's clips and make 540p all-intra proxies (originals are never touched)."""
    from .media.ingest import find_clips
    from .media.ingest import ingest as run_ingest
    from .project import Project

    proj = Project(project, clips)
    n = len(find_clips(proj.clips_dir))
    with console.status(f"ingesting {n} clips from {proj.clips_dir}…") as status:
        done = 0

        def progress(m, _stage):
            nonlocal done
            done += 1
            status.update(f"proxies {done} done… (last: {m.name})")

        media = run_ingest(proj, workers=workers, on_progress=progress)

    t = Table(title=f"{proj.name}: {len(media)} clips, {sum(m.duration for m in media):.0f}s")
    for col in ["clip", "time", "dur", "size", "fps", "flags", "gps"]:
        t.add_column(col)
    for m in media:
        flags = " ".join(f for f in [
            m.hdr.upper() if m.hdr != "sdr" else "",
            f"slowmo×{m.slowmo_factor:g}" if m.slowmo_factor > 1 else "",
            "VFR" if m.vfr else "",
            f"rot{m.rotation}" if m.rotation else "",
        ] if f)
        gps = f"{m.lat:.3f},{m.lon:.3f}" if m.lat is not None else "-"
        when = m.created.strftime("%m-%d %H:%M") if m.created else "-"
        t.add_row(m.name, when, f"{m.duration:.1f}", f"{m.width}x{m.height}", f"{m.fps:g}", flags, gps)
    console.print(t)
    console.print(f"catalog -> {proj.media_json}")


@app.command("analyze-clips")
def analyze_clips(project: Path, force: bool = False, review: bool = True) -> None:
    """Shots, sharpness, exposure, motion, shake and person boxes for every ingested clip (cached)."""
    from .analysis.clips import analyze_project
    from .project import Project
    from .review import clip_stats, review_sheet

    proj = Project(project)
    with console.status("analyzing clips…") as status:
        analyses = analyze_project(
            proj, force=force, on_progress=lambda m, i, n: status.update(f"analyzed {i}/{n} (last: {m.name})")
        )

    t = Table(title=f"{proj.name}: clip analysis")
    for col in ["clip", "shots", "sharp", "cam motion", "subj motion", "shake", "people"]:
        t.add_column(col, justify="right")
    for m in proj.load_media():
        s = clip_stats(analyses[m.id])
        t.add_row(m.name, f"{s['shots']:.0f}", f"{s['sharp']:.0f}", f"{s['cam']:.3f}", f"{s['subj']:.3f}",
                  f"{s['shake']:.3f}", f"{s['people']:.0f}%")
    console.print(t)
    console.print("motion and shake are in frame-widths per second; sharpness is Laplacian variance at 320 px")
    if review:
        with console.status("drawing review sheet…"):
            out = review_sheet(proj, analyses, proj.review_dir / "clips.jpg")
        console.print(f"review sheet -> {out}")


MUSIC_STYLES = {
    # Descriptions of a style, not of any particular song.
    "electroswing": {
        "caption": (
            "electro swing, vintage 1930s big band swing sampled over a modern house groove, punchy "
            "four-on-the-floor kick, crisp claps and hi-hats, walking upright bass, brass section stabs, "
            "muted trumpet riffs, clarinet lead melody, ragtime piano chops, vinyl crackle, playful, "
            "upbeat, danceable, instrumental"
        ),
        "bpm": 125,
    },
}


@app.command("gen-music")
def gen_music(
    out: Path,
    style: str | None = typer.Option(None, help=f"built-in style: {', '.join(MUSIC_STYLES)}"),
    caption: str | None = typer.Option(None, help="free-text style description (overrides --style)"),
    bpm: int | None = None,
    key: str = "",
    duration: float = 60.0,
    seeds: str = typer.Option("-1", help="comma-separated seeds, one track each (e.g. 1,2,3); -1 = random"),
    name: str | None = None,
    lm: str | None = typer.Option(None, help="enable ACE-Step's planner LM, e.g. acestep-5Hz-lm-0.6B"),
    quantization: str | None = typer.Option(None, help="int8_weight_only cuts model memory ~4x"),
) -> None:
    """Generate instrumental music with ACE-Step 1.5 (MIT; outputs usable commercially). CPU works, slowly."""
    import subprocess

    py = config.REPO_ROOT / "tools" / "ace-step" / ".venv" / "bin" / "python"
    if not py.exists():
        raise typer.BadParameter("ACE-Step isn't installed; run scripts/install-acestep.sh")
    preset = MUSIC_STYLES.get(style or "", {})
    cap = caption or preset.get("caption")
    if not cap:
        raise typer.BadParameter("give --style or --caption")
    bpm = bpm or preset.get("bpm")
    cmd = [str(py), str(config.REPO_ROOT / "scripts" / "acestep_generate.py"), "--caption", cap,
           "--duration", str(duration), "--out", str(out), "--name", name or style or "track",
           "--seeds", *[x.strip() for x in seeds.split(",") if x.strip()]]
    if bpm:
        cmd += ["--bpm", str(bpm)]
    if key:
        cmd += ["--key", key]
    if lm:
        cmd += ["--lm", lm]
    if quantization:
        cmd += ["--quantization", quantization]
    subprocess.run(cmd, check=True)


def _settings(proj, brief: Path | None, bars: int | None, preset: str | None, fmt: str | None):
    """The brief (or defaults), with CLI overrides applied. Shared by plan and shotlist."""
    from types import SimpleNamespace

    from .timeline.brief import Brief

    brief_path = brief or proj.root / "brief.yaml"
    b = Brief.load(brief_path) if brief_path.exists() else Brief(format=fmt or "short")
    if fmt and fmt != b.format:  # an explicit --format also re-picks the default preset for it
        b = b.model_copy(update={"format": fmt, "preset": None})
    preset_name = preset or b.resolved_preset
    highlights = preset_name == "short-highlights"
    return SimpleNamespace(
        brief=b, brief_path=brief_path, has_brief=brief_path.exists(), preset=preset_name,
        bars=bars or b.bars,
        hook=b.hook if brief_path.exists() else ("best" if highlights else "first"),
        closer=b.closer if brief_path.exists() else ("calm" if highlights else "any"),
    )


def _music(proj, song: Path):
    from .analysis.music import MusicAnalysis, analyze_song

    cache = proj.analysis_dir / "music" / f"{song.stem}.json"
    if cache.exists():
        return MusicAnalysis.model_validate_json(cache.read_text())
    with console.status("tracking beats…"):
        music = analyze_song(song)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(music.model_dump_json())
    return music


def _provider(s, provider: str | None, model: str | None):
    from .llm import LLMError, get_provider

    name = provider or s.brief.ai.provider
    mdl = model or (s.brief.ai.model if name == s.brief.ai.provider else None)
    try:
        return get_provider(name, mdl, s.brief.ai.effort if name == s.brief.ai.provider else None)
    except LLMError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc


@app.command("storyboard")
def storyboard_cmd(
    project: Path,
    provider: Annotated[str | None, typer.Option(help="claude | cursor | grok (default: brief ai.provider)")] = None,
    model: Annotated[str | None, typer.Option(help="model override")] = None,
    force: bool = False,
) -> None:
    """Describe every clip in words with the project's AI backend (cached per provider/model)."""
    from .analysis import storyboard
    from .project import Project

    proj = Project(project)
    s = _settings(proj, None, None, None, None)
    llm = _provider(s, provider, model)
    with console.status(f"describing clips with {llm.name} ({llm.model})…") as status:
        cards = storyboard.build(proj, llm, force=force,
                                 on_progress=lambda _m, i, n: status.update(f"described {i}/{n} clips…"))
    t = Table(title=f"{proj.name}: storyboard by {llm.name} ({llm.model})")
    for col in ["id", "clip", "activity", "place", "hook", "appeal", "action", "issues"]:
        t.add_column(col)
    for c in cards:
        d = c.description
        t.add_row(c.id, c.file, d.activity, d.place, str(d.hook_potential), str(d.visual_appeal),
                  str(d.action_level), ", ".join(d.issues)[:40])
    console.print(t)
    console.print(f"cached in {storyboard.cache_dir(proj, llm.name, llm.model)}")


@app.command("shotlist")
def shotlist_cmd(
    project: Path,
    song: Path,
    provider: Annotated[str | None, typer.Option(help="claude | cursor | grok (default: brief ai.provider)")] = None,
    model: Annotated[str | None, typer.Option(help="model override")] = None,
    downbeat_shift: int = typer.Option(0, help="same as vf plan; the grid must match"),
) -> None:
    """Have the AI backend pick and order clips for the slot grid (saves <project>/shotlist.json)."""
    from .analysis import storyboard
    from .project import Project
    from .timeline import shotlist
    from .timeline.planner import plan_grid

    proj = Project(project)
    s = _settings(proj, None, None, None, None)
    music = _music(proj, song)
    b = s.brief
    _b0, slots = plan_grid(music, s.bars, s.preset, b.pacing.hold_beats, min(b.pacing.beats), downbeat_shift)
    llm = _provider(s, provider, model)
    with console.status(f"storyboard ({llm.name})…"):
        cards = storyboard.build(proj, llm)
    with console.status(f"{llm.name} is picking shots for {len(slots)} slots…"):
        result = shotlist.make(b, str(song.resolve()), slots, cards, llm)
    out = proj.root / "shotlist.json"
    out.write_text(result.model_dump_json(indent=1))

    files = {cd.id: cd.file for cd in cards}
    sl = result.shotlist
    t = Table(title=f"shot list by {llm.name} ({llm.model})" + (f": “{sl.title}”" if sl.title else ""))
    for col in ["slot", "beats", "clip", "role", "start", "text", "why"]:
        t.add_column(col)
    for p in sl.picks:
        g = result.grid[p.slot]
        t.add_row(str(p.slot), str(g.beats), files.get(p.clip, p.clip), p.role,
                  "-" if p.start_hint is None else f"{p.start_hint:.1f}s", p.on_screen_text or "", p.reason)
    console.print(t)
    console.print(f"[dim]{sl.notes}[/]")
    for w in result.warnings:
        console.print(f"[yellow]warning:[/] {w}")
    console.print(f"shot list -> {out}  (vf plan follows it while the song and grid match)")


@app.command("plan")
def plan_cmd(
    project: Path,
    song: Path,
    brief: Annotated[Path | None, typer.Option(help="edit brief YAML (default: <project>/brief.yaml if present)")] = None,
    bars: Annotated[int | None, typer.Option(help="edit length in bars (16 bars ≈ 31 s at 125 BPM)")] = None,
    preset: Annotated[str | None, typer.Option(help="short-highlights | story | hype (default by format)")] = None,
    fmt: Annotated[str | None, typer.Option("--format", help="short (1080x1920) | full (1920x1080)")] = None,
    downbeat_shift: int = typer.Option(0, help="shift the cut grid N beats if cuts don't feel like they're on '1'"),
    use_shotlist: bool = typer.Option(True, "--shotlist/--no-shotlist", help="follow <project>/shotlist.json if it matches"),
) -> None:
    """Auto-cut to the brief: pick the song window, lay slots on the beat grid, assign the clips."""
    from .analysis.clips import analyze_project
    from .project import Project
    from .timeline import shotlist
    from .timeline.planner import FORMATS, Follow, plan_grid
    from .timeline.planner import plan as make_plan

    proj = Project(project)
    s = _settings(proj, brief, bars, preset, fmt)
    b = s.brief
    media = proj.load_media()
    analyses = analyze_project(proj)
    music = _music(proj, song)

    follow, source = None, "planner"
    sl_file = shotlist.load(proj.root / "shotlist.json") if use_shotlist else None
    if sl_file is not None:
        _b0, slots = plan_grid(music, s.bars, s.preset, b.pacing.hold_beats, min(b.pacing.beats), downbeat_shift)
        if sl_file.song == str(song.resolve()) and sl_file.fingerprint() == [(x.start_beat, x.beats) for x in slots]:
            follow = {p.slot: Follow(sl_file.clips[p.clip], p.start_hint, p.role, p.reason, p.on_screen_text)
                      for p in sl_file.shotlist.picks}
            source = f"shot list by {sl_file.provider} ({sl_file.model})"
        else:
            console.print("[yellow]shotlist.json was made for a different song or grid; ignoring it[/]")

    tl = make_plan(
        music, str(song.resolve()), media, analyses, FORMATS[b.format], bars=s.bars, preset=s.preset,
        downbeat_shift=downbeat_shift, hook=s.hook, closer=s.closer, hold_beats=b.pacing.hold_beats,
        flurry_beats=min(b.pacing.beats), moment_gap_minutes=b.moment_gap_minutes, follow=follow,
    )
    out = proj.root / "timeline.json"
    out.write_text(tl.model_dump_json(indent=1))

    by_id = {m.id: m for m in media}
    src = f"brief {s.brief_path.name}" if s.has_brief else "defaults"
    t = Table(title=f"{proj.name}: {len(tl.segments)} shots over {s.bars} bars at {music.tempo_bpm} BPM "
                    f"(song {tl.song.start:.1f}s-{tl.song.end:.1f}s) · {s.preset}, hook={s.hook}, "
                    f"closer={s.closer} [{src}] · picks: {source}")
    for col in ["#", "at", "beats", "clip", "in", "framing", "role", "note"]:
        t.add_column(col)
    for (seg, f0, f1) in tl.segment_frames():
        m = by_id[seg.media_id]
        framing = f"{seg.crop.mode} {seg.crop.cx:.2f}" if seg.crop else "-"
        t.add_row(seg.id, f"{f0 / tl.format.fps:.2f}s", f"{(f1 - f0) / tl.format.fps * music.tempo_bpm / 60:.0f}",
                  m.name + (" (slow-mo)" if m.slowmo_factor > 1 else ""), f"{seg.src_in:.1f}s", framing,
                  seg.role or "", (seg.note or "")[:60])
    console.print(t)
    console.print(f"timeline -> {out}")


@app.command("render")
def render_cmd(project: Path, out: Path | None = None, workers: int = 6) -> None:
    """Render timeline.json to an MP4 (segments in parallel, exact frame counts, song mixed in)."""
    from datetime import datetime

    from .project import Project
    from .render.ffmpeg_render import render
    from .timeline.model import Timeline

    proj = Project(project)
    tl = Timeline.model_validate_json((proj.root / "timeline.json").read_text())
    media = {m.id: m for m in proj.load_media()}
    out = out or proj.renders_dir / f"{tl.format.name}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    with console.status("rendering…") as status:
        render(tl, media, out, workers=workers,
               on_progress=lambda d, n: status.update(f"rendered {d}/{n} segments…"))
    console.print(f"render -> {out}")


@app.command("export")
def export_cmd(
    project: Path,
    timeline: Annotated[Path | None, typer.Option(help="timeline JSON (default: <project>/timeline.json)")] = None,
    name: Annotated[str | None, typer.Option(help="sequence/file name")] = None,
    markers: Annotated[str, typer.Option(help="beats | downbeats | none")] = "beats",
    maps: Annotated[list[str] | None, typer.Option(
        "--map", help=r"rewrite a media path prefix for Windows, e.g. /home/tad/x/clips=C:\Videos\clips")] = None,
) -> None:
    """Export the edit for Premiere (FCP7 XML, with framing) and other NLEs (OTIO, with colored beat markers)."""
    from .export import fcp7xml, otio_export
    from .export.common import PathMap
    from .ffmpeg import probe
    from .project import Project
    from .timeline.model import Timeline

    proj = Project(project)
    tl_path = timeline or proj.root / "timeline.json"
    tl = Timeline.model_validate_json(tl_path.read_text())
    media = {m.id: m for m in proj.load_media()}
    rules = []
    for rule in maps or []:
        src, sep, dst = rule.partition("=")
        if not sep:
            raise typer.BadParameter(f"--map needs POSIX=WINDOWS, got {rule!r}")
        rules.append((str(Path(src).expanduser().resolve()), dst))
    paths = PathMap(rules)
    seq_name = name or (tl_path.stem.replace(".timeline", "") if timeline else f"{proj.name}_{tl.format.name}")
    song_duration = float(probe(tl.song.path)["format"]["duration"])

    xml = fcp7xml.write(tl, media, proj.exports_dir / f"{seq_name}.xml", seq_name, paths, song_duration, markers)
    ot = otio_export.write(tl, media, proj.exports_dir / f"{seq_name}.otio", seq_name, paths, song_duration, markers)
    first = media[tl.segments[0].media_id]
    console.print(f"FCP7 XML -> {xml}\nOTIO     -> {ot}")
    console.print(f"media paths look like: {paths.windows(first.path)}")


if __name__ == "__main__":
    app()
