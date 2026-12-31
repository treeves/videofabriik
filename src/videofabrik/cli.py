"""`vf` command line. Each stage reads/writes JSON in the work dir so stages can be rerun independently."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import config

app = typer.Typer(no_args_is_help=True, add_completion=False, help="videofabrik: beat-synced montages")
console = Console()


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
    from .analysis.cuts import detect_transitions, study
    from .analysis.music import analyze_song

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


if __name__ == "__main__":
    app()
