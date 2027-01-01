"""`vf job ...` and `vf show ...`: episode jobs (talking-head rides and the like) without an editor."""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console
from rich.table import Table

from .spec import JOB_TEMPLATE, load_episode, vf_home

job_app = typer.Typer(no_args_is_help=True, help="Episode jobs: drop footage, describe it, render overnight")
show_app = typer.Typer(no_args_is_help=True, help="Shows: brand kit and defaults shared by every episode")
console = Console()

Jobs = Annotated[int, typer.Option(help="render chunks at once (0 = cores/6)")]
Threads = Annotated[int, typer.Option(help="threads per ffmpeg / whisper (0 = auto)")]
Nice = Annotated[int, typer.Option(help="CPU priority: 0 normal, 10 polite, 19 idle-only (also idle IO)")]


def _job_dirs() -> list[Path]:
    root = vf_home() / "jobs"
    return sorted(p for p in root.iterdir() if (p / "job.yaml").is_file()) if root.is_dir() else []


@job_app.command("new")
def job_new(
    name: str, show: str = "update-from-the-forest", episode: str = "", title: str = "",
    fetch: Annotated[str, typer.Option(help="rclone remote:path of the footage, e.g. "
                                             "'onedrive:_video/2026-12-30 Update from the Forest/sources'")] = "",
) -> None:
    """Make jobs/<name>/ with sources/, grabs/ and a job.yaml to fill in."""
    d = vf_home() / "jobs" / name
    if (d / "job.yaml").exists():
        raise typer.BadParameter(f"{d}/job.yaml already exists")
    (d / "sources").mkdir(parents=True, exist_ok=True)
    (d / "grabs").mkdir(exist_ok=True)
    text = JOB_TEMPLATE.format(show=show, episode=episode or "null", title=title, date=date.today().isoformat())
    if fetch:
        text = text.replace("pace: natural", f'fetch:\n  sources: "{fetch}"\n\npace: natural', 1)
    (d / "job.yaml").write_text(text)
    console.print(f"[green]created[/] {d}\n  1. copy camera files + the lav recording into sources/\n"
                  f"  2. vf job transcript {name}   (then read out/transcript.md to place grabs)\n"
                  f"  3. fill in job.yaml, run vf job check {name}, set status: ready\n"
                  f"  4. vf job run {name}   (or let the queue / a remote host take it)")


def _runner(job: str, jobs: int, threads: int, nice: int, hwaccel: str = "none"):
    from .job import Runner, nice_self

    nice_self(nice)
    return Runner(job, jobs=jobs, threads=threads, hwaccel=hwaccel, echo=console.print)


@job_app.command("transcript")
def job_transcript(job: str, threads: Threads = 0, nice: Nice = 0) -> None:
    """Discover, sync and transcribe only: produces out/transcript.md for placing grabs."""
    r = _runner(job, 0, threads, nice)
    r.run(until="transcribe")
    console.print(f"[green]transcript:[/] {r.ep.out / 'transcript.md'}")


@job_app.command("run")
def job_run(
    job: str,
    until: Annotated[str, typer.Option(help="stop after this stage")] = "deliver",
    force: Annotated[str, typer.Option(help="comma list of stages to redo, or 'all'")] = "",
    jobs: Jobs = 0, threads: Threads = 0, nice: Nice = 0,
    hwaccel: Annotated[str, typer.Option(help="none | vaapi (AMD/Intel GPU decode)")] = "none",
) -> None:
    """Run (or resume) every stage of a job."""
    r = _runner(job, jobs, threads, nice, hwaccel)
    r.run(until=until, force=[s for s in force.split(",") if s])


@job_app.command("place")
def job_place(
    job: str,
    pin: Annotated[bool, typer.Option(help="write the AI's picks into job.yaml as fixed `at:` times")] = False,
    dry_run: Annotated[bool, typer.Option(help="with --pin: show what would change, write nothing")] = False,
    force: Annotated[bool, typer.Option(help="ask the AI again about every cut-in, ignoring earlier picks")] = False,
    threads: Threads = 0,
) -> None:
    """Run through the plan and show where every cut-in landed and why; --pin accepts them."""
    from rich.table import Table

    r = _runner(job, 0, threads, 0)
    r.run(until="plan", force=["place"] if force else None)
    t = Table("#", "cut-in", "on screen", "master", "placed by", "why")
    for row in r.placements():
        on = (f"{row['out0'] // 60:.0f}:{row['out0'] % 60:04.1f}-{row['out1'] // 60:.0f}:{row['out1'] % 60:04.1f}"
              if row["out0"] is not None else "[red]not placed[/]")
        master = f"{row['master'] // 60:.0f}:{row['master'] % 60:04.1f}" if row["master"] is not None else ""
        by = row["source"] + (f" ({row['mode'].replace('_', ' ')})" if row["mode"] else "")
        t.add_row(str(row["index"]), row["label"][:40], on, master, by, row["reason"][:70])
    console.print(t)
    if pin or dry_run:
        changes = r.pin(dry_run=dry_run)
        verb = "would write" if dry_run else "wrote"
        for ch in changes:
            console.print(f"  {verb} {ch}")
        if not changes:
            console.print("  nothing to pin: every cut-in already has `at:`")
        elif not dry_run:
            console.print(f"[green]pinned:[/] {r.ep.dir / 'job.yaml'} (previous version: job.yaml.bak)")


@job_app.command("package")
def job_package(job: str, force: bool = False) -> None:
    """Write out/youtube.md (titles, description, chapters, tags) from the plan: no render needed.

    Run `vf job run <job> --until plan` first. The final render's deliver step reuses this result."""
    from .job import Runner

    r = Runner(job, echo=console.print)
    r.package(force=force)
    console.print(f"[green]packaging:[/] {r.ep.out / 'youtube.md'}")


@job_app.command("check")
def job_check(job: str) -> None:
    """Validate a job before letting it run overnight: files, kit, phrases, layout previews."""
    from .anchors import AnchorError, resolve
    from .transcribe import Transcript

    ep = load_episode(job)
    problems, notes = [], []
    srcs = [p for p in ep.sources_dir.iterdir() if p.is_file()] if ep.sources_dir.is_dir() else []
    if not srcs:
        problems.append(f"sources/ is empty ({ep.sources_dir})")
    show = ep.show
    for label, rel in [("intro", show.intro.file if show.intro else None),
                       ("logo bug", show.logo_bug.file if show.logo_bug else None),
                       ("music bed", show.music.file)]:
        if rel and not show.path(rel).is_file():
            problems.append(f"show {label} missing: {show.path(rel)}")
    for role in ("heading", "body"):
        try:
            show.font(role)
        except FileNotFoundError as e:
            problems.append(str(e))
    for h in ep.job.hosts:
        if h not in show.people:
            notes.append(f"host {h!r} is not in show.yaml people; the lower third will show the key as the name")
    for i, ins in enumerate(ep.job.inserts):
        if ins.file and not ep.resolve(ins.file).is_file():
            problems.append(f"inserts[{i}]: file not found: {ins.file}")
        if not ins.file and not ins.card:
            problems.append(f"inserts[{i}]: needs `file:` or `card:`")
    tpath = ep.work / "transcript.json"
    if tpath.is_file():
        words = Transcript.load(tpath).words
        prev = 0.0
        for i, ins in enumerate(ep.job.inserts):
            for field in ("at", "until"):
                try:
                    t = resolve(getattr(ins, field), words, after=prev, what=f"inserts[{i}].{field}")
                    if t is not None and field == "at":
                        prev = t
                except AnchorError as e:
                    problems.append(str(e))
    else:
        notes.append("no transcript yet: phrases in `at:` are checked once `vf job transcript` has run")
    if ep.job.status != "ready":
        notes.append("status is draft: the queue will skip it until you set status: ready")
    from .ai import needs_prep, provider_for

    want_title, unplaced = needs_prep(ep)
    llm, why = provider_for(ep)
    if llm is None:
        what = "titles, descriptions and chapters come from the template"
        if want_title or unplaced:
            what += "; " + " and ".join(([f"{len(unplaced)} cut-ins fall back to `about:` text matching"]
                                         if unplaced else []) + (["the title card has no episode title"]
                                                                  if want_title else []))
        notes.append(f"AI off ({why}): {what}")
    else:
        notes.append(f"AI: {llm.name} ({llm.model}) writes the packaging"
                     + (" and the on-screen title" if want_title else "")
                     + (f" and places {len(unplaced)} cut-ins" if unplaced else ""))
        if not (ep.show.root / "examples.yaml").is_file():
            notes.append("no shows/<show>/examples.yaml: run `vf show examples <show> --playlist <url>` "
                         "so the AI writes in the show's voice")
    for n in notes:
        console.print(f"[yellow]note[/] {n}")
    for p in problems:
        console.print(f"[red]problem[/] {p}")
    if problems:
        raise typer.Exit(1)
    console.print(f"[green]ok[/] {ep.slug} looks runnable")


@job_app.command("status")
def job_status(job: Annotated[str, typer.Argument()] = "") -> None:
    """Stage-by-stage state of one job, or a table of all jobs under $VF_HOME/jobs."""
    from .job import STAGES

    dirs = [load_episode(job).dir] if job else _job_dirs()
    t = Table("job", "status", *[s[:5] for s in STAGES], "output")
    for d in dirs:
        st = json.loads((d / "work" / "state.json").read_text()) if (d / "work" / "state.json").is_file() else {}
        status = (yaml.safe_load((d / "job.yaml").read_text()) or {}).get("status", "draft")
        running = (d / "work" / ".lock").is_file()
        out = d / "out" / f"{d.name}.mp4"
        t.add_row(d.name, "[cyan]running[/]" if running else status,
                  *[("[green]✓[/]" if s in st else "·") for s in STAGES],
                  str(out) if out.is_file() else "")
    console.print(t)


@job_app.command("queue")
def job_queue(
    watch: Annotated[int, typer.Option(help="keep polling every N minutes (0 = one pass)")] = 0,
    jobs: Jobs = 0, threads: Threads = 0, nice: Nice = 10,
    hwaccel: str = "none",
) -> None:
    """Run every job marked `status: ready` that has not delivered yet, oldest first. For cron/systemd.

    Draft jobs with footage (or a fetch:) get as far as the transcript, so out/transcript.md is waiting
    for you to place grabs; they render once you set status: ready."""
    from .job import JobError, Runner, nice_self

    nice_self(nice)
    while True:
        for d in _job_dirs():
            data = yaml.safe_load((d / "job.yaml").read_text()) or {}
            if (d / "work" / ".lock").is_file():
                continue
            st = d / "work" / "state.json"
            if data.get("status") != "ready":
                has_media = any((d / "sources").glob("*")) or (data.get("fetch") or {}).get("sources")
                done = st.is_file() and "transcribe" in json.loads(st.read_text())
                if has_media and not done:
                    console.print(f"[bold]queue:[/] {d.name} (draft: transcript only)")
                    try:
                        Runner(d, jobs=jobs, threads=threads, echo=console.print).run(until="transcribe")
                    except Exception as e:  # noqa: BLE001
                        console.print(f"[red]queue: {d.name} failed:[/] {e}")
                continue
            delivered = st.is_file() and "deliver" in json.loads(st.read_text())
            if delivered and (d / "job.yaml").stat().st_mtime < st.stat().st_mtime:
                continue   # delivered, and job.yaml has not changed since
            console.print(f"[bold]queue:[/] {d.name}")
            try:
                Runner(d, jobs=jobs, threads=threads, hwaccel=hwaccel, echo=console.print).run()
            except (JobError, Exception) as e:  # noqa: BLE001  (one bad job must not stop the queue)
                console.print(f"[red]queue: {d.name} failed:[/] {e}")
        if not watch:
            break
        time.sleep(watch * 60)


@job_app.command("push")
def job_push(job: str, host: str, run: bool = True, with_work: bool = False,
             until: Annotated[str, typer.Option(help="stop the remote run after this stage")] = "deliver") -> None:
    """Copy a job (and its show) to another machine over SSH, and start it there in the background."""
    from .remote import push

    push(load_episode(job), host, run=run, with_work=with_work, until=until, log=console.print)


@job_app.command("pull")
def job_pull(job: str, host: str) -> None:
    """Fetch a remote job's out/ folder back here."""
    from .remote import pull

    pull(load_episode(job), host, log=console.print)


@job_app.command("remote")
def job_remote(job: str, host: str, lines: int = 20) -> None:
    """Show a remote job's status and the tail of its log."""
    from .remote import status

    status(load_episode(job), host, lines=lines, log=console.print)


SHOW_TEMPLATE = """\
name: {name}
channel: ""
people:
  host: {{name: Your Name, title: Your Title}}
canvas: {{width: 2560, height: 1440, fps: 30}}
intro: null          # {{file: kit/intro.mp4, src_in: 0, src_out: 5.8, sfx: [{{file: kit/sfx/hit.mp3, at: 0}}]}}
logo_bug: null       # {{file: kit/logo-bug.png, corner: top-left, width: 0.045}}
music: {{file: null}}  # kit/music/bed.mp3
glossary: []
ai: {{provider: null}}  # cursor | claude | grok
"""


@show_app.command("new")
def show_new(name: str, title: str = "") -> None:
    """Make shows/<name>/ with kit/ and a show.yaml to fill in."""
    d = vf_home() / "shows" / name
    (d / "kit").mkdir(parents=True, exist_ok=True)
    if not (d / "show.yaml").exists():
        (d / "show.yaml").write_text(SHOW_TEMPLATE.format(name=title or name.replace("-", " ").title()))
    console.print(f"[green]show:[/] {d}")


@show_app.command("list")
def show_list() -> None:
    root = vf_home() / "shows"
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if (d / "show.yaml").is_file():
            console.print(f"{d.name}\t{d}")


@show_app.command("examples")
def show_examples(
    show: str,
    playlist: Annotated[str, typer.Option(help="YouTube playlist (or channel) URL of past episodes")],
    limit: int = 30,
) -> None:
    """Learn the show's voice: past titles, descriptions and chapters -> shows/<show>/examples.yaml."""
    from .ai import fetch_examples
    from .spec import load_show

    s = load_show(show)
    fetch_examples(playlist, s.root / "examples.yaml", limit=limit, log=console.print)


class _Ping(__import__("pydantic").BaseModel):
    reply: str
    words: int


@show_app.command("ai-check")
def show_ai_check(show: str = "update-from-the-forest", provider: str = "", model: str = "") -> None:
    """One tiny structured call with the show's AI settings: proves the key, model and SDK all work."""
    from ..llm import LLMError, get_provider
    from .spec import load_show

    s = load_show(show)
    name = provider or s.ai.provider
    if not name:
        console.print("[red]no AI provider[/]: set `ai: {provider: cursor}` in show.yaml (or pass --provider)")
        raise typer.Exit(1)
    try:
        llm = get_provider(name, model or s.ai.model, s.ai.effort)
    except LLMError as e:
        console.print(f"[red]{name}: {e}[/]")
        raise typer.Exit(1) from e
    t0 = time.time()
    try:
        r = llm.structured("Answer briefly.", "Say hello to a mountain biker in five words or fewer, "
                           "and count the words.", _Ping, effort="low")
    except Exception as e:
        console.print(f"[red]{llm.name} ({llm.model}) call failed:[/] {e}")
        raise typer.Exit(1) from e
    console.print(f"[green]ok[/] {llm.name} ({llm.model}) answered in {time.time() - t0:.1f}s: "
                  f"{r.reply!r} ({r.words} words)")
