"""Run jobs on another box (baymax, megamule) over SSH: rsync the job and its show, start the run
detached, check on it, pull the deliverables back.

~/.config/videofabriik/hosts.yaml (all keys optional; the host name is the SSH target by default):

    baymax:
      ssh: baymax                       # anything `ssh` accepts (tailnet name, user@host)
      repo: ~/git/treeves/videofabriik  # a checkout with scripts/bootstrap.sh run once
      home: ~/videofabriik-jobs         # VF_HOME there
      nice: 10                          # 19 = only idle CPU (a box that has other work)
      jobs: 3                           # chunk renders at once
      threads: 8
      hwaccel: none                     # vaapi on an AMD/Intel GPU box
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import yaml
from pydantic import BaseModel

from .spec import Episode


class Host(BaseModel):
    name: str
    ssh: str
    repo: str = "~/git/treeves/videofabriik"
    home: str = "~/videofabriik-jobs"
    nice: int = 10
    jobs: int = 0
    threads: int = 0
    hwaccel: str = "none"


def host_cfg(name: str) -> Host:
    path = Path.home() / ".config" / "videofabriik" / "hosts.yaml"
    data = (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}
    cfg = data.get(name, {})
    return Host(name=name, ssh=cfg.get("ssh", name), **{k: v for k, v in cfg.items() if k != "ssh"})


def _ssh(h: Host, cmd: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", h.ssh, cmd],
                          check=check, capture_output=capture, text=True)


def _rsync(src: str, dst: str, excludes: list[str], log) -> None:
    cmd = ["rsync", "-a", "--partial", "--info=progress2,stats1", "--mkpath"]
    for e in excludes:
        cmd += ["--exclude", e]
    cmd += [src, dst]
    log(f"[dim]$ {' '.join(shlex.quote(c) for c in cmd)}[/]")
    subprocess.run(cmd, check=True)


def _remote_path(h: Host, *parts: str) -> str:
    home = h.home if not h.home.startswith("~/") else h.home[2:]   # rsync/ssh resolve relative to $HOME
    return "/".join([home.rstrip("/"), *parts])


def push(ep: Episode, host: str, run: bool = True, with_work: bool = False, until: str = "deliver",
         log=print) -> None:
    h = host_cfg(host)
    _ssh(h, f"mkdir -p {shlex.quote(_remote_path(h, 'jobs'))} {shlex.quote(_remote_path(h, 'shows'))}")
    show_dir = ep.show.root
    _rsync(f"{show_dir}/", f"{h.ssh}:{_remote_path(h, 'shows', show_dir.name)}/", ["rendered/"], log)
    excl = [] if with_work else ["work/", "out/"]
    if ep.job.fetch.sources:   # the remote pulls its own footage (fetch stage); don't ship it from here
        excl.append("sources/")
        log(f"[dim]sources/ not copied: {host} fetches them from {ep.job.fetch.sources}[/]")
    if ep.job.fetch.grabs:
        excl.append("grabs/")
    _rsync(f"{ep.dir}/", f"{h.ssh}:{_remote_path(h, 'jobs', ep.slug)}/", excl, log)
    if run:
        start(ep, host, until=until, log=log)


def start(ep: Episode, host: str, until: str = "deliver", log=print) -> None:
    h = host_cfg(host)
    args = (f"job run {shlex.quote(ep.slug)} --until {until} --nice {h.nice} --jobs {h.jobs} "
            f"--threads {h.threads} --hwaccel {h.hwaccel}")
    home = h.home
    inner = (f"cd {h.repo} && export VF_HOME={home} PATH=$HOME/.local/bin:$PATH && "
             f"(git pull --ff-only -q || true) && uv sync -q --all-extras && uv run vf {args}")
    unit = f"vf-{ep.slug}"[:60]
    cmd = (f"if command -v systemd-run >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then "
           f"systemd-run --user --collect --unit={shlex.quote(unit)} -p Nice={h.nice} "
           f"bash -lc {shlex.quote(inner)}; "
           f"else nohup bash -lc {shlex.quote(inner)} > /dev/null 2>&1 & fi")
    _ssh(h, cmd)
    log(f"[green]started[/] {ep.slug} on {host} (unit {unit}); follow with: vf job remote {ep.slug} {host}")


def status(ep: Episode, host: str, lines: int = 20, log=print) -> None:
    h = host_cfg(host)
    out = _remote_path(h, "jobs", ep.slug, "out", "log.txt")
    lock = _remote_path(h, "jobs", ep.slug, "work", ".lock")
    r = _ssh(h, f"test -f {shlex.quote(lock)} && echo RUNNING || echo idle; tail -n {lines} {shlex.quote(out)} "
                f"2>/dev/null", check=False, capture=True)
    log(r.stdout or r.stderr)


def pull(ep: Episode, host: str, log=print) -> None:
    h = host_cfg(host)
    _rsync(f"{h.ssh}:{_remote_path(h, 'jobs', ep.slug, 'out')}/", f"{ep.dir}/out/", [], log)
