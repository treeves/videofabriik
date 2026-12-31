"""Locations of binaries and working dirs, plus WSL <-> Windows path mapping."""

from __future__ import annotations

import os
import shutil
from functools import cache
from pathlib import Path, PurePosixPath, PureWindowsPath

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_env() -> None:
    """Read <repo>/.env (gitignored) for keys like CURSOR_API_KEY; real environment variables win."""
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env", override=False)


@cache
def ffmpeg_bin() -> str:
    return _resolve_tool("ffmpeg")


@cache
def ffprobe_bin() -> str:
    return _resolve_tool("ffprobe")


def _resolve_tool(name: str) -> str:
    """VF_FFMPEG / VF_FFPROBE env, then the vendored static build, then PATH.

    The system ffmpeg on Fedora is ffmpeg-free (no libx264), so the vendored build wins over PATH.
    """
    env = os.environ.get(f"VF_{name.upper()}")
    if env:
        return env
    vendored = REPO_ROOT / "tools" / "ffmpeg" / "bin" / name
    if vendored.is_file():
        return str(vendored)
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"{name} not found; run scripts/bootstrap.sh")
    return found


def work_dir() -> Path:
    """Root for caches, proxies, analysis and renders. Keep it on the WSL ext4 disk, not /mnt/c (9P is slow)."""
    d = Path(os.environ.get("VF_WORK", REPO_ROOT / "work"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def to_windows_path(posix_path: str | Path) -> str:
    """Map a path as seen from WSL to one Premiere on Windows can open.

    /mnt/c/Users/x/clip.mp4      -> C:\\Users\\x\\clip.mp4
    /home/tad/work/clip.mp4       -> \\\\wsl.localhost\\<distro>\\home\\tad\\work\\clip.mp4
    """
    p = PurePosixPath(Path(posix_path).resolve())
    parts = p.parts
    if len(parts) >= 3 and parts[1] == "mnt" and len(parts[2]) == 1:
        drive = parts[2].upper() + ":\\"
        return str(PureWindowsPath(drive, *parts[3:]))
    distro = os.environ.get("WSL_DISTRO_NAME", "Fedora")
    return "\\\\wsl.localhost\\" + distro + "\\" + "\\".join(parts[1:])
