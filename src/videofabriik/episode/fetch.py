"""Pull a job's footage from cloud storage with rclone (OneDrive, Google Drive, S3, SFTP, ...).

One-time per box: `rclone config` (or `rclone authorize onedrive` on a machine with a browser and paste
the token), naming the remote e.g. `onedrive`. Then job.yaml can say where the footage lives and the
job copies it down itself; reruns only transfer what changed.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path


def rclone_bin() -> str:
    for cand in (shutil.which("rclone"), str(Path.home() / ".local" / "bin" / "rclone")):
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError("rclone not found: install it (https://rclone.org/install/) and run `rclone config`")


def rclone_copy(remote: str, dest: Path, include: list[str] | None = None, log=print) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [rclone_bin(), "copy", remote, str(dest), "--transfers", "4", "--multi-thread-streams", "8",
           "--stats", "30s", "--stats-one-line", "-v"]
    for pat in include or []:
        cmd += ["--include", pat]
    log(f"   rclone copy {remote!r} -> {dest}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:  # type: ignore[union-attr]
        line = line.strip()
        if "Transferred:" in line or "ERROR" in line or "Copied" in line:
            log(f"   {line[-160:]}")
    if proc.wait() != 0:
        raise RuntimeError(f"rclone copy failed for {remote} (exit {proc.returncode})")
    files = sorted(p.name for p in dest.iterdir() if p.is_file())
    size = sum(p.stat().st_size for p in dest.iterdir() if p.is_file())
    log(f"   {len(files)} files, {size / 1e9:.2f} GB in {dest.name}/ after {time.time() - t0:.0f}s")
    return {"files": files, "bytes": size}
