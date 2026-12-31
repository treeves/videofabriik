"""A project is a folder under work/: source clips, the media catalog, proxies, analysis and renders."""

from __future__ import annotations

import json
from pathlib import Path

from .timeline.model import MediaRef


class Project:
    def __init__(self, root: str | Path, clips: str | Path | None = None):
        self.root = Path(root).resolve()
        if clips:
            self.clips_dir = Path(clips).resolve()
        elif (self.root / "clips").is_dir():
            self.clips_dir = self.root / "clips"
        else:
            self.clips_dir = self.root

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def media_json(self) -> Path:
        return self.root / "media.json"

    @property
    def proxies_dir(self) -> Path:
        return self._dir("proxies")

    @property
    def analysis_dir(self) -> Path:
        return self._dir("analysis")

    @property
    def review_dir(self) -> Path:
        return self._dir("review")

    @property
    def renders_dir(self) -> Path:
        return self._dir("renders")

    @property
    def exports_dir(self) -> Path:
        return self._dir("exports")

    def clip_analysis_path(self, media_id: str) -> Path:
        d = self.analysis_dir / "clips"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{media_id}.json"

    def load_media(self) -> list[MediaRef]:
        if not self.media_json.exists():
            return []
        data = json.loads(self.media_json.read_text())
        media = [MediaRef.model_validate(m) for m in data["media"]]
        for m in media:
            m.path = self._abs(m.path)
            m.proxy = self._abs(m.proxy) if m.proxy else None
        return media

    def save_media(self, media: list[MediaRef]) -> None:
        """Paths inside the project are stored relative to it, so a project folder can be moved or
        rsynced to another machine. Clips elsewhere (e.g. /mnt/c/...) stay absolute."""
        rows = []
        for m in media:
            d = m.model_dump(mode="json")
            d["path"] = self._rel(m.path)
            d["proxy"] = self._rel(m.proxy) if m.proxy else None
            rows.append(d)
        self.media_json.write_text(json.dumps({"version": 1, "media": rows}, indent=1))

    def _rel(self, p: str) -> str:
        path = Path(p)
        return str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)

    def _abs(self, p: str) -> str:
        path = Path(p)
        return str(path if path.is_absolute() else self.root / path)

    def _dir(self, name: str) -> Path:
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        return d
