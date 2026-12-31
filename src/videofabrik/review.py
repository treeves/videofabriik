"""Visual QA: one row per clip, with person boxes and the 9:16 crop window drawn on sampled frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .analysis.clips import PERSON_FPS, ClipAnalysis, decode
from .analysis.reframe import crop_path, crop_width
from .project import Project

TH = 180  # thumb height
TW = 320  # thumb slot width


def _thumb_frames(proxy: str, w: int) -> np.ndarray:
    return decode(proxy, PERSON_FPS, w, TH, rgb=True)


def clip_stats(a: ClipAnalysis) -> dict[str, float]:
    return {
        "sharp": float(np.median(a.sharpness)),
        "cam": float(np.median(a.cam_motion)),
        "subj": float(np.median(a.subj_motion)),
        "shake": float(np.median(a.shake)),
        "people": 100.0 * float(np.mean([bool(p.boxes) for p in a.persons])) if a.persons else 0.0,
        "shots": float(len(a.shots)),
    }


def review_sheet(project: Project, analyses: dict[str, ClipAnalysis], out: Path, thumbs: int = 6,
                 aspect: float = 9 / 16) -> Path:
    rows = []
    for m in project.load_media():
        a = analyses[m.id]
        w = int(round(TH * m.width / m.height / 2) * 2)
        frames = _thumb_frames(m.proxy, w)
        n = min(len(frames), len(a.persons))
        if n == 0:
            continue
        path = crop_path(a, m, aspect)
        cw = crop_width(m, aspect)
        row = np.zeros((TH, TW * thumbs, 3), np.uint8)
        for slot, k in enumerate(np.linspace(0, n - 1, thumbs).round().astype(int)):
            img = cv2.cvtColor(frames[k], cv2.COLOR_RGB2BGR)
            x0 = round((path[k] - cw / 2) * w)
            x1 = round((path[k] + cw / 2) * w)
            dim = (img * 0.35).astype(np.uint8)
            dim[:, x0:x1] = img[:, x0:x1]
            img = dim
            cv2.rectangle(img, (x0, 0), (x1 - 1, TH - 1), (255, 255, 255), 1)
            for b in a.persons[k].boxes:
                p0 = (int(b[0] * w), int(b[1] * TH))
                p1 = (int(b[2] * w), int(b[3] * TH))
                cv2.rectangle(img, p0, p1, (0, 220, 0), 1)
            cv2.putText(img, f"{a.persons[k].t:.1f}s", (4, TH - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1, cv2.LINE_AA)
            off = slot * TW + (TW - w) // 2
            row[:, off : off + w] = img[:, : min(w, TW)]
        s = clip_stats(a)
        flags = f" slowmo x{m.slowmo_factor:g}" if m.slowmo_factor > 1 else ""
        label = f"{m.name}  {m.duration:.1f}s{flags}  ppl {s['people']:.0f}%  shake {s['shake']:.3f}"
        cv2.rectangle(row, (0, 0), (len(label) * 7 + 8, 16), (0, 0, 0), -1)
        cv2.putText(row, label, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    sheet = np.vstack(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out
