"""Caption files: SRT/VTT sidecars for YouTube (always), and ASS for burning in (when asked)."""

from __future__ import annotations

from pathlib import Path

from .plan import EditPlan
from .spec import Show
from .transcribe import write_srt, write_vtt


def _ass_ts(t: float) -> str:
    t = max(0.0, t)
    cs = round(t * 100)
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def write_ass(show: Show, plan: EditPlan, path: Path, o0: float = 0.0, o1: float | None = None) -> Path:
    """Captions between o0 and o1 on the output clock, shifted so o0 is zero (one file per render chunk)."""
    W, H = plan.width, plan.height
    bold = show.captions.style == "bold"
    size = int(H * (0.058 if bold else 0.046))
    font = Path(show.font("heading" if bold else "body")).stem.split("-")[0]
    weight = -1 if bold else 0
    border = (3, 0, 0) if bold else (1, 3, 1)   # BorderStyle, Outline, Shadow
    back = "&H64000000" if bold else "&H80000000"
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        ("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding"),
        (f"Style: Cap,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,{back},{weight},0,0,0,100,100,0,0,"
        f"{border[0]},{border[1] if not bold else 8},{border[2]},2,{int(W * 0.1)},{int(W * 0.1)},{int(H * 0.06)},1"),
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    end = o1 if o1 is not None else plan.duration
    for c in plan.captions:
        if c.out1 <= o0 or c.out0 >= end:
            continue
        text = c.text.upper() if bold else c.text
        text = text.replace("{", "(").replace("}", ")")
        lines.append(f"Dialogue: 0,{_ass_ts(c.out0 - o0)},{_ass_ts(c.out1 - o0)},Cap,,0,0,0,,{text}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_sidecars(show: Show, plan: EditPlan, out_dir: Path, stem: str) -> list[Path]:
    lines = [(c.out0, c.out1, c.text) for c in plan.captions]
    paths = []
    if "srt" in show.captions.sidecar:
        p = out_dir / f"{stem}.en.srt"
        write_srt(lines, p)
        paths.append(p)
    if "vtt" in show.captions.sidecar:
        p = out_dir / f"{stem}.en.vtt"
        write_vtt(lines, p)
        paths.append(p)
    return paths
