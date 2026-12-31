"""Stills the compositor lays over the ride: title card, lower thirds, text cards, PiP mask and shadows.

Drawn with Pillow at canvas resolution as RGBA PNGs. The show-level pieces (PiP mask, shadows) are
cached in shows/<show>/rendered/ keyed by size, so every episode reuses them.
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .plan import EditPlan, Overlay
from .spec import Episode, Show


def _rgb(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha


def _text_layer(size: tuple[int, int], draws: list[tuple[tuple[int, int], str, ImageFont.FreeTypeFont, tuple]],
                shadow: int = 6) -> Image.Image:
    """Text with a soft drop shadow, so white type reads over bright sky and dark trail alike."""
    base = Image.new("RGBA", size, (0, 0, 0, 0))
    sh = Image.new("RGBA", size, (0, 0, 0, 0))
    d, ds = ImageDraw.Draw(base), ImageDraw.Draw(sh)
    for (x, y), text, font, fill in draws:
        ds.text((x + shadow // 2, y + shadow // 2), text, font=font, fill=(0, 0, 0, 170))
        d.text((x, y), text, font=font, fill=fill)
    sh = sh.filter(ImageFilter.GaussianBlur(shadow))
    return Image.alpha_composite(sh, base)


def _wrap(text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if font.getlength(trial) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    # prefer breaking after a slash ("A / B / C") when a line runs long
    return lines


def title_card(show: Show, lines: list[str], W: int, H: int) -> Image.Image:
    """Bottom-left: show name in bold, episode line(s) under it (the UFTF house look)."""
    head = ImageFont.truetype(str(show.font("heading")), int(H * 0.040))
    body = ImageFont.truetype(str(show.font("body")), int(H * 0.034))
    x, max_w = int(W * 0.022), int(W * 0.50)
    rows: list[tuple[str, ImageFont.FreeTypeFont]] = []
    for i, ln in enumerate(lines):
        font = head if i == 0 else body
        for part in _wrap_slash(ln, font, max_w):
            rows.append((part, font))
    line_h = [int(f.size * 1.22) for _, f in rows]
    y = H - int(H * 0.06) - sum(line_h)
    draws = []
    for (text, font), lh in zip(rows, line_h, strict=True):
        draws.append(((x, y), text, font, _rgb(show.colors["text"])))
        y += lh
    return _text_layer((W, H), draws)


def _wrap_slash(text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    """Wrap, preferring breaks after ' / ' separators (topic lists), then spaces."""
    if font.getlength(text) <= max_w:
        return [text]
    parts = text.split(" / ")
    if len(parts) > 1:
        lines, cur = [], ""
        for p in parts:
            trial = f"{cur} / {p}" if cur else p
            if font.getlength(trial + " /") <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur + " /")
                cur = p
        lines.append(cur)
        if all(font.getlength(ln) <= max_w for ln in lines):
            return lines
    return _wrap(text, font, max_w)


def lower_third(show: Show, name: str, title: str, w: int, h: int) -> Image.Image:
    """Name and role centred under a face window."""
    head = ImageFont.truetype(str(show.font("heading")), int(h * 0.36))
    body = ImageFont.truetype(str(show.font("body")), int(h * 0.22))
    nw, tw = head.getlength(name), body.getlength(title)
    y0 = int(h * 0.12)
    draws = [((int((w - nw) / 2), y0), name, head, _rgb(show.colors["text"]))]
    if title:
        draws.append(((int((w - tw) / 2), y0 + int(head.size * 1.15)), title, body, _rgb(show.colors["accent"])))
    return _text_layer((w, h), draws, shadow=5)


def card(show: Show, lines: list[str], w: int, h: int) -> Image.Image:
    """A text panel for event details, URLs, dates: first line bold, the rest regular, accent bar left."""
    img = Image.new("RGBA", (w, h), _rgb(show.colors.get("card", "#0B1F14"), 225))
    d = ImageDraw.Draw(img)
    bar = max(6, w // 90)
    d.rectangle([0, 0, bar, h], fill=_rgb(show.colors["accent"]))
    pad = int(h * 0.14)
    avail = w - bar - 2 * pad
    sizes = [int(h * 0.20)] + [int(h * 0.14)] * (len(lines) - 1)
    # shrink until every line fits
    while True:
        fonts = [ImageFont.truetype(str(show.font("heading" if i == 0 else "body")), s) for i, s in enumerate(sizes)]
        if all(f.getlength(t) <= avail for f, t in zip(fonts, lines, strict=True)) or sizes[0] < 12:
            break
        sizes = [int(s * 0.92) for s in sizes]
    total = sum(int(f.size * 1.3) for f in fonts)
    y = (h - total) // 2
    for i, (f, t) in enumerate(zip(fonts, lines, strict=True)):
        d.text((bar + pad, y), t, font=f, fill=_rgb(show.colors["text"] if i == 0 else "#E6E6E6"))
        y += int(f.size * 1.3)
    return img


def pip_mask(w: int, h: int, rough: bool, seed: int = 7) -> Image.Image:
    """White = visible. Rough edges imitate Premiere's Roughen Edges on the face window."""
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    if not rough:
        d.rectangle([0, 0, w - 1, h - 1], fill=255)
        return m
    rnd = random.Random(seed)
    amp = max(3, int(min(w, h) * 0.012))
    pts = []
    step = max(4, w // 140)
    for x in range(0, w + 1, step):
        pts.append((x, amp + rnd.randint(-amp, amp)))
    for y in range(0, h + 1, step):
        pts.append((w - amp + rnd.randint(-amp, amp), y))
    for x in range(w, -1, -step):
        pts.append((x, h - amp + rnd.randint(-amp, amp)))
    for y in range(h, -1, -step):
        pts.append((amp + rnd.randint(-amp, amp), y))
    d.polygon(pts, fill=255)
    return m.filter(ImageFilter.GaussianBlur(1.2))


def shadow(w: int, h: int, blur: int = 18, opacity: int = 150) -> tuple[Image.Image, int]:
    """A soft dark rectangle, larger than the window by `pad` on each side."""
    pad = blur * 2
    img = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(img).rectangle([pad, pad, pad + w, pad + h], fill=(0, 0, 0, opacity))
    return img.filter(ImageFilter.GaussianBlur(blur)), pad


def kit_asset(show: Show, name: str, make) -> Path:
    d = show.root / "rendered"
    d.mkdir(exist_ok=True)
    p = d / name
    if not p.is_file():
        make().save(p)
    return p


def render_all(ep: Episode, plan: EditPlan) -> dict[str, str]:
    """Write every PNG the plan refers to. Returns overlay id -> PNG path (plus pip/shadow assets)."""
    show, W, H = ep.show, plan.width, plan.height
    gfx = ep.work / "gfx"
    gfx.mkdir(exist_ok=True)
    out: dict[str, str] = {}
    for o in plan.overlays:
        p = ep.work / o.src if o.src.startswith("gfx/") else None
        if o.kind == "title":
            # the episode title card and title-style cards: drawn full-canvas, stored cropped to the
            # text so the compositor moves a small picture instead of a 2560x1440 one every frame
            img = title_card(show, o.lines, W, H)
            x0, y0, x1, y1 = img.getbbox() or (0, 0, 2, 2)
            x0, y0 = x0 // 2 * 2, y0 // 2 * 2
            img.crop((x0, y0, x0 + (x1 - x0 + 1) // 2 * 2, y0 + (y1 - y0 + 1) // 2 * 2)).save(p)
            out[f"{o.id}.xy"] = f"{x0},{y0}"
        elif o.kind in ("image", "logo"):
            # stills scaled once here rather than per frame in ffmpeg
            p = gfx / f"{o.id}.png"
            with Image.open(o.src) as im:
                im.convert("RGBA").resize((o.w, o.h), Image.Resampling.LANCZOS).save(p)
        elif o.kind == "lower_third":
            lower_third(show, o.lines[0], o.lines[1] if len(o.lines) > 1 else "", o.w, o.h).save(p)
        elif o.kind == "card":
            card(show, o.lines, o.w, o.h).save(p)
        if p is not None:
            out[o.id] = str(p)
        if o.shadow and o.kind in ("image", "video", "card"):
            img, pad = shadow(o.w, o.h)
            sp = gfx / f"{o.id}.shadow.png"
            img.save(sp)
            out[f"{o.id}.shadow"] = str(sp)
            out[f"{o.id}.shadow_pad"] = str(pad)
    for i, (_x, _y, w, h) in enumerate(plan.pip_rects):
        rough = show.pip.edge == "rough"
        out[f"pip{i}.mask"] = str(kit_asset(show, f"pip-mask-{w}x{h}-{'rough' if rough else 'clean'}.png",
                                            lambda w=w, h=h, r=rough, k=i: pip_mask(w, h, r, seed=11 + k)))
        if show.pip.shadow:
            img, pad = shadow(w, h)
            sp = kit_asset(show, f"pip-shadow-{w}x{h}.png", lambda img=img: img)
            out[f"pip{i}.shadow"] = str(sp)
            out[f"pip{i}.shadow_pad"] = str(pad)
    return out


def preview(ep: Episode, plan: EditPlan, gfx: dict[str, str], at: float, bg: Image.Image | None = None) -> Image.Image:
    """Cheap still of the layout at one moment (no video decode unless bg is given): for `vf job check`."""
    W, H = plan.width, plan.height
    canvas = (bg or Image.new("RGB", (W, H), (40, 70, 45))).convert("RGBA").resize((W, H))
    for i, (x, y, w, h) in enumerate(plan.pip_rects):
        face = Image.new("RGBA", (w, h), (90, 90, 110, 255))
        mask = Image.open(gfx[f"pip{i}.mask"]).convert("L")
        canvas.paste(face, (x, y), mask)
    for o in plan.overlays:
        if not (o.out0 <= at < o.out1):
            continue
        if o.id in gfx:
            im = Image.open(gfx[o.id]).convert("RGBA")
        elif o.kind in ("image", "logo"):
            im = Image.open(o.src).convert("RGBA").resize((o.w, o.h))
        else:
            im = Image.new("RGBA", (o.w, o.h), (200, 200, 200, 255))
        canvas.alpha_composite(im, (o.x, o.y) if im.size != (W, H) else (0, 0))
    return canvas.convert("RGB")


def describe(o: Overlay) -> str:
    return f"{o.kind:12} {o.out0:7.1f}-{o.out1:7.1f}s  {o.label}"
