"""FCP7 XML (xmeml v4) export, the interchange Premiere Pro has imported reliably for years.

Carries what a finishing editor needs from our edit:
- the sequence at the output size and frame rate (1080x1920 for Shorts, 1920x1080 for full songs)
- one clipitem per segment, with source in/out and Basic Motion (scale + center) reproducing the
  renderer's framing
- the song window on A1
- beat markers on the sequence ("Bar N" on downbeats), plus a marker on any "fit" shot, since the
  blurred fill behind it isn't carried

Not carried: the blurred fill, loudness normalization and fades (all quick to redo in Premiere).
"""

from __future__ import annotations

import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

from ..timeline.model import MediaRef, Timeline
from .common import PathMap, beat_markers, file_url, motion


def _sub(parent: ET.Element, tag: str, text: object | None = None, **attrs: str) -> ET.Element:
    el = ET.SubElement(parent, tag, attrs)
    if text is not None:
        el.text = str(text)
    return el


def _rate(parent: ET.Element, fps: float) -> None:
    """Exact rates (our 30 fps output) are non-NTSC; a source counts as NTSC (x1000/1001) when its
    measured rate sits nearer 29.97/59.94/23.976 than the whole number (phones report averages)."""
    r = _sub(parent, "rate")
    base = round(fps * 1001 / 1000)
    ntsc = abs(fps - base * 1000 / 1001) < abs(fps - base)
    _sub(r, "timebase", base)
    _sub(r, "ntsc", "TRUE" if ntsc else "FALSE")


def _marker(parent: ET.Element, name: str, frame: int, comment: str = "") -> None:
    mk = _sub(parent, "marker")
    _sub(mk, "comment", comment)
    _sub(mk, "name", name)
    _sub(mk, "in", frame)
    _sub(mk, "out", -1)


def build(tl: Timeline, media: dict[str, MediaRef], name: str, paths: PathMap,
          song_duration: float, markers: str = "beats") -> ET.ElementTree:
    fmt = tl.format
    fps = fmt.fps
    parts = tl.segment_frames()
    total = parts[-1][2]

    root = ET.Element("xmeml", version="4")
    seq = _sub(root, "sequence", id="sequence-1")
    _sub(seq, "uuid", str(uuid.uuid4()))
    _sub(seq, "name", name)
    _sub(seq, "duration", total)
    _rate(seq, fps)
    tc = _sub(seq, "timecode")
    _rate(tc, fps)
    _sub(tc, "string", "00:00:00:00")
    _sub(tc, "frame", 0)
    _sub(tc, "displayformat", "NDF")

    med = _sub(seq, "media")
    video = _sub(med, "video")
    vfmt = _sub(_sub(video, "format"), "samplecharacteristics")
    _rate(vfmt, fps)
    _sub(vfmt, "width", fmt.width)
    _sub(vfmt, "height", fmt.height)
    _sub(vfmt, "anamorphic", "FALSE")
    _sub(vfmt, "pixelaspectratio", "square")
    _sub(vfmt, "fielddominance", "none")
    vtrack = _sub(video, "track")

    defined: set[str] = set()
    for i, (seg, f0, f1) in enumerate(parts, 1):
        m = media[seg.media_id]
        ci = _sub(vtrack, "clipitem", id=f"clipitem-{i}")
        _sub(ci, "name", m.name)
        _sub(ci, "enabled", "TRUE")
        _sub(ci, "duration", round(m.duration * fps))
        _rate(ci, fps)
        src_in = round(seg.src_in * fps)
        _sub(ci, "start", f0)
        _sub(ci, "end", f1)
        _sub(ci, "in", src_in)
        _sub(ci, "out", src_in + (f1 - f0))
        fid = f"file-{m.id}"
        if fid in defined:
            _sub(ci, "file", id=fid)
        else:
            defined.add(fid)
            f = _sub(ci, "file", id=fid)
            _sub(f, "name", m.name)
            _sub(f, "pathurl", file_url(paths.windows(m.path), localhost=True))
            _rate(f, m.fps)
            _sub(f, "duration", round(m.duration * m.fps))
            fm = _sub(f, "media")
            sc = _sub(_sub(fm, "video"), "samplecharacteristics")
            _rate(sc, m.fps)
            _sub(sc, "width", m.width)
            _sub(sc, "height", m.height)
            if m.has_audio:
                asc = _sub(_sub(fm, "audio"), "samplecharacteristics")
                _sub(asc, "depth", 16)
                _sub(asc, "samplerate", 48000)

        mo = motion(seg, m, fmt.width, fmt.height)
        eff = _sub(_sub(ci, "filter"), "effect")
        _sub(eff, "name", "Basic Motion")
        _sub(eff, "effectid", "basic")
        _sub(eff, "effectcategory", "motion")
        _sub(eff, "effecttype", "motion")
        _sub(eff, "mediatype", "video")
        p = _sub(eff, "parameter", authoringApp="PremierePro")
        _sub(p, "parameterid", "scale")
        _sub(p, "name", "Scale")
        _sub(p, "valuemin", 0)
        _sub(p, "valuemax", 1000)
        _sub(p, "value", mo.scale)
        p = _sub(eff, "parameter", authoringApp="PremierePro")
        _sub(p, "parameterid", "center")
        _sub(p, "name", "Center")
        v = _sub(p, "value")
        _sub(v, "horiz", mo.horiz)
        _sub(v, "vert", mo.vert)
        if seg.crop and seg.crop.mode == "fit":
            _marker(ci, "fit shot", src_in, "whole frame letterboxed; the render puts a blurred fill behind it")

    # song window on A1
    audio = _sub(med, "audio")
    _sub(audio, "numOutputChannels", 2)
    afmt = _sub(_sub(audio, "format"), "samplecharacteristics")
    _sub(afmt, "depth", 16)
    _sub(afmt, "samplerate", 48000)
    atrack = _sub(audio, "track")
    song = Path(tl.song.path)
    song_in = round(tl.song.start * fps)
    ci = _sub(atrack, "clipitem", id="clipitem-song")
    _sub(ci, "name", song.name)
    _sub(ci, "enabled", "TRUE")
    _sub(ci, "duration", round(song_duration * fps))
    _rate(ci, fps)
    _sub(ci, "start", 0)
    _sub(ci, "end", total)
    _sub(ci, "in", song_in)
    _sub(ci, "out", song_in + total)
    f = _sub(ci, "file", id="file-song")
    _sub(f, "name", song.name)
    _sub(f, "pathurl", file_url(paths.windows(str(song)), localhost=True))
    _rate(f, fps)
    _sub(f, "duration", round(song_duration * fps))
    fa = _sub(_sub(f, "media"), "audio")
    asc = _sub(fa, "samplecharacteristics")
    _sub(asc, "depth", 16)
    _sub(asc, "samplerate", 48000)
    _sub(fa, "channelcount", 2)
    st = _sub(ci, "sourcetrack")
    _sub(st, "mediatype", "audio")
    _sub(st, "trackindex", 1)

    for mk in beat_markers(tl, markers):
        _marker(seq, mk.name or "beat", mk.frame, "downbeat" if mk.downbeat else "")

    ET.indent(root, space=" ")
    return ET.ElementTree(root)


def write(tl: Timeline, media: dict[str, MediaRef], out: Path, name: str, paths: PathMap,
          song_duration: float, markers: str = "beats") -> Path:
    tree = build(tl, media, name, paths, song_duration, markers)
    with out.open("wb") as fh:
        fh.write(b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n')
        tree.write(fh, encoding="utf-8", xml_declaration=False)
    return out
