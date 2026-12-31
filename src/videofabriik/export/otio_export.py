"""OpenTimelineIO export: Premiere 26.2+, DaVinci Resolve and Kdenlive all import .otio.

Carries clip order, source in/out, the song on an audio track, and colored beat markers on the
sequence (downbeats green, beats blue). OTIO has no standard for position/scale, so framing for
9:16 crops rides along in each clip's metadata["videofabriik"]. Editors ignore it, and our own
round-trip reads it. For 16:9 full-song cuts nothing is lost; for Shorts, use the FCP7 XML.
"""

from __future__ import annotations

from pathlib import Path

import opentimelineio as otio

from ..timeline.model import MediaRef, Timeline
from .common import PathMap, beat_markers, file_url, motion


def build(tl: Timeline, media: dict[str, MediaRef], name: str, paths: PathMap,
          song_duration: float, markers: str = "beats") -> otio.schema.Timeline:
    fps = tl.format.fps
    rt = lambda frames: otio.opentime.RationalTime(frames, fps)
    tr = lambda start, dur: otio.opentime.TimeRange(rt(start), rt(dur))

    timeline = otio.schema.Timeline(name=name)
    timeline.global_start_time = rt(0)
    timeline.metadata["videofabriik"] = {
        "format": tl.format.model_dump(), "song": tl.song.model_dump(), "end_beat": tl.end_beat,
    }

    v1 = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    refs: dict[str, otio.schema.ExternalReference] = {}
    for seg, f0, f1 in tl.segment_frames():
        m = media[seg.media_id]
        if m.id not in refs:
            refs[m.id] = otio.schema.ExternalReference(
                target_url=file_url(paths.windows(m.path)),
                available_range=tr(0, round(m.duration * fps)),
            )
        src_in = round(seg.src_in * fps)
        clip = otio.schema.Clip(name=m.name, media_reference=refs[m.id], source_range=tr(src_in, f1 - f0))
        mo = motion(seg, m, tl.format.width, tl.format.height)
        clip.metadata["videofabriik"] = {
            "segment": seg.id, "media_id": m.id, "start_beat": seg.start_beat, "score": seg.score,
            "crop": seg.crop.model_dump() if seg.crop else None,
            "premiere_motion": {"scale": mo.scale, "center": [mo.horiz, mo.vert]},
        }
        if seg.crop and seg.crop.mode == "fit":
            clip.markers.append(otio.schema.Marker(
                name="fit shot", marked_range=tr(src_in, 0), color=otio.schema.MarkerColor.ORANGE,
                metadata={"note": "whole frame letterboxed; the render puts a blurred fill behind it"},
            ))
        v1.append(clip)

    a1 = otio.schema.Track(name="A1", kind=otio.schema.TrackKind.Audio)
    total = tl.segment_frames()[-1][2]
    song = Path(tl.song.path)
    a1.append(otio.schema.Clip(
        name=song.name,
        media_reference=otio.schema.ExternalReference(
            target_url=file_url(paths.windows(str(song))),
            available_range=tr(0, round(song_duration * fps)),
        ),
        source_range=tr(round(tl.song.start * fps), total),
    ))

    timeline.tracks.append(v1)
    timeline.tracks.append(a1)
    for mk in beat_markers(tl, markers):
        timeline.tracks.markers.append(otio.schema.Marker(
            name=mk.name or "beat",
            marked_range=tr(mk.frame, 0),
            color=otio.schema.MarkerColor.GREEN if mk.downbeat else otio.schema.MarkerColor.BLUE,
        ))
    return timeline


def write(tl: Timeline, media: dict[str, MediaRef], out: Path, name: str, paths: PathMap,
          song_duration: float, markers: str = "beats") -> Path:
    otio.adapters.write_to_file(build(tl, media, name, paths, song_duration, markers), str(out))
    return out
