import itertools
import xml.etree.ElementTree as ET

import opentimelineio as otio
import pytest
from test_planner import _clip, _music

from videofabriik.export import fcp7xml, otio_export
from videofabriik.export.common import PathMap, beat_markers, file_url, motion
from videofabriik.timeline.model import Crop, MediaRef, Segment
from videofabriik.timeline.planner import FORMATS, plan

UHD = MediaRef(id="m", path="/x/a.mp4", duration=10, fps=30, width=3840, height=2160)


def test_motion_crop_fill_and_offset():
    seg = Segment(id="s", media_id="m", src_in=0, start_beat=0, crop=Crop(cx=0.5))
    mo = motion(seg, UHD, 1080, 1920)
    assert mo.scale == pytest.approx(88.8889, abs=1e-3) and mo.horiz == 0
    seg.crop.cx = 0.3  # subject left of centre: slide the clip right
    assert motion(seg, UHD, 1080, 1920).horiz == pytest.approx(0.2 * 1920 / 2160, abs=1e-5)
    seg.crop.cx = 0.0  # clamped so the window stays on the source
    half = 1215 / 3840 / 2
    assert motion(seg, UHD, 1080, 1920).horiz == pytest.approx((0.5 - half) * 1920 / 2160, abs=1e-4)


def test_motion_fit_and_full():
    fit = Segment(id="s", media_id="m", src_in=0, start_beat=0, crop=Crop(mode="fit"))
    assert motion(fit, UHD, 1080, 1920).scale == pytest.approx(28.125)
    full = Segment(id="s", media_id="m", src_in=0, start_beat=0, crop=Crop())
    mo = motion(full, UHD, 1920, 1080)
    assert (mo.scale, mo.horiz, mo.vert) == (50.0, 0.0, 0.0)


def test_paths_and_urls():
    assert file_url(r"C:\Users\t\a b.mp4") == "file:///C:/Users/t/a%20b.mp4"
    assert file_url(r"C:\v\a.mp4", localhost=True) == "file://localhost/C:/v/a.mp4"
    assert file_url(r"\\wsl.localhost\Fedora\home\t\a.mp4") == "file://wsl.localhost/Fedora/home/t/a.mp4"
    pm = PathMap([("/home/t/proj/clips", r"C:\Videos\clips")])
    assert pm.windows("/home/t/proj/clips/day1/a.mp4") == r"C:\Videos\clips\day1\a.mp4"
    assert pm.windows("/mnt/d/raw/b.mp4") == r"D:\raw\b.mp4"


@pytest.fixture
def planned():
    music = _music()
    pairs = [_clip(i) for i in range(8)]
    media = {m.id: m for m, _ in pairs}
    tl = plan(music, "/x/song.wav", list(media.values()), {m.id: a for m, a in pairs}, FORMATS["short"], bars=4)
    return tl, media


def test_fcp7_xml_structure(planned, tmp_path):
    tl, media = planned
    out = fcp7xml.write(tl, media, tmp_path / "e.xml", "e", PathMap([]), song_duration=60)
    root = ET.parse(out).getroot()
    fmt = root.find("sequence/media/video/format/samplecharacteristics")
    assert (fmt.findtext("width"), fmt.findtext("height")) == ("1080", "1920")
    assert (root.findtext("sequence/rate/timebase"), root.findtext("sequence/rate/ntsc")) == ("30", "FALSE")
    items = root.findall("sequence/media/video/track/clipitem")
    assert len(items) == len(tl.segments)
    spans = [(int(c.findtext("start")), int(c.findtext("end"))) for c in items]
    assert spans[0][0] == 0 and all(a[1] == b[0] for a, b in itertools.pairwise(spans))
    for c in items:
        assert int(c.findtext("out")) - int(c.findtext("in")) == int(c.findtext("end")) - int(c.findtext("start"))
        assert c.find("filter/effect/parameter/value").text  # Basic Motion scale present
    song = root.find("sequence/media/audio/track/clipitem")
    assert int(song.findtext("end")) == spans[-1][1]
    markers = root.findall("sequence/marker")
    assert len(markers) == len(beat_markers(tl)) == 16  # 4 bars x 4 beats
    assert sum(m.findtext("name").startswith("Bar") for m in markers) == 4


def test_fcp7_xml_reads_back_through_otio(planned, tmp_path):
    tl, media = planned
    out = fcp7xml.write(tl, media, tmp_path / "e.xml", "e", PathMap([]), song_duration=60)
    back = otio.adapters.read_from_file(str(out), adapter_name="fcp_xml")
    tlo = back if isinstance(back, otio.schema.Timeline) else next(iter(back))
    video = next(t for t in tlo.tracks if t.kind == otio.schema.TrackKind.Video)
    clips = [c for c in video if isinstance(c, otio.schema.Clip)]
    assert len(clips) == len(tl.segments)
    assert sum(c.source_range.duration.value for c in clips) == tl.segment_frames()[-1][2]


def test_otio_round_trip(planned, tmp_path):
    tl, media = planned
    out = otio_export.write(tl, media, tmp_path / "e.otio", "e", PathMap([]), song_duration=60)
    back = otio.adapters.read_from_file(str(out))
    v1, a1 = back.tracks
    assert len(v1) == len(tl.segments) and len(a1) == 1
    assert v1.duration().value == a1.duration().value == tl.segment_frames()[-1][2]
    colors = [mk.color for mk in back.tracks.markers]
    assert colors.count(otio.schema.MarkerColor.GREEN) == 4 and len(colors) == 16
    assert v1[0].metadata["videofabriik"]["crop"]["mode"] in ("crop", "fit")
