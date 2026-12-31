import itertools
import os

from videofabriik.config import to_windows_path
from videofabriik.timeline.model import OutputFormat, Segment, SongRef, Timeline


def _timeline(n_beats: int = 400, bpm: float = 115.38, offset: float = 0.3) -> Timeline:
    period = 60 / bpm
    beats = [offset + i * period for i in range(n_beats)]
    segs = [Segment(id=f"s{i}", media_id="m", src_in=0.0, start_beat=b) for i, b in enumerate(range(0, 392, 4))]
    return Timeline(
        format=OutputFormat(name="full", width=1920, height=1080, fps=30),
        song=SongRef(path="song.wav", start=beats[0]),
        beats=beats,
        downbeats=beats[::4],
        segments=segs,
        end_beat=392,
    )


def test_segments_tile_without_gaps_or_drift():
    tl = _timeline()
    frames = tl.segment_frames()
    for (_, _, end), (_, start, _) in itertools.pairwise(frames):
        assert end == start
    # last frame matches the absolute beat time, not a sum of rounded durations
    expected = round((tl.beat_time(392) - tl.song.start) * 30)
    assert frames[-1][2] == expected


def test_cut_offset_shifts_every_cut():
    tl = _timeline()
    base = [s for _, s, _ in tl.segment_frames()][1:]
    tl.cut_offset_frames = -2
    shifted = [s for _, s, _ in tl.segment_frames()][1:]
    assert all(b - a == 2 for a, b in zip(shifted, base))


def test_windows_path_mapping():
    assert to_windows_path("/mnt/c/Users/tadre/Videos/a.mp4") == r"C:\Users\tadre\Videos\a.mp4"
    os.environ["WSL_DISTRO_NAME"] = "Fedora"
    assert to_windows_path("/home/tad/work/a.mp4") == r"\\wsl.localhost\Fedora\home\tad\work\a.mp4"


def test_catalog_paths_are_relative_inside_project(tmp_path):
    import json
    import shutil

    from videofabriik.media.ingest import parse_iso6709, slowmo_factor
    from videofabriik.project import Project
    from videofabriik.timeline.model import MediaRef

    root = tmp_path / "proj"
    (root / "clips").mkdir(parents=True)
    proj = Project(root)
    inside = MediaRef(id="a", path=str(root / "clips/a.mp4"), proxy=str(root / "proxies/a.mp4"),
                      duration=1, fps=30, width=1920, height=1080)
    outside = MediaRef(id="b", path="/mnt/c/Users/x/b.mp4", duration=1, fps=30, width=1080, height=1920)
    proj.save_media([inside, outside])

    stored = json.loads(proj.media_json.read_text())["media"]
    assert stored[0]["path"] == "clips/a.mp4" and stored[0]["proxy"] == "proxies/a.mp4"
    assert stored[1]["path"] == "/mnt/c/Users/x/b.mp4"

    moved = tmp_path / "moved"
    shutil.move(root, moved)
    loaded = Project(moved).load_media()
    assert loaded[0].path == str(moved / "clips/a.mp4")
    assert loaded[1].path == "/mnt/c/Users/x/b.mp4"

    assert parse_iso6709("+52.5191+013.4074/") == (52.5191, 13.4074)
    assert parse_iso6709("+47.5799+012.1665+512.000/") == (47.5799, 12.1665)
    assert slowmo_factor(240, 29.97) == 8.01
    assert slowmo_factor(30, 29.97) == 1.0
