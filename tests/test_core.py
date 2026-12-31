import itertools
import os

from videofabrik.config import to_windows_path
from videofabrik.timeline.model import OutputFormat, Segment, SongRef, Timeline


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
