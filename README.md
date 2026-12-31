# videofabrik

Beat-synced video montages from a folder of clips and a song. Output targets are YouTube Shorts and
Instagram Reels (9:16), and full-song 16:9 videos. You fine-tune in a small browser studio, and any
timeline can go to Premiere Pro via OpenTimelineIO / FCP7 XML.

**Status: Phase 0.** The toolchain, music analysis, the reference-edit study and the timeline model
exist. Ingest, the planner, the renderer, export and the studio are next. See
[docs/DESIGN.md](docs/DESIGN.md) for the architecture, tool choices and roadmap.

## Setup (WSL / Linux)

```bash
./scripts/bootstrap.sh     # vendors a static ffmpeg 8.1 into tools/, then `uv sync`
uv run vf doctor           # everything should be green
```

The bootstrap needs `python3` and `curl`. It installs [uv](https://docs.astral.sh/uv/) if it's missing.
PyTorch comes from the CPU-only index (no CUDA needed).

## Commands so far

```bash
uv run vf analyze-song song.mp3                 # beats, downbeats, tempo, per-beat energy -> work/analysis/
uv run vf study-reference edit.mp4 [--audio a]  # how an existing edit's cuts sit on the beat grid
```

## Layout

- `src/videofabrik/`: the engine (analysis, timeline model, and soon ingest, planner, render, export, studio)
- `docs/DESIGN.md`: the design
- `work/`: per-project media, proxies, caches and renders (gitignored, never committed)
- `tools/`: vendored binaries (gitignored)
