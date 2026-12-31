# videofabriik

Beat-synced video montages from a folder of clips and a song. Output targets are YouTube Shorts and
Instagram Reels (9:16), and full-song 16:9 videos. You fine-tune in a small browser studio, and any
timeline can go to Premiere Pro via OpenTimelineIO / FCP7 XML.

**Status: Phase 1 in progress.** Done: the toolchain, music analysis, the reference-edit study, the
timeline model, ingest with proxies, and clip analysis (shots, quality, motion, people, 9:16 crop
path). Next: the planner, the Shorts renderer, and the OTIO/XML export. See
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
uv run vf ingest work/<project>                 # catalog work/<project>/clips + 540p all-intra proxies
uv run vf analyze-clips work/<project>          # per-clip quality/motion/people curves + review/clips.jpg
uv run vf gen-music work/<project>/music --style electroswing --seeds 1,2,3   # AI soundtrack (see below)
```

### Generated soundtracks (optional)

`vf gen-music` drives [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5) (MIT; its model card
says generated music may be used commercially). It runs in its own environment under
`tools/ace-step` (install it with `./scripts/install-acestep.sh`; the weights, ~10 GB, download on
first use). It runs on CPU, slowly; a GPU box is far faster. Each track gets a `.json` sidecar with
the model, license, prompt and seed, as provenance for anything you publish. Built-in styles are
written as genre descriptions, never as a specific song or artist.

A project is a folder under `work/` with the source clips in `clips/` (or point `--clips` anywhere,
such as a folder on `C:`). Paths inside the project are stored relative, so a project folder can be
moved or copied to another machine.

## Layout

- `src/videofabriik/`: the engine (ingest, analysis, timeline model, and soon planner, render, export, studio)
- `docs/DESIGN.md`: the design
- `work/`: per-project media, proxies, caches and renders (gitignored, never committed)
- `tools/`: vendored binaries (gitignored)
