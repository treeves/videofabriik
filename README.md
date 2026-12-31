# videofabriik

Two jobs, one toolchain:

- **Episode jobs** (`vf job`): talking-head ride videos like *Update from the Forest*, from camera
  files and a lav recording to an upload-ready episode, headless and overnight-friendly. Synced
  cameras, trimmed speech, face PiP over the ride, title card, lower thirds, screen grabs placed by
  time or by a phrase you say, music bed, captions, YouTube packaging. No Premiere step. See
  [docs/EPISODES.md](docs/EPISODES.md).
- **Montages** (everything else below): beat-synced video montages from a folder of clips and a song. Output targets are YouTube Shorts and
Instagram Reels (9:16), and full-song 16:9 videos. You fine-tune in a small browser studio, and any
timeline can go to Premiere Pro via OpenTimelineIO / FCP7 XML.

**Status: Phase 1 done in code.** You can go from a folder of clips and a song (or a generated one)
to a rendered, beat-synced vertical Short (`ingest`, `analyze-clips`, `plan`, `render`), and export
the edit to Premiere or other NLEs (`export`). The Premiere 2027 import test is still open; next is
the browser studio. See
[docs/DESIGN.md](docs/DESIGN.md) for the architecture, tool choices and roadmap, and
[docs/EDITING-GUIDE.md](docs/EDITING-GUIDE.md) for the creative rules the planner follows (and the research behind them).

## Setup (WSL / Linux)

```bash
./scripts/bootstrap.sh     # vendors a static ffmpeg 8.1 into tools/, then `uv sync`
uv run vf doctor           # everything should be green
```

The bootstrap needs `python3` and `curl`. It installs [uv](https://docs.astral.sh/uv/) if it's missing.
PyTorch comes from the CPU-only index (no CUDA needed).

## Episode jobs

```bash
uv run vf job new 2026-12-30-ep21 --episode 21 --title "..."      # jobs/<name>/{sources,grabs,job.yaml}
uv run vf job transcript 2026-12-30-ep21   # sync + transcript -> out/transcript.md (place grabs from it)
uv run vf job check 2026-12-30-ep21        # everything resolvable before an overnight run?
uv run vf job run 2026-12-30-ep21          # -> out/<job>.mp4, captions, youtube.md, thumbnails, report
uv run vf job push 2026-12-30-ep21 baymax  # or run it on another box over the tailnet
uv run vf job queue                        # every `status: ready` job (systemd timer in scripts/systemd)
```

## Montage commands

```bash
uv run vf analyze-song song.mp3                 # beats, downbeats, tempo, per-beat energy -> work/analysis/
uv run vf study-reference edit.mp4 [--audio a]  # how an existing edit's cuts sit on the beat grid
uv run vf ingest work/<project>                 # catalog work/<project>/clips + 540p all-intra proxies
uv run vf analyze-clips work/<project>          # per-clip quality/motion/people curves + review/clips.jpg
uv run vf gen-music work/<project>/music --style electroswing --seeds 1,2,3   # AI soundtrack (see below)
uv run vf storyboard work/<project>             # AI describes each clip (Claude or Grok, per brief.yaml)
uv run vf shotlist work/<project> song.wav      # AI picks a clip per slot -> work/<project>/shotlist.json
uv run vf plan work/<project> song.wav --bars 16  # auto-cut onto the beat grid -> work/<project>/timeline.json
uv run vf render work/<project>                  # -> work/<project>/renders/short_<time>.mp4 (1080x1920)
uv run vf export work/<project>                  # -> exports/*.xml (Premiere, with framing) + *.otio (beat markers)
```

### AI backends (storyboard and shot list)

Each project's `brief.yaml` picks `ai.provider: cursor`, `claude`, or `grok`. Personal work uses
**Cursor** (`cursor-sdk`, model `grok-4.7`) so the calls stay on the included Cursor pool.
Credentials:

```bash
# Cursor user API key from the dashboard (Integrations / API Keys). Bills the Cursor pool.
export CURSOR_API_KEY=…
ant auth login        # Claude; or set ANTHROPIC_API_KEY. ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
export XAI_API_KEY=…  # optional paid xAI API, only for provider: grok
```

Keys can also go in a `.env` file at the repo root (gitignored), e.g. `CURSOR_API_KEY=…`.

Without a storyboard or shot list, `vf plan` still works on its own scores.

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
