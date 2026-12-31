# videofabriik: design

Turn a folder of clips plus a song into a beat-synced montage. First target: YouTube Shorts and
Instagram Reels (9:16, ≤60 s by default). Later: full-song 16:9 videos like
[Riding 35 Different Trains](https://www.youtube.com/watch?v=zy2Nts3Dqcw).

The engine produces a strong first cut automatically, and a small music-aware studio app handles
the fine-tuning. The creative rules it follows, and how we give it direction, are in
[EDITING-GUIDE.md](EDITING-GUIDE.md). **Where the final export happens depends on the output** (decided 2026-12-31):
Shorts render straight out of videofabriik, and full-song cuts go to Premiere Pro to be finished.

---

## 1. House style, measured from two reference edits

`vf study-reference` takes a finished montage, tracks beats in its soundtrack (beat_this), finds
shot boundaries in the picture (TransNetV2), and compares the two.

| Measure | [Trains](https://www.youtube.com/watch?v=zy2Nts3Dqcw) (4:50) | [BOOM BOOM BOOM](https://www.youtube.com/watch?v=NX1JhkLaBVI) (5:48) |
|---|---|---|
| Song | 115.4 BPM, 4/4 | 130.4 BPM, 4/4 |
| Cuts | 92: 91 hard, 1 dissolve | 82: all hard |
| Median shot | 2.3 s (≈4.4 beats) | 3.5 s (≈7.6 beats) |
| Shot lengths (beats) | 4: 46 · 8: 27 · 6: 7 · 3: 7 · longer: 4 | 8: 23 · 8+: 22 · 4: 13 · 6: 10 · 2–3: 10 · 1: 3 |
| Shots shorter than 1 beat | 0 | 0 |
| On-beat cuts landing on beat 1 | **77%** | **42%** (chance is 25%) |
| Hard-cut offset from nearest beat | median +76 ms, IQR −52…+147 ms | median −15 ms, IQR −124…+133 ms |
| Shot lengths that are whole beats (±0.1) | 20% (chance is 20%) | 27% |
| Energy vs shot length (Spearman) | +0.23 | −0.12 |

**What that says about the style:**

- **Pacing is bar-scale.** Shots are one to two bars, sometimes longer, and never shorter than a
  beat. That is the `story` preset: slots of 4 or 8 beats, with occasional 2-beat runs for
  emphasis, and longer holds allowed for hero shots.
- **Cuts were placed by feel, not locked to the grid.** Offsets spread over roughly ±a quarter
  beat, and shot lengths are whole beats only about as often as chance. There's a real pull toward
  downbeats, strongest in the trains edit. **Locking cuts to downbeats is the upgrade this tool
  brings**, with your pacing kept. `cut_offset_frames` (default 0) is there if it ever feels too
  mechanical.
- **Hard cuts only.** Dissolves are an opt-in.
- **Busier sections don't get faster cuts** (no consistent energy correlation). Energy-adaptive
  density stays **off** for `story` and **on** only for the punchier `hype` preset.
- The beat tracker can pick the wrong beat as "1", so the timeline has `downbeat_shift` and the
  studio gets a one-click fix.

The raw numbers are in `work/analysis/*.study.json`. Rerun with `vf study-reference <video> [--audio <file>]`.

---

## 2. Architecture

```mermaid
flowchart LR
  subgraph Inputs
    C[clips folder<br/>on C: drive] --> I
    S[song file] --> M
  end
  I[ingest<br/>probe · normalize · proxies] --> A[clip analysis<br/>shots · motion · sharpness · subject · time/GPS]
  M[music analysis<br/>beats · downbeats · energy · sections]
  A --> P[planner<br/>slots on beat grid → shot assignment]
  M --> P
  P --> T[(timeline.json<br/>beat-indexed)]
  T <--> ST[Studio<br/>fine-tune in browser]
  T --> R[renderer<br/>segment-parallel ffmpeg]
  T --> X[export<br/>OTIO + FCP7 XML + beat markers]
  X --> PR[Premiere Pro<br/>finishing]
  R --> O[MP4: Short / full-song]
```

Every stage reads and writes JSON in `work/`, so any stage can rerun on its own. Analysis results
are cached by content hash, so a re-plan after you add three clips analyzes only those three.

### Final edit and export: split by output (decided 2026-12-31)

| Output | Cut and music decisions | Finishing and export |
|---|---|---|
| **Shorts / Reels** | videofabriik (auto-cut, then the studio) | **videofabriik's ffmpeg renderer**, giving an MP4 ready to upload. No Premiere step |
| **Full-song videos** | videofabriik (auto-cut, then the studio) | **Premiere Pro**: titles, color, stabilization, Media Encoder export (AMF hardware encode on Windows) |

What follows from that:

- The in-engine renderer only needs Shorts-grade finishing: reframing, exposure matching between
  clips, the song mix, and later a title or caption (libass). Anything heavier is Premiere's job.
- The Premiere handoff only has to carry what a full-song cut needs: order, source in/out, linear
  speed, the beat and downbeat grid as sequence markers, and chapter markers. 16:9 sources in a
  16:9 sequence need no reframing, which sidesteps the weakest part of the handoff (OTIO can't
  carry position or scale).
- The handoff is one-way. Settle the music-related decisions (order, timing, lengths) in the
  studio before exporting; once the cut is in Premiere, changes don't flow back. Premiere 26.2+ can
  export OTIO, so reading Premiere-side cut changes back is a possible later addition.

### The timeline is beat-indexed

`timeline.json` (see `src/videofabriik/timeline/model.py`) positions every segment by **beat index**
on the song's beat grid, not by seconds. As a result:

- cuts stay on the music through every edit, and "one bar longer" is just `+4`
- frame positions are rounded from absolute beat times, never accumulated, so a 5-minute timeline has zero drift (covered by a unit test)
- global feel controls (`cut_offset_frames`, `downbeat_shift`) apply to every cut at once
- each segment carries ranked `alternates`, so swapping a shot in the studio is instant

---

## 3. Tooling decisions

### Platform: WSL (Fedora 43) engine, with Premiere as an optional finisher

Everything runs in WSL. The machine has 24 threads and 15 GB RAM, which is plenty for x264 and
CPU inference. Premiere 2026/2027 on Windows gets the timeline through an **OTIO / FCP7 XML
handoff**, not through MCP:

- **There's no official Adobe Premiere MCP** as of Dec 2026. The community servers
  ([leancoderkavy/premiere-pro-mcp](https://github.com/leancoderkavy/premiere-pro-mcp),
  [hetpatel-11/Adobe_Premiere_Pro_MCP](https://github.com/hetpatel-11/adobe_premiere_pro_mcp) and
  their forks) sit on top of CEP/ExtendScript and undocumented QE DOM calls that change between
  Premiere releases. They also require enabling CEP debug mode (unsigned panels) or installing a
  UXP plugin with a shared token. They're good at housekeeping inside an open project, but they
  can't see the footage, and they're a fragile thing to build an edit pipeline on.
- **The timeline handoff is reliable**: OTIO import exists in Premiere 26.x (the UXP API has
  `exportAsOpenTimelineIO` since 26.2), and FCP7 XML import works in every version. Both carry clip
  order, source in/out, tracks, linear speed changes and **sequence markers**, so the beat and
  downbeat grid shows up as markers in Premiere for manual tweaking. Effects and transitions don't
  survive, which is fine: finishing those is what Premiere is for.
- MCP stays a Phase 4 option, for automating "import, set sequence settings, queue in Media
  Encoder". Installing it changes the Windows Premiere install, so that waits for your OK.

### Hardware: fw13 now, megamule as an optional GPU worker later

- **fw13 (this laptop: Windows 11 + WSL Fedora, Ryzen AI 9 HX 370, 24 threads)** stays the edit
  station. The engine, the studio and Premiere all run here and read the same `C:` clips with no
  copying. That is enough for Shorts: proxies for the 18-clip test set take minutes, and a Short
  renders in under a minute. No reboot into Ubuntu: Premiere needs Windows, and native Linux would
  add only modest gains (890M hardware decode, faster file I/O). WSL gets about half the RAM by
  default (15 GB); raise `memory=` in `%UserProfile%\.wslconfig` for big projects.
- **megamule (Ubuntu, Radeon 7900 XTX with 24 GB, mature ROCm support)** is where GPU-heavy
  *quality* features would run: AI upscaling of 9:16 crops from 1080p sources, RIFE frame
  interpolation for smooth speed changes, VAAPI decode for month-long trip projects, and a local
  vision model that describes every shot (search, hero-shot picking, dedupe). It's a busy work box
  (llama.cpp models, the AEM 6.5 author, picard runs), so these stay **optional overnight batch
  jobs**, and no Short depends on them. Every stage is already a CLI command working on files in the
  project's work dir, so a remote run means rsync the project, `ssh megamule vf <stage>`, rsync
  back. Content-hash caches keep it incremental.
- **baymax (Ubuntu, 64 GB RAM, 2 TB)** could hold media for big full-song projects, but it's the
  main work machine and fw13 still has ~900 GB free, so it isn't in the plan for now.

### Video engine: ffmpeg 8.1 (static build), called directly

- Fedora's `ffmpeg-free` has **no libx264/libx265**, and the hardware encoders it lists
  (AMF/VAAPI/NVENC) can't reach the GPU from WSL on this box (no `/dev/dri`). That leaves only
  OpenH264, which isn't good enough. `scripts/bootstrap.sh` vendors BtbN's static GPL build into
  `tools/`, with x264, x265, SVT-AV1, zscale and libplacebo (iPhone HLG/Dolby Vision → SDR
  tonemapping), xfade and vid.stab. No system packages change.
- **Why not MoviePy**: it pushes every frame through Python/NumPy, which is slow for 4K sources,
  and it has had a rocky 2.x migration. We only cut, crop, retime and concatenate, which is ffmpeg's
  home turf.
- **Why not MLT/melt**: it's a solid engine (Kdenlive and Shotcut use it), but its XML is another
  format to generate. Kdenlive can open our OTIO export anyway if you ever want a free Linux finisher.
- **Why not Remotion or Editly as the renderer**: see the Studio section. Remotion renders through
  headless Chrome frame by frame, which is slower than ffmpeg for footage-only cuts.

### Music analysis: beat_this + librosa

- [beat_this](https://pypi.org/project/beat-this/) (CPJKU, MIT): beats and downbeats. It was state
  of the art in a May 2026 comparison against madmom's DBN and Beat Transformer, and it needs no
  madmom. On CPU it takes ~10 s per song.
- librosa: per-beat RMS energy and onset strength (cut density, accent cuts, picking a song window
  for Shorts), and in Phase 3, self-similarity section detection (verse/chorus).
- **Not used**: madmom (its PyPI release is stuck on Python <3.10), allin1 (heavy deps:
  NATTEN plus madmom from git; worth revisiting for full-song structure), essentia (AGPL).

### Soundtracks: your own Suno tracks first, ACE-Step 1.5 as a local fallback

- **Primary: tracks you make in Suno.** ACE-Step's electro swing (below) wasn't good enough, so
  from 2026-12-31 you create the song in Suno and download it from your account (WAV where your
  plan allows, otherwise MP3) into `work/<project>/music/`.
  - Suno blocks anonymous audio downloads (the share page's `audio_url` points at
    `/api/forbidden`), and videofabriik doesn't work around that.
  - Each track gets a `.json` provenance sidecar: share URL, title, Suno style tags, model and
    creation date.
  - Commercial use of Suno songs depends on the Suno plan they were made on, which matters for
    Arbory work videos.
- **Fallback: `vf gen-music` with [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5)**
  (MIT; its model card clears outputs for commercial use) for quick local placeholder tracks.
  - It runs in its own environment under `tools/ace-step` and is called as a subprocess. Controls:
    caption, BPM, key, duration, seed. Built-in styles describe a genre, never a song or artist.
  - CPU works but is slow (~3–4 min per 60 s track); megamule's GPU would make it near-instant.
  - Rejected alternatives: MusicGen (weights CC-BY-NC), Tencent SongGeneration (non-commercial),
    Stable Audio Open (47 s cap, loops and effects, disputed commercial terms).

### AI backends for the storyboard and shot list: Claude and Grok, chosen per project

Layers 2–3 of the editing guide (shot descriptions, shot picking) go through one provider contract
(`llm/base.py`), with an adapter per vendor using that vendor's own SDK: `llm/claude.py`
(Anthropic, default `claude-opus-5-6`), `llm/cursor.py` (Grok Build SDK, default `grok-4.7`,
Cursor pool), and `llm/grok.py` (xAI API, default `grok-4.7`). The eventual
use is half personal, half business, so `brief.yaml` picks the backend per project (`ai.provider`).

- **Same question, same shape:** both get identical prompts and schemas, so results are comparable,
  and storyboards are cached per backend.
- **Data handling:** `vf storyboard` sends 4–6 frames per clip (540p JPEGs) to the chosen provider.
  Pick the provider whose terms fit the footage. Claude Opus 5.6 requires 30-day data retention on
  the Anthropic account.
- **Cost:** a project like test-project-1 (18 clips) is roughly 60–70k input tokens for the
  storyboard plus ~10k for a shot list. On Claude Opus 5.6 that's well under a dollar; Grok's
  pricing is on xAI's side.
- **Credentials:** Cursor reads `CURSOR_API_KEY` (included Cursor pool); Claude reads an
  `ant auth login` profile or `ANTHROPIC_API_KEY`; Grok reads `XAI_API_KEY` (paid xAI API).

### Clip analysis: TransNetV2 + OpenCV + torchvision (+ embeddings later)

- **Shot boundaries: [TransNetV2](https://pypi.org/project/transnetv2-pytorch/)** (neural, MIT,
  weights included, CPU is fine at 48×27 input). It splits long clips into shots and finds
  dissolves. PySceneDetect was tried first and dropped: on the BOOM BOOM BOOM reference its
  AdaptiveDetector found 34 cuts where a contact sheet shows well over 90. Handheld motion defeats
  threshold detectors.
- OpenCV, run on 540p proxies at 10 fps: sharpness (Laplacian variance), exposure, camera motion
  vs subject motion (Farneback optical flow, with the median flow taken as the camera), and shake
  (jitter in camera motion). These feed shot scoring and in-point picking.
- **Subject location for 9:16 reframing: torchvision Faster R-CNN MobileNetV3 person boxes**
  (BSD-3) at 2 fps. Faces alone aren't enough: the subject is often seen from behind, far away, or
  lying down. The crop window follows the dominant person (plus anyone close by) along a zero-phase
  smoothed path. torchvision reuses the PyTorch we already ship. MediaPipe was the first plan, but
  it pulls in a second OpenCV build that collides with ours. YOLO/Ultralytics is AGPL, so it's out.
- ffprobe metadata: capture time (for chronological story order), GPS (for chapters by place),
  rotation, VFR, slow-mo capture rate (`com.android.capture.fps`), and HDR transfer.
- Phase 4: SigLIP embeddings, so it can skip near-duplicate shots and support text search
  ("shots with mountains").

### Interchange: FCP7 XML for Premiere, OTIO for everyone else

`vf export` writes both files side by side into `work/<project>/exports/`:

| | FCP7 XML (`.xml`, written directly) | OTIO (`.otio`, `opentimelineio`) |
|---|---|---|
| Opens in | Premiere (any version), Resolve, Kdenlive | Premiere 26.2+, Resolve, Kdenlive |
| Sequence size and rate | yes (1080×1920 or 1920×1080, exact 30p) | metadata only; set by the NLE |
| Cuts, source in/out, song on A1 | yes | yes |
| 9:16 framing | **yes**, as Basic Motion scale and center | no OTIO standard; kept in clip metadata |
| Beat markers | names (`Bar N` on downbeats, `beat`) | names plus colors (green bars, blue beats) |
| Not carried | blurred fill behind "fit" shots (marked), loudness, fades | same, plus framing |

- **Basic Motion units:** Premiere's Scale 100 is the media's native pixel size. Center is the
  offset in sequence pixels divided by the clip's *source* size, measured from the frame center.
  This comes from several independent importer and exporter projects; whether it's right is part of
  the Premiere 2027 test.
- **Bar markers** follow the planner's bar grid (the one the cuts sit on), not the tracker's raw
  downbeats. Every cut lands on a `Bar N` marker.
- **Media paths:** mapped for Windows. `/mnt/c/...` becomes `C:\...`; WSL paths become
  `\\wsl.localhost\<distro>\...`, which Windows apps open directly (checked from PowerShell).
  `--map POSIX=WINDOWS` rewrites a prefix when the clips also live in a Windows folder.
- **Speed:** keep clip folders on the C: drive for long full-song projects, so Premiere reads
  originals at full speed. Proxies and caches stay on the WSL disk.

### Studio (fine-tuning app): FastAPI + React/Vite/TypeScript + wavesurfer.js

A small local web app, served from WSL and opened in your Windows browser at `localhost`.

- **Waveform and beat grid**: [wavesurfer.js](https://wavesurfer.xyz) v7 (BSD-3) with the Regions
  plugin. Segments are regions that snap to beats, and downbeats are drawn heavier.
- **Segment strip**: thumbnails per shot. You can drag to reorder, press `[`/`]` to shorten or
  lengthen by one beat, press `S` to cycle the ranked alternates, scrub the in-point on a filmstrip,
  and lock a shot so re-planning keeps it.
- **9:16 reframing**: a crop box on a frame for each segment, auto-placed from faces/saliency and
  adjustable by dragging.
- **Preview without a browser compositor**: proxies are encoded **all-intra** (every frame a
  keyframe), so a preview is a stream-copy concat of trimmed proxies. It rebuilds in about a second
  after each edit, and only changed segments are re-cut. Then one button produces the full-quality
  render.
- **Why not Remotion** (React video framework with a nice Player): its license is free for
  individuals and companies of up to 3 people. Work videos for Arbory Digital would likely need a
  Company License ($25/mo per seat). It's also built for motion graphics, not footage cutting.
  Worth reconsidering later just for animated titles.
- **Why not Gradio/NiceGUI**: they can't do real timeline interaction (drag, snap, scrub).
- **Why not Premiere as the only fine-tuning UI**: the handoff is one-way, and Premiere doesn't know
  about beat-locked segments or alternates. Use the Studio for music-aware decisions and Premiere
  for finishing (color, titles, stabilization).

---

## 4. Pipeline details

### Ingest
- `ffprobe` every file; record fps (and flag VFR phone footage), rotation, HDR transfer
  (`arib-std-b67` = HLG, `smpte2084` = PQ), capture time, and GPS.
- Make a **540p all-intra proxy** per clip (x264 `-g 1`, CFR at project fps, HDR tonemapped to SDR
  via zscale/libplacebo). Used for analysis, studio thumbnails and preview.
- Originals are never modified, and final renders read originals directly.

### Planner (auto-cutter)
1. **Song window.** Short: the best 8–24 bar window. It starts on a downbeat, ends on a
   4/8-bar phrase boundary, and scores high on energy, chorus/hook likelihood (repetition in the
   self-similarity matrix) and a strong onset at the start. A fade-out runs over the last bar. Full:
   the whole song.
2. **Slots.** Cut positions on the beat grid by preset:
   - `story` (default, measured from your edits): 1–2 bar shots, cuts on downbeats, a forced cut
     at every section change, hard cuts only, and longer holds allowed for hero shots.
   - `hype` (opt-in for punchier Shorts): 1–2 beat shots in high-energy bars and 1 bar in low ones, plus extra
     accent cuts on big onsets.
3. **Assignment.** A monotonic dynamic-programming alignment of shots to slots (like sequence
   alignment). It keeps chronological or folder order, while allowing shots to be skipped. Each
   shot-in-slot score adds shot quality, a motion↔music-energy match, a diversity penalty against
   recent shots, and length feasibility (the shot must cover the slot at speed 0.8–1.25×). It's
   deterministic, and it re-plans around locked segments.
4. **In-point.** The best window inside the shot: high motion and sharpness, no shaky start or end.
   Where possible, a motion peak in the clip lines up with an accent in the music.
5. Emit `timeline.json` with the top 3 alternates per slot.

### Renderer
- **Segment-parallel**: each segment renders on its own from the original (accurate seek → HDR
  tonemap if needed → speed → fps → crop/scale → x264, closed GOP, identical params), running about
  6 at a time on 24 threads. The segments are concatenated by stream copy (fast and lossless), and
  then the song window is muxed in with fades and loudness-normalized to −14 LUFS. MP4 with `+faststart`.
- Dissolves render as their own overlap segments via `xfade`, so the concat stays stream-copy.
- Frame boundaries come from `Timeline.segment_frames()`, as exact integers.

### Output presets
| Preset | Size | fps | Codec | Length |
|---|---|---|---|---|
| `short` (Shorts / Reels / TikTok) | 1080×1920 | 30 (60 if sources are 60) | H.264 High, CRF 18, AAC 320k | 15–60 s default (both platforms accept up to 3 min) |
| `full` | 1920×1080 (4K optional) | 30 | H.264 / HEVC | whole song |

---

## 5. Repo and work-dir layout

```
videofabriik/
  src/videofabriik/
    cli.py               vf doctor | analyze-song | study-reference | ingest | analyze-clips | (plan | render | export | studio)
    config.py            binary resolution, work dir, WSL→Windows path mapping
    project.py           project folder layout; catalog paths stored relative, so projects can move
    ffmpeg.py            probe / run / decode_audio
    media/ingest.py      catalog (time, GPS, VFR, slow-mo, HDR) + 540p all-intra proxies
    analysis/music.py    beat_this + librosa
    analysis/shots.py    TransNetV2 shot boundaries
    analysis/cuts.py     reverse-engineer an existing edit
    analysis/clips.py    per-clip curves: sharpness, exposure, motion, shake, people
    analysis/subjects.py torchvision person detection
    analysis/reframe.py  smoothed 9:16 crop path from person boxes
    review.py            QA contact sheet (person boxes + crop window)
    timeline/model.py    beat-indexed timeline (the contract)
    timeline/planner.py  (P1) slots + DP assignment
    render/ffmpeg_render.py (P1)
    export/otio_export.py   (P1) OTIO + FCP7 XML + beat markers
    studio/              (P2) FastAPI app
  web/                   (P2) React + Vite + wavesurfer.js
  presets/               story.yaml, hype.yaml, short.yaml, full.yaml
  tools/ffmpeg/          vendored static ffmpeg (gitignored)
  work/                  caches, proxies, analysis, renders (gitignored)
```

---

## 6. First test set: `work/test-project-1` (adaptTo() 2026 trip)

18 clips, 302 s, from a Google Photos export (Samsung-style names; device tags stripped).

| | Clips | Notes for ingest/planner |
|---|---|---|
| 4K30 HEVC, ~29 Mbps | 14 | A 9:16 crop is 1215×2160, which looks sharp at 1080×1920 |
| 1080p slow-mo (240 fps capture, 29.97 playback) | 4 | Hero shots for big musical moments. A 9:16 crop needs a 1.8× upscale, so use them sparingly or with a blurred-background fill. Their 12 kHz audio is useless |
| Variable frame rate | several | Conform to constant 30 fps in proxies and renders |
| HDR | 0 | All 8-bit BT.709 SDR in this set; the HLG/PQ path stays for iPhone footage |
| Orientation | all landscape | Every Short needs reframing |

GPS and timestamps split the set into three chapters: **Berlin** (Sept 27–30: Rotes Rathaus
cartwheels, TV tower, bikes, conference selfie), **Kufstein/Tyrol** (Oct 2–3: Inn river sunset,
mountains, hiking, cable car), and **trains/Munich** (Oct 3: window shots, München Hbf). A
chronological story order falls straight out of the metadata.

## 7. Roadmap

- **Phase 0 (done)**: repo, toolchain (`vf doctor` all green), music analysis, the reference-edit study on two edits, and the timeline model with tests.
- **Phase 1: first Short from your clips, via the CLI.** *Done in code (2026-12-31):* ingest and
  proxies, clip analysis, song-window picking, the planner (`story` and `hype`), the 1080×1920
  renderer, generated soundtracks (`vf gen-music`), and the FCP7 XML + OTIO export (`vf export`).
  The first Short from test-project-1 has 13/13 cuts on their planned frames, all within ±33 ms of
  a beat. *Open:* your import test in Premiere 2027 (media links, framing, markers).
- **Phase 2: Studio.** The web app described above, for fine-tuning and re-rendering Shorts.
- **Phase 3: full-song mode with Premiere finishing.** Section detection, chronological or location
  chapters, 16:9 cuts, and a solid Premiere handoff (beat, downbeat and chapter markers, linear
  speed, media paths that resolve on Windows).
- **Phase 4: extras.** megamule GPU batch jobs (AI upscaling of crops, RIFE, VLM shot tagging),
  SigLIP dedupe and search, vid.stab on shaky clips, titles and captions (libass) for Shorts, and
  optional Premiere MCP automation.
- **Phase 5: mountain-bike podcast mode, built as episode jobs (2026-12-31).** `vf job`, documented
  in [EPISODES.md](EPISODES.md). Ep20 of Update from the Forest regenerated from raw footage on baymax
  as the proof run. *Open:* AI credentials for placement and packaging, a second face camera (guest)
  episode, Shorts cut from episodes, the GoPro-mic patch for lav dropouts.

## 8. Open questions

1. **Song files**: will you supply the audio file per project? For work videos posted to
   Instagram/YouTube, the music rights matter. Shorts can also use in-app licensed tracks, and in
   that case we'd render to the song but upload silent.
2. **Default order**: chronological (capture time), folder/filename order, or best-first?
3. **Cut feel**: your two edits were cut by feel, within about ±a quarter beat. The default here
   locks cuts to downbeats. Is that the upgrade you want, or should there be a "humanize" option?
4. **Source specs**: test-project-1 is all Samsung SDR (4K30 plus 240 fps slow-mo). Will other
   projects mix in iPhone HDR, drone, GoPro or DSLR footage?
5. **Shorts length**: what's the target for these, 30 s or closer to 60?

---

## 9. Mountain-bike podcast mode (built: see EPISODES.md)

Recorded 2026-12-31 as a future requirement; built the same day as **episode jobs** after Tad asked
for it ahead of the Shorts work. [EPISODES.md](EPISODES.md) is the current reference. What changed
from this plan: the edit is a POV background with the face camera as a fixed PiP (the house style in
the Premiere projects), not angle switching; jobs are folders with a job.yaml and a show kit, run as
resumable stages and queued or pushed to tailnet hosts; the timeline lives in its own model
(`episode/plan.py`, output-clock overlays over master-clock pieces), separate from the beat model.
The original plan is kept below for the parts not built yet (GPMF telemetry cutaways, lav dropout
patching, per-speaker lavs).

**What it is today.** "Arbory Digital Experiences // Update from the Forest"
([playlist](https://www.youtube.com/playlist?list=PLFx9Cm5m8RhTE-wIeGNw9R1BJof7ZV7r1)): 22
episodes so far, 3–19 min each (about 9 min on average). They're talked through while mountain
biking, sometimes with guests, and shot on **2–3 mounted GoPros** that have to be synced and cut
together by hand. That's the time sink.

**Goal.** Drop the GoPro footage into a folder, and videofabriik produces the YouTube-ready edit,
with **no Premiere step**. The only manual work left is final titling and export, if wanted, in a
Linux editor (Kdenlive or DaVinci Resolve).

**How it fits the architecture.** It reuses ingest and proxies, shake and motion analysis, the
renderer and OTIO export. What's new is that the timeline is **driven by speech, not beats**.

1. **Ingest, GoPro-aware.** Join chaptered files (`GX01xxxx`, `GX02xxxx`, …; GoPro splits around
   4 GB) into one recording per camera. Read the embedded GPMF telemetry (GPS, speed, accelerometer,
   gyro).
2. **Multicam sync.** Align every camera and every lav recording by audio cross-correlation,
   using camera clocks (or timecode, if the lav system writes it) as a first guess. Correct drift
   over long takes. A lav that feeds a GoPro through a receiver is already in sync with that camera.
3. **Audio: lav mics first, light processing by default.** The new lav mics give clean voice on the
   way in, so the default chain is light: a high-pass for wind rumble, gentle denoise only when the
   measured noise floor calls for it, and loudness normalized to −14 LUFS. Heavy enhancement is
   opt-in: Adobe Podcast Enhance (a manual upload today; automate it only if Adobe offers an API we
   can call), or DeepFilterNet / Resemble Enhance locally. The GoPro mics are a backup: detect lav
   dropouts and glitches (wireless happens) and patch from the nearest camera's track.
4. **Transcript.** Whisper (faster-whisper, word timestamps) produces captions (SRT) and is the
   backbone of the edit. With one lav per speaker on its own track, "who's talking" is simply which
   lav is loudest, so no diarization model is needed. Diarization is only a fallback for
   single-track recordings.
5. **Edit decisions.** Tighten dead air and false starts (adjustable), keep natural pauses, show the
   face cam while you're talking, and cut to the POV/trail cam during pauses and at a steady rhythm
   to keep it visual. Pick trail cutaways from telemetry (speed, g-force, descents), and avoid
   cutting into shaky frames (the shake metric already exists).
6. **Metadata.** YouTube chapters, title and description drafts from the transcript, using a local
   LLM on megamule or Claude.
7. **Output.** A direct 16:9 render ready to upload, plus an OTIO (or native `.kdenlive` MLT)
   project for titling in Kdenlive or Resolve. Both import OTIO.
8. **Entry points.** `vf podcast <folder>`, and a Claude Code skill in the repo (for example
   `/mtb-podcast <folder>`) that runs the whole pipeline and reports what it decided.

**Design implications to plan for now.**

- The timeline model needs a second time base: frame-positioned, multitrack segments (camera angle
  plus one audio track), with utterances as the snapping grid where montages use beats. The
  beat-indexed model stays for montages; a shared base comes when this work starts.
- This is the heaviest workload in the plan. Three cameras × 15 min of 4K is roughly 30 GB and
  45 min of footage per episode. Proxies and transcription work on fw13 but take a while, so this
  is the first real customer for megamule as a batch worker (VAAPI decode, Whisper, and optional
  voice enhancement on GPU).

**Open questions for later.** Camera layout (which mount faces what, and is it consistent?). How the
lavs record: into a GoPro through a receiver, or onboard on the transmitters as separate files? One
lav per speaker on separate tracks? Does the system write timecode? Also: whether guests ride along
or call in, intro/outro templates and music beds, whether to keep silent riding stretches, Kdenlive
vs Resolve, and burned-in captions vs uploaded SRT.
