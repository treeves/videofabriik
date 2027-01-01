# Episode jobs: talking-head ride videos without an editor

`vf job` turns a folder of camera files and a lav recording into an upload-ready episode:
synced cameras, trimmed and tightened speech, face picture-in-picture over the ride, title
card, lower thirds, screen grabs and cards where you say them, music bed, captions, YouTube
packaging and thumbnails. No Premiere step. It runs headless, resumes after a crash, and can
be sent to another box for the night.

The first show is **Update from the Forest**; its house style was read from the 2026-06-30
and Ep18/Ep20 Premiere projects and the published cuts (see "What it copies" below).

## The workflow

```bash
vf job new 2026-09-06-ep20 --episode 20 --title "Experience Workspace / adaptTo() / DC & Munich UG's"
# copy the GoPro files + lav recording into ~/videofabriik-jobs/jobs/2026-09-06-ep20/sources/
# (or set `fetch:` in job.yaml and the job pulls them from OneDrive itself)
vf job transcript 2026-09-06-ep20     # ~10 min: sync + transcript -> out/transcript.md
# read out/transcript.md, drop grabs in grabs/, list them in job.yaml with a time or a phrase
vf job check 2026-09-06-ep20          # files, kit, phrases all resolve? layout stills in out/preview/
vf job place 2026-09-06-ep20          # where every grab landed and why (AI picks for ones without `at:`)
vf job place 2026-09-06-ep20 --pin    # happy with them? write them into job.yaml as fixed times
vf job run 2026-09-06-ep20            # or: status: ready, and let the nightly queue take it
```

Or on another machine:

```bash
vf job push 2026-09-06-ep20 baymax    # rsync job + show, start it there detached
vf job remote 2026-09-06-ep20 baymax  # status + log tail
vf job pull 2026-09-06-ep20 baymax    # fetch out/ back
```

## Folders

```
$VF_HOME (default ~/videofabriik-jobs)
  shows/update-from-the-forest/
    show.yaml            brand, layout, people, defaults for every episode
    kit/                 intro.mp4, logo-bug.png, music/, sfx/   (your licensed media; not in git)
    rendered/            cached: intro at canvas size, PiP masks and shadows
  jobs/2026-09-06-ep20/
    job.yaml             this episode
    sources/             camera files and the lav recording, as copied off the cards
    grabs/               screenshots, photos, screen recordings
    work/                caches and per-stage state (safe to delete)
    out/                 deliverables (below)
```

## What comes out (`out/`)

| file | what |
|---|---|
| `<job>.mp4` | the episode, 2560x1440 30 fps H.264, AAC 256k, -14 LUFS |
| `<job>.en.srt`, `.en.vtt` | captions on the output clock, glossary-corrected: upload these to YouTube |
| `youtube.md` | title options, description with links and "In this video:" chapters, tags, thumbnail words (Grok-written when a key is set) |
| `thumbnail-1..3.jpg` | 1280x720 candidates: ride frame, face, big words |
| `transcript.md` | the transcript on the master clock, for placing grabs |
| `preview/*.jpg` | layout stills at every overlay, over the real ride frame |
| `contact-sheet.jpg` | one frame every ~20 s of the finished video |
| `<job>.otio` | cut list for Kdenlive or Resolve touch-ups |
| `report.md` | what was kept, what is on screen when, warnings, stage timings |
| `log.txt` | the run log |

## job.yaml

```yaml
show: update-from-the-forest
episode: 20
title: "Experience Workspace / adaptTo() / DC & Munich UG's"   # "EP 20: ..." on the title card
date: 2026-09-06
status: ready              # draft | ready (the queue only takes ready jobs)
hosts: [tad]               # lower thirds, from show.yaml people

pace: natural              # raw: keep everything | natural: pauses > 2 s cut to 0.9 s | tight: > 0.8 s to 0.35 s
trim: {start: auto, end: auto}   # auto skips "GoPro, start recording" chatter; or a time / a phrase

captions: {burn_in: false} # true draws them into the video; SRT/VTT are written either way

inserts:
  - file: grabs/sunset-bridge.jpg
    at: "my entire family moved to Florida"   # a phrase you say...
    duration: 6
    size: medium           # small | medium | large | full
    position: left         # left | center | right | bottom-left | bottom-right
  - file: grabs/ew-screen-recording.mp4
    at: "06:54"            # ...or a time on the master clock (as in out/transcript.md)
    until: "more to come on that"    # sticky: up until this phrase/time
    size: large
  - card: {style: title, lines: ["Let's talk adaptTo()!!", "https://adapt.to/2026"]}
    at: "it's my favorite conference"
    duration: 7
  - card: {lines: ["AEM Meetup Munich", "Thu 1 Oct 2026 · 18:00 CEST"]}   # boxed panel
    at: "Munich"
  - file: grabs/munich.jpg
    about: "the Munich meetup announcement"   # no `at`: the AI places it (or a text match on `about`)

links: [https://www.aemdev.org/en/meetups/20261001-aem-meetup-munich]   # into the description
notes: "First episode from Florida..."    # context for the AI-written title/description/chapters

fetch:                     # optional: pull footage with rclone before anything else
  sources: "onedrive:_video/2026-09-06 Update from the Forest/sources"

glossary: [Clearwater, Starkey Wilderness Park]   # spell these right (added to the show's)
fixes: {"adapt to": "adaptTo()"}                   # transcript corrections (added to the show's)

# any show setting can be overridden per episode:
music: {intro_seconds: 60}
ai: {provider: cursor}
```

Phrases are matched fuzzily and in order: the second grab that says "Munich" finds the next
mention after the previous grab. `vf job check` lists the closest matches for a phrase it
cannot find.

## show.yaml

The forest show file is the reference; every key has a default. The parts you will touch:

- `people`: names and titles for lower thirds.
- `pip.slots`: face windows as canvas fractions; the first face camera takes slot 1, a guest's
  camera slot 2. `edge: rough` imitates Premiere's Roughen Edges. `face_lift` brightens a
  backlit face.
- `background`: `zoom: 1.2, cx: 0.56` crops in to hide the handlebar on the chest-mounted POV.
- `intro`: a clip and the sound effects on it (rendered once per canvas size and cached).
- `logo_bug`, `title_card`, `lower_third_seconds`, `fonts`, `colors`.
- `music`: bed under the first `intro_seconds` and the last `outro_seconds`, at `level_db`
  under speech and `open_db` where nobody talks.
- `audio.chain`: `light` for lav mics (high-pass, gentle denoise, compressor, de-ess); a source
  file named like `*esv2*` or `*enhanced*` (Adobe Podcast output) is taken as already clean.
- `transcribe.model`: `large-v3-turbo` (default), `distil-large-v3` or `medium.en` for speed.
- `ai.provider`: `cursor`, `claude`, or `grok` for cut-in placement and YouTube packaging; leave null to
  use the template. `ai.style` says what the show is and how its packaging reads (house format,
  title asides); the prompts themselves are show-agnostic. `ai.proofread: true` has the model fix
  misheard names and terms in the transcript before captions (see below).

## AI: Grok writes the titles and places the grabs

Shows pick an AI provider in show.yaml; Update from the Forest uses **Cursor** (`ai: {provider: cursor,
model: grok-4.7}`, the Grok Build SDK `cursor-sdk`). Those calls bill the included Cursor pool, the
same as the IDE. Claude works the same way with `provider: claude`. The paid xAI API remains
available as `provider: grok`.

| step | when | what the model gets | what it decides |
|---|---|---|---|
| proofread (stage `transcribe`, opt-in) | after transcription | numbered sentences, glossary, people, notes, links | misheard words to fix: sentence, exact old words, new words |
| prep (stage `place`) | before the edit, only if needed | numbered sentences on the output clock with what is already on screen, host notes, each unplaced grab's picture (screen recordings: a still) and `about:` | the on-screen title when `title:` is empty; for every cut-in without `at:`, the sentence it belongs to (`moment`) or the stretch of talk it illustrates (`topic_span`) |
| metadata (stage `deliver`, or `vf job package`) | after the plan | past episodes from `examples.yaml`, host notes, links, section cards and cut-ins with their times, transcript on the output clock | 3 title options, description in the show's voice, chapters, tags, thumbnail words |

**Placement.** The model says *which sentence* a grab belongs to; Python decides *when* it shows.

- The place stage builds the real timeline first (`plan.build_base`: trims, pace cuts, intro, title
  card, lower thirds, every cut-in with `at:` including its `until:`), so the model reads lines like
  `[S41 02:45-02:51] ...` and `[S64 09:31-09:38 BUSY: card "Let's talk adaptTo()!!"] ...` in the
  finished video's times, only for the talk the episode keeps (no "GoPro, start recording").
- It answers with sentence numbers: `moment` when you say or point at what the grab shows, or
  `topic_span` (first and last sentence of the discussion) when nothing you say names it, like Ep20's
  checks-panel screenshot.
- `plan.schedule` then places them, deterministically: moments first, at their sentence if that is
  clear, else the nearest clear start from 1.5 s before to 25 s after (later preferred: seconds early
  gives the grab away). Topic spans next: the first start inside the topic that comes after the
  cut-in listed before it, ends before the one listed after it, and leaves 8 s of air (0.4 s if the
  topic is crowded). A sticky cut-in (`until:`) can start later but never ends later. Cut-ins with
  `at:` never move; an overlap there is only warned about.
- Phrase anchors (`at: "the Munich meetup"`) search forward from the previous cut-in *with* `at:`,
  so an AI pick can never push a later phrase past the mention you meant.
- Picks are cached in `work/placed.json` per grab, by what it shows (file, size, date, `about:`,
  card text, `src_in`), not by its place in the list. Pin one grab, add one, reorder them or change
  a duration, and only new grabs are asked about. Picks are stored on the master clock, so a new
  pace or trim needs no new call either. `vf job place <job> --force` asks again about all of them.
- `vf job place <job>` runs through the plan and prints every cut-in's screen time, master time,
  who placed it and why. `--pin` writes the AI's picks (and its on-screen title, if `title:` was
  empty) into job.yaml as fixed `at:` times, keeping your comments and layout; the old file goes to
  `job.yaml.bak`, and `--dry-run` shows the changes first. A pinned job needs no AI and survives a
  deleted `work/`.

**Packaging.**

- The voice comes from `shows/<show>/examples.yaml`: titles, descriptions and chapter lists of past
  episodes, newest first, built from the playlist with `vf show examples`, plus `ai.style` in
  show.yaml. Only episodes published before the job's `date` are shown or counted, so rebuilding
  an old episode never hands the model its own published description, and its length target is the
  median of the earlier description bodies (chapter lines and the show footer left out).
- Section cards on screen are listed with their times, and chapters start at them when they mark a
  new topic (Ep20's adaptTo() chapter starts at the "Let's talk adaptTo()!!" card).
- Chapters are made YouTube-valid after the call (first at 0:00, at least 10 s apart, none past the
  end) and land in `youtube.md` under "In this video:", the way the published descriptions do it.
- `vf job package <job>` writes `out/youtube.md` from the plan alone, so you can read and redo the
  packaging without a render (`--force` asks the model again). The final deliver step reuses it
  until the plan, the transcript, the links, the notes or the show's AI settings change.

**Proofreading** (`ai.proofread: true`, off by default). After transcription, the model lists
misheard names and terms ("an experienced workspace page" -> "Experience Workspace"); a fix applies
only where the words still read as quoted, and keeps the words' timing. Every change is listed in
`out/proofread.md`; a wrong one is undone with a `fixes:` entry or by turning it off. Fixes are
cached in `work/transcript.proofread.json`. On Ep20 it found four, all right, and left alone the
ones it was unsure of.

**Without a key** the job still finishes: unplaced cut-ins try a text match of `about:` against the
transcript (and are skipped with a warning if it fails), the title card shows "EP n" alone, and
`youtube.md` comes from a template built from your notes and links. Once a key is present, the AI
steps run again by themselves.

**Cost:** one prep call and one metadata call per episode (plus one proofread call if on), 60-110 s
each. On `provider: cursor` that draws from the included Cursor pool. Transcription stays local
(`faster-whisper`). Images that a provider rejects are retried without images, and the error is
logged.

### Setting up the key

The default path uses a Cursor user API key (`CURSOR_API_KEY`), which bills the included Cursor
pool. Put it in the repo's gitignored `.env` on every box that runs jobs (`.env.example` shows the
format):

```bash
# on fw13 and on baymax, in ~/git/treeves/videofabriik
cp .env.example .env && $EDITOR .env        # CURSOR_API_KEY=cursor_...
uv run vf show ai-check                     # one tiny call: proves key, model and SDK
```

Then the verification job: Ep20 with no title and every grab described only in words.

```bash
uv run vf job check 2026-09-06-ep20-ai      # should say "AI: cursor (grok-4.7) writes the packaging and
                                            #  the on-screen title and places 7 cut-ins"
uv run vf job place 2026-09-06-ep20-ai   # ~2 min: Grok titles it and places the grabs; prints the table
uv run vf job package 2026-09-06-ep20-ai # ~1 min: youtube.md from the plan
uv run vf job run 2026-09-06-ep20-ai     # render + deliver (~25 min on baymax; reuses the packaging)
cat ~/videofabriik-jobs/jobs/2026-09-06-ep20-ai/out/youtube.md
```

The published cut put the grabs at about 0:27, 2:48, 4:35, 4:52 and 6:09 (sunset, robots, two
Workspace screenshots, the chat-harness recording), then 9:40 and 9:58 (audience, Berlin ride), on
the output clock. Placements within a sentence or two of those are a pass, with no overlap warnings.

## How the cameras line up

Discovery decides roles without being told: audio-only files are the master (the lav);
GoPro chapters (`GH010534`, `GH020534`, ...) join into one recording; a camera that sees a
large person most of the time is the face camera; the rest is POV. `sources:` in job.yaml
overrides any of it.

Sync cross-correlates each camera's microphone against the lav: a coarse pass on loudness
envelopes finds the offset anywhere in the take, then five 20-second windows of band-passed
audio pin it to a millisecond and fit the clock drift between devices (Ep20's GoPro ran
70 ppm slow against the recorder: 55 ms over the ride, corrected).

## Running it elsewhere

`~/.config/videofabriik/hosts.yaml` (example in `scripts/hosts.example.yaml`) names the boxes.
`vf job push` rsyncs the job (without `work/`) and the show kit, then starts `vf job run`
under `systemd-run --user` at the host's `nice` level, so it survives the SSH session and
yields the CPU to anything else on the box. One-time setup on a new box:

```bash
git clone https://github.com/treeves/videofabriik ~/git/treeves/videofabriik
cd ~/git/treeves/videofabriik && bash scripts/bootstrap.sh
```

For a box that should take jobs on its own every night, install the user timer:

```bash
cp scripts/systemd/vf-queue.* ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now vf-queue.timer
loginctl enable-linger $USER
```

The queue runs every `status: ready` job that has not delivered, or whose job.yaml changed
since it did. A job folder holds a lock while it runs, so two runners never collide.

For footage that lives in OneDrive, configure rclone once per box (`rclone config`, or
`rclone authorize onedrive` on a machine with a browser and paste the token into the box's
config) and set `fetch:` in the job.

## Reruns are cheap

Every stage records a hash of what it read. Change a grab's `at:` and rerun: discovery, sync,
transcription and audio are skipped, and render re-encodes only the 45-second chunks the grab
touches, then rejoins everything by stream copy.

## What it copies from the Premiere projects

From `2026-06-30 UFTF.prproj` and the Ep18 template inside the 2026-09-06 folder:
2560x1440 sequences; the POV camera full frame and the face camera as a rough-edged PiP with
drop shadow; `glitch-intro3.mp4` (first 5.84 s) with the four glitch hits at 0, 1.2, 3.37 and
4.57 s; `townsend-trancebeat.mp3` under the opening ~90 s and the last ~12 s; `logo-square.png`
as a corner bug; the "UPDATE FROM THE FOREST / EP n: ..." title bottom left; "TAD REEVES /
PRINCIPAL ARCHITECT" under the face window; grabs and photos cut in with glitch transitions;
"SL CLEAN STRAIGHT HDR" on the face camera (approximated by the face lift). Toko MOGRT
animations are not reproduced; the glitch in/out is ffmpeg's (RGB split, jitter, noise).

## Proof run: Ep20 rebuilt on baymax (2026-12-31)

The 2026-09-06 footage (GoPro HERO9 4K POV `GH010534.MP4`, the face camera `GX010535(1).MP4`, the
lav `Update from forest - audio.m4a`) was copied to baymax over the tailnet (6.6 GB in 3:47) and the
job ran there end to end with `vf job push`. The cut-ins were stand-ins cut from the published
master and placed at the moments the published cut used them, mostly by phrase.

| stage | baymax (Ryzen 5 PRO 5650U, 6c/12t) |
|---|---|
| discover | 28 s (POV and face told apart by person size: 0.00 vs 0.80 of the frame) |
| sync | 3 s (POV +20.971 s, -70 ppm; face +25.785 s, +3.8 ppm; same values as on fw13) |
| transcribe | 306 s for 13.8 min (large-v3-turbo, batched, 6 threads) |
| plan, graphics, audio | 95 s |
| render | 21 min (12.5 min of 1440p, 16-17 fps, one chunk at a time) |
| deliver | 47 s (captions, thumbnails, contact sheet, OTIO, output checks) |

Total about 31 minutes of machine time for a 12.5-minute episode, with nobody touching it. The
result matches the published Ep20's structure: glitch intro, title card, lower third, rough-edged
face PiP over the ride, every cut-in at its moment, the music bed in and out. Differences from the
published cut: `pace: natural` removed 25 s of pauses (the published cut kept the take whole); the
POV in the published cut was a little more zoomed; Toko MOGRT animations are replaced by ffmpeg
glitches. The delivered file: 4.07 GB at 43.5 Mb/s (CRF 22), audio and video both 748.23 s,
-14.01 LUFS integrated, -2.26 dBTP true peak.

Lessons that are now defaults: thread every scale filter (single-threaded swscale cost 5x), x264
`veryfast` (13x quicker than `medium` at the same size on this footage), one chunk at a time
(parallel chunks oversubscribe), a limiter after loudnorm (AAC adds peaks).

### AI check on Ep20 (grok-4.7 through the Cursor pool, on baymax)

`2026-09-06-ep20-ai` has no title and seven grabs described only in words. Placements against the
published cut, on the output clock:

| grab | published | v1 (2026-12-31) | v2 (2027-01-01) |
|---|---|---|---|
| sunset (new home) | 0:27 | 0:26 | 0:26.2 |
| robots ("ordering the clankers around") | 2:47 | 2:45 | 2:45.6 |
| DA editor screenshot | 4:35 | 4:34 | 4:34.7 |
| checks panel screenshot (never mentioned) | 4:52 | 5:41 | 4:52.7 |
| chat-harness screen recording | 6:09 | 6:08 | 6:08.4 |
| adaptTo() audience | 9:40 | 9:39 | 9:39.0 |
| Berlin ride | 9:58 | 9:52 | 9:52.4 |

v1 had the model write seconds, with keep-clear windows guessed on the master clock. v2 has it name
sentences on the real timeline and schedules them in Python: the checks panel is a `topic_span`
over the Experience Workspace talk, so it lands 8 s after the DA editor closes, as in the published
cut; the audience photo's cue ("So, adaptTo()", 9:28) sits under the fixed "Let's talk adaptTo()!!"
card, so it follows the card. No overlap warnings. Three things the live runs taught, now in the
prompt or the scheduler: a grab nothing in the talk names is a `topic_span`, never a `moment`; a
topic span covers the whole discussion, not its tail; a moment moves at most 1.5 s earlier.

On-screen titles vary by run ("DC meetup / Experience Workspace / adaptTo() / Munich"; published:
"Experience Workspace / adaptTo() / DC & Munich UG's"). Packaging: a short lead and a "Discussing:"
list with all four links on the right bullets, chapters from 0:00 with adaptTo() at the card, titles
like "Adobe Experience Workspace: kind of like DA 2.0! (from a Florida trail)". Pinning: `--pin`
wrote all seven times and the title into job.yaml; the rerun made no AI call and put every grab at
the same time, and the unpinned file reused all seven cached picks.
