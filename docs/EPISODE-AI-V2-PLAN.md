# Episode AI v2: Architecture & Implementation Plan

Status: **Implemented** on branch `episode-ai-v2` (2027-01-01); see "As built" at the end and
docs/EPISODES.md for the user-facing description. Proposed by Grok (via Cursor / Grok Build).

## Goals & Constraints

Keep everything that worked in PR #1 (sentence-level timing, fragment rejoining, fast `vf job package`
iteration, Cursor-pool execution), while fixing the structural cracks exposed by the Ep20 proof run:

1. **Accurate, zero-overlap cut-in placement** — including grabs that illustrate a topic rather than a
   single spoken sentence (e.g. Ep20's `checks panel`, which missed by 49 s).
2. **One source of truth for clocks and busy windows** — eliminate duplicated trim/title/anchor math.
3. **Human-in-the-loop stability** — pinning one grab in `job.yaml` must not invalidate and re-roll the
   rest of the episode's AI placements.
4. **Show-agnostic engine + faithful packaging** — move show voice/format rules out of `ai.py` into
   `show.yaml`, align chapters with section cards, and fix cache/data-leak bugs.
5. **No extra paid API spend** — keep `provider: cursor` (`grok-4.7` on the included Cursor pool) as the
   show default and keep transcription local (`faster-whisper`). Do not pass `system_prompt` on
   `cursor-sdk` (gated on this Cursor account). Keep `claude` and `grok` adapters working.

---

## Problems in Current `main` (`823cb6f`)

| Area | File / Symbol | Current Issue |
|---|---|---|
| Duplicated clock math | `episode/ai.py:_body_and_keep_clear` | Runs *before* `plan`, so it approximates title card and fixed cut-in windows on the master clock. Ignores `job.trim.start`, `pov_cov` trimming, `tighten()` pause cuts, and `ins.until` (a 110 s sticky screen recording is only marked busy for `ins.duration`). |
| Raw-float placement | `episode/ai.py:Placement` | LLM emits raw `at: float`, which can drift off sentence starts, land in cut pauses, or collide with overlays. Unmentioned topic grabs force the model to guess a single point in a multi-minute section. |
| Fragile collision patch | `episode/plan.py:_clear_spot` | Only shifts *later* (up to 25 s). Gives up and leaves overlaps before long recordings; for sticky (`until:`) grabs, `t1 = max(t1, t0 + 2.0)` can silently overshoot `until:`. |
| Anchor pollution | `episode/plan.py:build` | `prev = m` advances on auto-placed inserts too. A late auto placement can push a subsequent fixed `at: "phrase"` anchor past its intended mention. |
| Unstable placement cache | `episode/job.py:stage_place` | Hashes `[inserts[i] for i in need]`. Adding `at:` to pin 1 grab shrinks `need` and invalidates/re-rolls the other 6 grabs + title. Changing a fixed `at:` does *not* bust `place` even though it changes `keep_clear`. |
| Stale packaging cache | `episode/job.py:package` | Hashes `transcript.json`'s `st_size` instead of content; same-length edits don't bust cache. |
| Show leak & length leak | `episode/ai.py:PREP_SYSTEM`, `META_SYSTEM`, `_typical_length` | Prompts hardcode `"mountain-bike ride"` and `"Discussing:"` bullets. `_typical_length()` omits the `date < cutoff` filter (leaking Ep20 into its own benchmark) and includes chapter lists/footers in the median. |
| Human/AI transcript skew | `episode/transcribe.py:write_markdown` | Writes ~30 s Whisper `tr.segments` for humans while `ai.py` uses word-timed `sentences()`. |
| Silent image fallback | `episode/ai.py:prep` | `except Exception:` drops all images on *any* error (including transient network failures) without logging. |
| Tempdir leak | `llm/cursor.py:CursorProvider` | `tempfile.mkdtemp(prefix="vf-cursor-")` is never cleaned up. |

---

## Target Design

### 1. Invert `place` and `plan`: `base_timeline` → `place` → `schedule`

Split `plan.build()` into two clean, deterministic functions so `place` runs against the real timeline:

1. **`plan.build_base(ep, media, sync, tr, intro) -> BaseTimeline`** (zero AI):
   - Computes `start`/`end` (`slate_bounds`, `job.trim`, `pov_cov`), `tighten()` → `pieces` (exact `m2o` / `o2m` mapping), `intro_dur`, `body_start`, `duration`, `pip_rects`, `speech`, `captions`.
   - Places `title_card` timing (using placeholder or `job.title`; `screen_title` text is filled later), `lower_third`, `logo_bug`, and `music`.
   - Resolves **all explicitly anchored (`at:` given) inserts** in list order (including `until:`) using `prev` that advances *only* on fixed inserts. Records exact occupied intervals `busy: list[BusyWindow]` on the **output clock**.
2. **`stage_place`** (AI, runs only if `not job.title.strip()` or unplaced inserts exist):
   - Reads `BaseTimeline` (output clock) + kept sentences.
   - `_body_and_keep_clear()` is deleted — there is only one source of truth for kept speech and busy windows.
3. **`plan.finalize(ep, base, placed, screen_title) -> EditPlan`** (deterministic):
   - Schedules auto-placed cut-ins into free intervals on `base`'s output clock (see §2).
   - Applies `screen_title` to the title card overlay lines, merges overlays + SFX cues, and writes `work/plan.json`.

Keep CLI ergonomics intact: `STAGES` can either insert `"timeline"` before `"place"` (`discover -> sync -> transcribe -> timeline -> place -> plan -> ...`) or compute `base_timeline.json` inside `timeline` so `--until plan` still works identically for users.

---

### 2. Sentence-ID Grounding + Deterministic Interval Scheduler

Stop asking the LLM to copy floats and resolve overlap geometry. Let the LLM express **editorial intent**
and let Python solve the interval geometry.

#### Sentence representation (shared)
Move `sentences()` into `src/videofabriik/episode/transcribe.py`:

```python
class Sentence(BaseModel):
    id: int        # S0, S1, ...
    start: float   # master-clock seconds
    end: float
    text: str
```

In `prep()`, map kept sentences onto `BaseTimeline`'s output clock and tag any sentence overlapping a
fixed busy window inline:

```text
[S00 00:06-00:13 BUSY: title card] Hi there. Welcome to Arbory Digital Update from the Forest.
[S03 00:26-00:31] My entire family moved to Florida this past month.
...
[S64 09:31-09:38 BUSY: card "Let's talk adaptTo()!!"] It's my favorite conference.
```

#### Structured schema (`Placement`)
Replace raw `at: float` with discrete sentence IDs and explicit placement mode:

```python
class Placement(BaseModel):
    index: int = Field(description="the cut-in's index from the list")
    mode: Literal["moment", "topic_span"] = Field(
        description="'moment' when tied to a specific sentence; 'topic_span' when illustrating a section"
    )
    sentence_id: int = Field(description="start sentence ID (e.g. 3 for S03)")
    end_sentence_id: int | None = Field(
        default=None,
        description="for topic_span, last sentence ID of the relevant section; null for moment",
    )
    reason: str
```

Also emit explicit prompt guidance:
- Use `mode: "moment"` when the speaker directly says/mentions what the grab shows.
- Use `mode: "topic_span"` when the grab illustrates a broader topic without an exact spoken cue
  (e.g. a UI screenshot of a feature discussed over 60–120 s).

#### Deterministic interval scheduler (`plan.py`)
Replace `_clear_spot()` with a clean interval solver over free gaps on `[body_start, body_end - 0.5]`,
with configurable `min_gap = 0.4` (hard clearance) and `breath = 8.0` (preferred spacing between cut-ins):

- Fixed overlays (`title`, `card`, `image`, `video`) initialize the occupied list.
- Process auto cut-ins in two passes (respecting list order for tie-breaking):
  1. **`moment` placements first:** target `t_pref = sentence[sentence_id].out0`.
     - If `[t_pref, t_pref + dur]` is free, place it there.
     - Otherwise search **both directions** within a window (e.g. up to `-4s` earlier and `+25s` later) for the nearest non-overlapping slot, picking the smallest `|t0 - t_pref|` (breaking ties slightly in favor of after `t_pref`).
     - For `sticky` (`until:`) inserts, clamp `t0` so `t1 - t0 >= 2.0` and never move `t1` past `until` (warn if impossible).
  2. **`topic_span` placements second:** constrain search to `[out0(start_id), out1(end_sentence_id)]`
     (further bounded by the already-placed neighbor cut-ins in list order when consistent).
     - Find all free gaps inside that span large enough for `dur`.
     - Pick the start time that maximizes breathing room from surrounding overlays while staying near the first open beat after the previous grab (e.g., `prev_end + breath`, clamped into the free gap).
     - In Ep20, `checks panel` (`topic_span` over Experience Workspace between `DA editor` at 4:34–4:44 and `chat harness` at 6:08) lands cleanly around ~4:52–4:55 by construction instead of drifting to 5:41.
- Warn only when no non-overlapping slot exists in the search window.

---

### 3. Incremental Placement Cache, `vf job place --pin`, and Honest Cache Keys

1. **Per-insert stable caching in `work/placed.json`:**
   - Compute a content fingerprint per insert (`_insert_key(ins, ep)` hashing `file` mtime/size, `about`, `card`, `src_in`, `until`, `duration`).
   - When `stage_place` runs without `--force`, reuse cached placements from `work/placed.json` for inserts whose fingerprint, transcript hash, and nearby busy windows are unchanged.
   - Only ask the LLM for **missing or changed** unplaced inserts (or `screen_title` if missing). Pinning `inserts[3]` in `job.yaml` no longer re-rolls the other 6 grabs.
   - Include fixed busy windows (`base_timeline` hash) in `stage_place`'s cache key so moving an explicit `at:` *does* re-check affected placements.
2. **Pinning command (`vf job place <job> --pin`):**
   - Optional explicit command that writes the accepted `screen_title` (if `title:` was empty) and resolved master-clock `at:` values (as `"MM:SS"` or quoted short anchor phrases) from `work/placed.json` back into `job.yaml` (preserving comments/layout or writing cleanly with a backup / `--dry-run` preview).
   - Once pinned, `work/` is truly safe to delete without losing human-approved timings.
3. **Honest `package()` cache key:**
   - Hash `transcript.json`'s actual bytes (or SHA-1), never `st_size`.
   - Include `show.ai.style` (below) and `plan.json` landmarks in the key.

---

### 4. Show-Agnostic Prompts, Unified Transcripts, and Landmark-Aware Packaging

1. **Shared `sentences()` for humans and AI:**
   - Update `transcribe.write_markdown()` to write one line per `Sentence` (`[MM:SS] ...`) instead of ~30 s Whisper `tr.segments`, so humans and the LLM read the exact same lines and timestamps.
2. **Move show-specific voice out of `ai.py` into `show.yaml`:**
   - Add `style: str = ""` (or `voice: str = ""` + `format_notes: str = ""`) to `AICfg` in `src/videofabriik/episode/spec.py`.
   - Put *Update from the Forest*'s specifics (`"talking-head video podcast recorded on a mountain-bike ride; short lead + 'Discussing:' bullet list with links on each bullet"`) in `presets/shows/update-from-the-forest/show.yaml` (and mirror on baymax's live `show.yaml`).
   - Keep `PREP_SYSTEM` and `META_SYSTEM` generic to any show, injecting `ep.show.ai.style` when set.
3. **Fix `_typical_length()` data leak:**
   - Extract one `_past_episodes(ep, n)` helper that applies the `date < cutoff` filter once and strips any trailing `"In this video:"` chapter block / `description_footer` before measuring median description length.
4. **Feed section landmarks into `metadata()`:**
   - Pass planned title cards and cut-in labels with their output-clock times from `EditPlan` into `ai.metadata()`. Tell the model to align chapter starts with section title cards when they mark topic boundaries (e.g. Ep20's `"Let's talk adaptTo()!!"` card at `09:31`).
5. **Log image-drop fallback & clean up Cursor tempdirs:**
   - In `ai.prep()`, log an explicit warning if retrying without images (and only fall back when image input is plausibly rejected, or at minimum surface the original exception in the log).
   - In `llm/cursor.py`, manage the scratch `cwd` with `tempfile.TemporaryDirectory` per call (or `atexit` cleanup) so `/tmp/vf-cursor-*` directories don't accumulate.

---

### 5. Optional Opt-In: Local Caption & Transcript Proofread Pass (Cursor Pool)

Local `faster-whisper` keeps transcription free and gives accurate word timestamps, but leaves audible
proper-noun and homophone errors in captions (`"a gentic"`, `"an experienced workspace page"`,
`"hi, dear"`, `"Greg Demerson and Shashimo"`).

Add an **opt-in** post-transcribe pass (`ai.proofread: bool = False` in `AICfg`, off by default until
validated):

- Input: `glossary`, `show.people`, `job.notes`, and numbered words/sentences from `transcript.json`.
- Output schema: `list[WordPatch]` where each patch is `(word_index: int, expected_old: str, replacement: str)` (or short contiguous span `(start_idx, end_idx, replacement)`).
- Application: only apply patches whose `expected_old` matches the current token(s), preserving exact Whisper `start`/`end` timestamps (merging spans the same way `apply_fixes()` already does).
- Cached in `work/transcript.proofread.json` keyed on `raw` transcript + `glossary` + `job.notes` + `ai` config, so `place`, `plan`, captions (`srt`/`vtt`), and `package` all benefit at zero extra API cost on the Cursor pool.

---

## Implementation Sequence

Execute in small, independently testable commits on a feature branch:

1. **Commit 1 — Transcript & hygiene foundation:**
   - Move `sentences()` to `transcribe.py` and switch `write_markdown()` to use it.
   - Fix `_past_episodes()` / `_typical_length()` date-cutoff & body-only length bug.
   - Move show-specific prompt copy to `AICfg.style` + `presets/shows/update-from-the-forest/show.yaml`.
   - Fix `package()` transcript hash (`st_size` → content hash), log image-drop fallback in `ai.prep()`, and clean up `CursorProvider` tempdirs.
2. **Commit 2 — Split `plan` into `base_timeline` → `place` → `finalize`:**
   - Add `BaseTimeline` + `plan.build_base()` + `plan.finalize()`.
   - Fix `prev` so auto-placed inserts never shift fixed phrase anchors.
   - Wire `stage_timeline` / `stage_place` / `stage_plan` in `job.py` and delete `_body_and_keep_clear()`.
3. **Commit 3 — Sentence-ID `Placement` schema + deterministic interval scheduler:**
   - Update `Placement` (`mode: moment | topic_span`, `sentence_id`, `end_sentence_id`) and `PREP_SYSTEM`.
   - Implement the two-pass bidirectional / free-gap interval scheduler in `plan.py` (replacing `_clear_spot()`).
4. **Commit 4 — Incremental placement cache + `vf job place --pin` + landmark-aware `package`:**
   - Per-insert fingerprinting in `work/placed.json` so pinning one grab keeps the others.
   - Add `vf job place <job> [--pin] [--dry-run] [--force]`.
   - Pass planned title cards / cut-in landmarks to `ai.metadata()`.
5. **Commit 5 (optional) — Opt-in `ai.proofread` caption patcher:**
   - Add `AICfg.proofread`, `WordPatch` schema, timestamp-preserving patcher, cache, and unit tests.
6. **Commit 6 — Docs & Ep20 verification:**
   - Update `docs/EPISODES.md` with new Ep20 comparison table and `vf job place --pin` docs.

---

## Verification Plan

### Automated (no API key required)
- `uv run ruff check src tests`
- `uv run pytest -q`
- Add unit tests covering:
  - `build_base()` fixed-anchor `prev` isolation (late auto placement cannot break a later fixed phrase anchor) and `until:` busy-window accuracy.
  - Interval scheduler: bidirectional `moment` avoidance, `sticky` (`until:`) never overshooting end, `topic_span` spacing between neighboring grabs without overlap.
  - Incremental `stage_place`: adding `at:` to 1 of 3 auto inserts reuses the other 2 without calling the LLM.
  - `_past_episodes()` / `_typical_length()` excluding `date >= ep.job.date` and stripping chapters/footer.
  - `package()` cache invalidation on same-length transcript edit.
  - `write_markdown()` emitting sentence-level lines matching `sentences()`.
  - (If Commit 5 included) `WordPatch` rejecting mismatched `expected_old` and preserving timestamps.

### Live verification on `2026-09-06-ep20-ai` (Cursor pool, baymax or fw13)
```bash
uv run vf show ai-check
uv run vf job check 2026-09-06-ep20-ai
uv run vf job run 2026-09-06-ep20-ai --until plan --force place
uv run vf job package 2026-09-06-ep20-ai --force
```

**Success criteria on Ep20:**
- Zero overlap warnings and zero sticky overshoots in `out/log.txt`.
- All 6 spoken-cue grabs stay within a sentence (~1–6 s) of the published cut (`0:27`, `2:47`, `4:35`, `6:09`, `9:40`, `9:58`).
- `checks panel` (`topic_span`) lands cleanly inside the Experience Workspace section between `DA editor` and `chat harness` (near `4:52`, rather than `5:41`).
- `out/youtube.md` aligns the `adaptTo()` chapter with the `"Let's talk adaptTo()!!"` card (`09:31`) and stays within the show's voice/length without leaking Ep20's published description.
- Pinning one grab in `job.yaml` and re-running `--until plan` makes **0** LLM calls for the remaining grabs.

---

## As built (2027-01-01)

Everything above is in, verified on `2026-09-06-ep20-ai` on baymax (results table in
docs/EPISODES.md: all seven grabs within 6 s of the published cut, checks panel at 4:52.7, zero
overlap warnings, adaptTo() chapter at the card, pinning makes no further calls). Where it differs
from the plan, and why:

- **No `timeline` stage.** `stage_place` calls `plan.build_base()` in memory when it needs the model;
  `stage_plan` calls `plan.build()` = `finalize(build_base(...))`. The stage list and `--until`
  are unchanged for users.
- **Cache by content, not index.** `placed.json` keeps a pool of picks keyed by `ai.insert_key()`
  (file, size, mtime, `about`, card, `src_in`). Reordering or inserting grabs reuses picks as well as
  pinning does. Fixed `at:` values and the title card are deliberately *not* in the key: the model
  picks by content and the scheduler moves picks off whatever is on screen, so a moved fixed
  cut-in reruns only `plan`. Picks store master-clock times (plus the sentence IDs for the log).
- **Scheduler look-back is 1.5 s, not 4 s.** On Ep20 the audience photo's cue sits 3 s before a fixed
  section card; a 4 s look-back put it ahead of the card. Later stays preferred (cost 1.5x for
  earlier). Moves under 3 s are not reported as warnings.
- **Topic spans are bounded by the neighbours in list order** (start after the one listed before,
  end before the one listed after) whenever that leaves room, then take the first start with 8 s
  of air, else 0.4 s. That is what lands the checks panel at 4:52.7 even when the model's span is
  the whole Experience Workspace talk.
- **Prompt rules added from live runs:** nothing-matched grabs are `topic_span`, never `moment`; a
  span covers the whole discussion; titles drop a topic rather than clip a name.
- **`--pin` writes where the plan put each cut-in** (after scheduling), converted to the master
  clock with two decimals, quoted, via ruamel.yaml (comments and layout kept, `job.yaml.bak`).
- **Proofread patches are (sentence, old words, new words)** rather than word indices: easier for the
  model to get right; the code finds the words inside that sentence and applies them only if they
  still match. A different word count shares the span's time out by length. Ships off; on Ep20 it
  made four correct fixes in ~90 s.
- **AI stage keys include whether credentials are present**, so a job that ran keyless reruns its AI
  steps once the key appears. `--force <stage>` also bypasses that stage's own cache.
