# Editing guide: how videofabriik should cut a social-media montage

This guide is the creative direction the planner follows, and the research behind it. It complements
[DESIGN.md](DESIGN.md), which covers the machinery. Written 2026-12-31 after the first Shorts came
out too slow for a many-clip montage.

**Scope note:** Tad's two reference edits (trains, BOOM BOOM BOOM) are long-form, 5-minute videos with
a deliberately relaxed rhythm. They still shape the full-song `story` preset. **They do not shape
Shorts.** Shorts follow the short-form guidance below.

---

## 1. What a highlights Short has to do

The message for test-project-1 is: **"Here are the things we did in Germany & Austria."** Each shot
is one highlight, and the montage reads as a list of experiences, not a continuous story. That
gives four jobs:

1. **Stop the scroll in the first 1–2 seconds.** The sources converge on a hook within the first
   1–2 s, with the point landed by 3–5 s, because completion rate is the main signal Shorts are
   ranked on. Open on the most striking motion shot, cut on the music's downbeat, and never start
   with a slow establishing shot.
2. **Change the picture every ~1–4 seconds, with variation.** Guides cite one cut every 2–4 s for
   high-performing Shorts and 5–7 visual changes per 10 s. They also warn that a fixed fast tempo
   (every shot ~0.7 s) turns into a noticeable pattern. Holding for 2–3 beats before a burst makes
   the next cut land harder.
3. **One highlight per activity.** Viewers should see many different things, not three angles of one
   moment. Cover each place (Berlin → Kufstein/Tyrol → München), and don't put near-duplicates back
   to back.
4. **Resolve, then loop.** End on a calm, resolving image rather than a fade or outro card, and land
   the payoff before about 60% of the runtime. A clean end-to-start transition helps replays.

Supporting craft points:
- **Cut on accents and motion peaks, not just any beat.** Beat alignment is the foundation; the
  rhythm should still progress (setup → acceleration → release → pause → payoff).
- **Text helps muted viewers.** A title in the first seconds ("Germany & Austria 2026") and short
  place labels make "things we did" explicit, kept inside the Shorts safe zone (clear of the bottom
  ~20% and the right-hand buttons).

**How firm the numbers are:** most come from vendor and marketing blogs with no published method. No
rigorous study of average shot length in Shorts or Reels turned up. Treat them as starting points
and tune them against YouTube/Instagram retention graphs once real posts exist.

## 2. Rhythm rules for Shorts (preset `short-highlights`)

At 125 BPM, 1 beat ≈ 0.48 s, 2 beats ≈ 0.96 s, 4 beats ≈ 1.92 s, 8 beats ≈ 3.84 s.

| Rule | Setting | Why |
|---|---|---|
| Typical shot | **4 beats** (one bar, ~2 s) | Inside the 1–4 s "new visual" band |
| Fast passages | **2+2** (two shots in a bar) in the loudest bars, alternating with 4, never every bar | Elastic rhythm: fast cuts with high energy, without a metronome feel |
| Longest hold | **8 beats** (~3.8 s), only in quieter bars or for a hero shot | Tad's cap: never more than 4–8 counts between cuts |
| Hook | Bar 1, 4 beats, the strongest motion shot, on the downbeat of a high-energy section | Stop the scroll |
| Slow-mo hero shots | On 4- or 8-beat slots, never 2 | Slow-mo needs time to read |
| Closer | Last slot prefers a calm, resolving shot | End on a feeling, invite the loop |
| Every cut | On the beat grid; phrase starts (every 4 bars) always cut | Sync, and respect for musical structure |

Full-song `story` (long-form) keeps the rules measured from Tad's edits: 1–2 bar shots, hard cuts,
cuts led by downbeats.

### First result (test-project-1, Lone Digger, 16 bars)

| | Before (`story` rules on a Short) | After (`short-highlights` + brief) |
|---|---|---|
| Shots in 31 s | 12 | 17 (16 cuts) |
| Median shot | ~1.9 s, with four 3.9 s holds | 1.9 s: 2-beat ×6, 4-beat ×8, 8-beat ×1 |
| Opening | First clip in capture order | Cold open on the slow-mo jump (Kufstein) |
| Distinct clips | 12 | 17 of 18 (only the shaky selfie left out) |
| Close | Whatever came last | 8-beat calm hold on the train window |
| Beat sync | 100% within ±33 ms | 100% within ±33 ms (median −6 ms) |

What the first run taught us, now encoded in the planner:
- **A hook needs a clear subject doing something.** The first try scored the München Hbf crowd as
  "strongest" (sharp and busy). Letterboxed "fit" shots are now excluded from the hook, and
  slow-mo, motion and people in frame count extra.
- **Back-to-back repeats of one clip read as padding.** For highlights a repeat is a last resort
  (penalty 4.0, against 1.5 for `story`).
- **Still open:** slot lengths are set before clips are assigned, so a slow-mo shot can land on a
  2-beat slot (the TV tower) and two clips of one moment can sit back to back (Rathaus). Fixing
  that needs slot lengths and shots chosen together, or the shot-list layer below.

## 3. How we give direction to the model

Research on automatic editing splits the problem in layers. The creative decisions are made in
language; the timing is solved by an algorithm.

- **BEAT** (music-guided trailers): an energy-adaptive dynamic program over bars handles
  shot-to-music alignment, while structured text signals coordinate the creative decisions. Its
  finding: professional rhythm is elastic, "rapid cuts accompany high-energy passages while
  sustained shots span quieter bars." It rejects rigid one-shot-per-beat mappings.
- **From Shots to Stories** (L-Storyboard): it turns each shot into a structured language
  description so an LLM can do shot selection and ordering. It reports LLMs beat deep models at
  those tasks.
- **DIRECT**: a Director agent holds the editing intent and an Editor agent performs intent-guided
  shot sequencing. Hierarchical planning beat its baselines in human evaluation.
- **Audeosynth** (SIGGRAPH 2015): the classic music-driven montage paper, which frames clip
  selection and ordering against the music as a combinatorial optimization.

videofabriik follows the same split, in four layers:

```
brief.yaml ─────────────┐   (Tad's direction: message, format, pacing, structure)
                        ▼
 shot storyboard ──► shot list ──► beat-grid DP ──► render / export
 (shots in words)    (who, what, order, role)        (when exactly)
```

1. **Brief (direction):** a short YAML file per project, `work/<project>/brief.yaml`. It holds the
   message in plain words plus the knobs: format, length in bars, pacing, hook, closer, and
   one-per-activity. Built now; see section 4.
2. **Shot storyboard (understanding), `vf storyboard`:** each clip described in words by the
   project's AI backend from 4–6 timestamped frames plus metadata (capture time, GPS, slow-mo,
   measured motion, people, shake). It returns a caption, activity, place, 1–5 ratings (action,
   appeal, hook potential), highlight moments with times, and issues. Cached per provider/model.
3. **Shot list (selection and ordering), `vf shotlist`:** the backend reads the brief, the fixed
   slot grid and the storyboard, and returns a clip, role (hook, highlight, hero, closer), start
   hint, optional on-screen text and a reason for every slot. The rules it gets are this guide's
   (`SHOTLIST_SYSTEM` in `llm/base.py`). It never sets times.
4. **Beat-grid DP (timing), `vf plan`:** lays out the slot grid from the pacing rules. It follows
   `shotlist.json` when the song and grid match, choosing each pick's exact in-point near its start
   hint and the framing. Picks that can't fit fall back to the planner's own choice, with a note.
   Without a shot list it uses its own scores and the time/GPS activity clusters.

**Backends are per project.** Layers 2–3 run through one contract (`llm/base.py`: shared prompts
and Pydantic schemas). Adapters fill it, each using its vendor's own SDK: **Cursor**
(`grok-4.7`, Grok Build SDK, included Cursor pool), **Claude** (`claude-opus-5-6`, Anthropic SDK)
and **Grok** (`grok-4.7`, xAI SDK). `brief.yaml` picks one (`ai.provider`), with Cursor for
personal projects and Claude for business ones by choice, and `--provider` overrides it.
Storyboards are cached per backend, so the same footage can be compared across them.

This keeps each part doing what it's good at. The language layer makes the "what does this montage
say" decisions, which pixel statistics can't. The DP guarantees every cut lands on the music. Tad
can steer at any layer by editing the brief, pinning shots, or overriding the shot list.

## 4. The brief

```yaml
# work/test-project-1/brief.yaml
intent: >
  Highlights of what we did in Germany & Austria for adaptTo() 2026:
  Berlin, the mountains around Kufstein, trains, Munich. Fun, energetic, quick.
format: short            # short (1080x1920) | full (1920x1080)
preset: short-highlights # short-highlights | story | hype
bars: 16                 # ~31 s at 125 BPM
pacing:
  beats: [2, 4]          # normal shot lengths
  hold_beats: 8          # longest allowed shot
hook: best               # best = open on the strongest shot (cold open); first = strict chronology
closer: calm             # calm = prefer a resolving final shot
moment_gap_minutes: 3    # clips further apart in time (or >150 m) count as different activities
ai:
  provider: cursor       # cursor (Cursor pool) | grok (xAI) | claude (Anthropic)
  # model: grok-4.7      # optional override
```

`intent` is what the shot-list backend reads as the director's instruction in layer 3.

## Sources

Short-form practice:
[Kudoflix, short-form editing best practices 2026](https://kudoflix.com/blog/2026/06/26/short-form-video-editing-best-practices-for-2026/) ·
[Asendify, retention editing](https://www.asendify.co/blog/short-form-retention-editing/) ·
[Terra Market Group, hook retention](https://terramarketgroup.com/blog/short-form-video-hook-retention-best-practices-how-to-stop-viewers-from-scrolling) ·
[aiclipy, retention tips 2026](https://aiclipy.com/blog/viral-shorts-maker-ai-algorithm-hacks-2026) ·
[Fobet Media, Reel hooks](https://fobetmedia.com/instagram-reel-hooks/) ·
[Opus, Shorts length and format](https://www.opus.pro/blog/ideal-youtube-shorts-length-format-retention) ·
[Opus, TikTok length and format](https://www.opus.pro/blog/tiktok-length-format-retention-data) ·
[vidpros, clip length](https://vidpros.com/video-clip-length/) ·
[Buffer, TikTok length data](https://buffer.com/resources/longer-tiktoks-get-more-views-data/) ·
[HubSpot, short-form psychology](https://blog.hubspot.com/marketing/short-form-video-psychology)

Montage and travel-reel craft:
[CapCut, montage rhythm](https://www.capcut.com/create/music-video-pacing-emotional-montage-rhythm) ·
[Splice, clip pacing for travel reels](https://spliceapp.com/blog/mastering-clip-pacing-for-engaging-travel-reels/) ·
[FirstCut, travel highlight reels](https://firstcut-studio.pages.dev/blog/travel-highlight-reel-tips) ·
[No Film School / Larry Jordan, montage tips](https://nofilmschool.com/2014/09/larry-jordan-teaches-us-how-create-video-montage-set-music) ·
[Videomaker, music videos](https://www.videomaker.com/article/c3/17048-rocking-out-with-a-music-video/) ·
[Creative Cow, beat vs feel](https://creativecow.net/forums/thread/music-videos-edit-to-the-beat-or-lyrics-2/)

Research:
[BEAT, rhythm-elastic trailer generation (arXiv 2605.27067)](https://arxiv.org/abs/2605.27067) ·
[From Shots to Stories / L-Storyboard (arXiv 2505.12237)](https://arxiv.org/abs/2505.12237) ·
[DIRECT, intent-guided mashups (arXiv 2604.04875)](https://arxiv.org/abs/2604.04875) ·
[Audeosynth, music-driven montage (SIGGRAPH 2015)](https://i.cs.hku.hk/%7Eyzyu/publication/audeosynth-sig2015.pdf) ·
[MV-Crafter (arXiv 2504.17267)](https://arxiv.org/abs/2504.17267) ·
[VideoAgent (arXiv 2606.23327)](https://arxiv.org/html/2606.23327v2)
