"""Run an episode job, stage by stage, resumable.

    discover -> sync -> transcribe -> place -> plan -> graphics -> audio -> render -> deliver

place asks the AI which sentence (or stretch of talk) each cut-in without `at:` belongs to; plan turns
that into screen time, scheduling it into a clear spot around everything fixed.

Each stage records a key (a hash of what it read) in work/state.json. A rerun skips every stage whose
key still matches and whose outputs exist, so after an edit to job.yaml only what depends on the
change runs again; render goes further and reuses unchanged chunks. One job runs at a time per job
folder (work/.lock), so a queue on a timer cannot start a second copy of a running job.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

from .. import ffmpeg
from . import ai as ai_mod
from . import audio as audio_mod
from . import captions as cap_mod
from . import graphics as gfx_mod
from . import plan as plan_mod
from . import render as render_mod
from .discover import Media, discover
from .spec import Episode, load_episode
from .sync import Sync, sync
from .transcribe import (
    Transcript,
    WordPatch,
    apply_fixes,
    apply_patches,
    join_fragments,
    transcribe,
    write_markdown,
)

STAGES = ["fetch", "discover", "sync", "transcribe", "place", "plan", "graphics", "audio", "render", "deliver"]
VERSION = {"fetch": 1, "discover": 1, "sync": 1, "transcribe": 3, "place": 3, "plan": 4, "graphics": 2, "audio": 2,
           "render": 1, "deliver": 1}
PLACED_FORMAT = 3


class JobError(RuntimeError):
    pass


def _h(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _files_key(paths: list[Path]) -> list:
    out = []
    for p in sorted(paths):
        try:
            st = p.stat()
            out.append([p.name, st.st_size, int(st.st_mtime)])
        except FileNotFoundError:
            out.append([p.name, None])
    return out


class Runner:
    def __init__(self, job_dir: str | Path, *, jobs: int = 0, threads: int = 0, hwaccel: str = "none",
                 echo=print):
        self.ep: Episode = load_episode(job_dir)
        self.jobs, self.threads, self.hwaccel = jobs, threads, hwaccel
        self.echo = echo
        self.state_path = self.ep.work / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.is_file() else {}
        self.log_path = self.ep.out / "log.txt"
        self.keys: dict[str, str] = {}
        self.forcing: set[str] = set()    # stages asked to rerun: they also skip their own caches

    # ---------------------------------------------------------------- plumbing

    def log(self, msg: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        self.echo(line)
        with self.log_path.open("a") as f:
            f.write(line + "\n")

    def save_state(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=1))

    def fresh(self, stage: str, key: str, outputs: list[Path]) -> bool:
        s = self.state.get(stage, {})
        return s.get("key") == key and all(p.exists() for p in outputs)

    def mark(self, stage: str, key: str, seconds: float, **extra) -> None:
        self.state[stage] = {"key": key, "done": datetime.now(UTC).isoformat(timespec="seconds"),
                             "seconds": round(seconds, 1), "host": socket.gethostname(), **extra}
        self.save_state()

    def lock(self):
        lock = self.ep.work / ".lock"
        if lock.is_file():
            try:
                host, pid = lock.read_text().split(":")
                if host == socket.gethostname() and Path(f"/proc/{pid}").exists():
                    raise JobError(f"job is already running (pid {pid}); remove {lock} if that is wrong")
                if host != socket.gethostname():
                    raise JobError(f"job is locked by {host} (pid {pid}); remove {lock} if that run is gone")
            except ValueError:
                pass
        lock.write_text(f"{socket.gethostname()}:{os.getpid()}")
        return lock

    def load_json(self, name: str, model):
        return model.model_validate_json((self.ep.work / name).read_text())

    # ---------------------------------------------------------------- run

    def run(self, until: str = "deliver", force: list[str] | None = None) -> dict:
        force = set(force or [])
        if "all" in force:
            force = set(STAGES)
        self.forcing = force
        last = STAGES.index(until)
        lock = self.lock()
        t_all = time.time()
        self.log(f"== {self.ep.slug}: {self.ep.job.title or '(untitled)'} ({self.ep.show.name}) "
                 f"on {socket.gethostname()}")
        try:
            for stage in STAGES[: last + 1]:
                fn = getattr(self, f"stage_{stage}")
                t0 = time.time()
                key, outputs = fn(plan_only=True)
                self.keys[stage] = key
                if stage not in force and self.fresh(stage, key, outputs):
                    self.log(f"-- {stage}: up to date")
                    continue
                self.log(f"-- {stage}")
                extra = fn(plan_only=False) or {}
                self.mark(stage, key, time.time() - t0, **(extra if isinstance(extra, dict) else {}))
                self.log(f"   {stage} done in {time.time() - t0:.0f}s")
            self.log(f"== finished in {(time.time() - t_all) / 60:.1f} min")
            return self.state
        except Exception as exc:
            self.log(f"!! failed: {exc}")
            with self.log_path.open("a") as f:
                f.write(traceback.format_exc() + "\n")
            raise
        finally:
            lock.unlink(missing_ok=True)

    # ---------------------------------------------------------------- stages
    # Each stage, called with plan_only=True, returns (key, outputs) without doing work.

    def stage_fetch(self, plan_only: bool):
        """rclone copy from the job's `fetch:` remotes into sources/ and grabs/ (no-op without them)."""
        f = self.ep.job.fetch
        key = _h(VERSION["fetch"], f.model_dump())
        marker = self.ep.work / "fetched.json"
        if plan_only:
            return key, [marker] if (f.sources or f.grabs) else []
        from .fetch import rclone_copy

        got = {}
        for remote, dest in [(f.sources, self.ep.sources_dir), (f.grabs, self.ep.grabs_dir)]:
            if remote:
                got[remote] = rclone_copy(remote, dest, f.include, log=lambda m: self.log(m))
        marker.write_text(json.dumps(got, indent=1))

    def stage_discover(self, plan_only: bool):
        ep = self.ep
        files = [p for p in ep.sources_dir.iterdir() if p.is_file()] if ep.sources_dir.is_dir() else []
        key = _h(VERSION["discover"], _files_key(files), ep.job.sources.model_dump())
        out = ep.work / "media.json"
        if plan_only:
            return key, [out]
        media = discover(ep, log=lambda m: self.log(m))
        out.write_text(media.model_dump_json(indent=1))
        for w in media.warnings:
            self.log(f"   warning: {w}")
        self.log(f"   master audio: {media.master}{' (enhanced)' if media.enhanced else ''}; "
                 f"background: {media.pov}; faces: {', '.join(media.faces) or 'none'}")

    def stage_sync(self, plan_only: bool):
        key = _h(VERSION["sync"], self.keys["discover"])
        out = self.ep.work / "sync.json"
        if plan_only:
            return key, [out]
        media = self.load_json("media.json", Media)
        res = sync(self.ep, media, log=lambda m: self.log(m))
        out.write_text(res.model_dump_json(indent=1))
        for w in res.warnings:
            self.log(f"   warning: {w}")

    def stage_transcribe(self, plan_only: bool):
        ep, cfg = self.ep, self.ep.show.transcribe
        raw = ep.work / "transcript.raw.json"
        out = ep.work / "transcript.json"
        md = ep.out / "transcript.md"
        proof = ([ep.show.ai.provider, ep.show.ai.model, ep.job.notes, ep.job.links,
                  sorted(p.name for p in ep.show.people.values()), ai_mod.ai_ready(ep)]
                 if ep.show.ai.proofread else None)
        key = _h(VERSION["transcribe"], self.keys["discover"], cfg.model_dump(), ep.show.glossary, ep.show.fixes, proof)
        if plan_only:
            return key, [out, md]
        media = self.load_json("media.json", Media)
        master = media.rec(media.master)
        raw_key = _h(master.files, cfg.model, ep.show.glossary)
        meta = ep.work / "transcript.raw.key"
        if not (raw.is_file() and meta.is_file() and meta.read_text() == raw_key):
            src = master.files[0]
            if len(master.files) > 1:
                src = str(ep.work / "audio" / "master.wav")
                (ep.work / "audio").mkdir(exist_ok=True)
                from .discover import concat_list, input_args

                ffmpeg.run(["-y", *input_args(concat_list(ep, master)), "-vn", "-ac", "1", "-ar", "16000", src])
            tr = transcribe(Path(src), model=cfg.model, glossary=ep.show.glossary, device=cfg.device,
                            compute_type=cfg.compute_type, threads=self.threads, batch_size=cfg.batch_size,
                            log=lambda m: self.log(m))
            tr.save(raw)
            meta.write_text(raw_key)
        else:
            self.log("   reusing the raw transcript (same audio, model and glossary)")
        tr = apply_fixes(join_fragments(Transcript.load(raw)), ep.show.fixes)
        if ep.show.ai.proofread:
            tr = self._proofread(tr, raw_key)
        tr.save(out)
        write_markdown(tr, md, ep.job.title)
        self.log(f"   {len(tr.words)} words; read it at {md}")

    def _proofread(self, tr: Transcript, raw_key: str) -> Transcript:
        """The AI's fixes for misheard words, cached in work/transcript.proofread.json and listed in
        out/proofread.md so you can see what it changed. Any failure leaves the transcript as it was."""
        ep = self.ep
        cache = ep.work / "transcript.proofread.json"
        key = _h(raw_key, ep.show.fixes, ep.show.glossary, sorted(p.name for p in ep.show.people.values()),
                 ep.job.notes, ep.job.links, ep.show.ai.provider, ep.show.ai.model, ep.show.ai.style)
        data = json.loads(cache.read_text()) if cache.is_file() else {}
        if data.get("key") == key and "transcribe" not in self.forcing:
            patches = [WordPatch(**d) for d in data.get("patches", [])]
            self.log(f"   proofread: reusing {len(patches)} fixes from {data.get('by')}")
        else:
            provider, why = ai_mod.provider_for(ep)
            if provider is None:
                self.log(f"   proofread skipped: {why}")
                return tr
            t0 = time.time()
            try:
                patches, missed = ai_mod.proofread(ep, tr, provider)
            except Exception as e:  # noqa: BLE001  (a proofreading hiccup must not stop the job)
                self.log(f"   proofread failed: {e}; keeping the transcript as transcribed")
                return tr
            by = f"{provider.name} ({provider.model})"
            self.log(f"   proofread by {by} in {time.time() - t0:.0f}s: {len(patches)} fixes")
            for m in missed:
                self.log(f"   proofread: ignored {m}")
            cache.write_text(json.dumps({"key": key, "by": by, "patches": [p.model_dump() for p in patches],
                                         "ignored": missed}, indent=1))
        words = tr.words
        context = {p.w0: " ".join(w.text for w in words[max(0, p.w0 - 4) : p.w1 + 5]) for p in patches}
        tr, applied = apply_patches(tr, patches)
        rows = [f"- `{p.old}` -> `{p.new}` ({context[p.w0]})" for p in applied]
        (ep.out / "proofread.md").write_text("# Proofreading fixes\n\nApplied to the transcript, captions and "
                                             "cut-in matching. Wrong ones: add a `fixes:` entry or turn "
                                             "`ai.proofread` off.\n\n" + ("\n".join(rows) or "(none)") + "\n")
        for r in rows:
            self.log(f"   proofread: {r[2:]}")
        return tr

    def stage_place(self, plan_only: bool):
        """AI prep before the edit: the on-screen title if job.yaml has none, and which sentence (or stretch
        of talk) each cut-in without `at:` belongs to.

        Picks are cached per cut-in by what it shows (ai.insert_key), so pinning one with `at:`, adding a
        grab or reordering the list asks only about what is new. Fixed cut-ins and the title card do not
        enter the key: the plan stage moves picks off whatever is on screen, deterministically."""
        ep = self.ep
        want_title, need = ai_mod.needs_prep(ep)
        fps = {i: ai_mod.insert_key(ep, i) for i in need}
        cfg = [ep.show.ai.provider, ep.show.ai.model, ep.show.ai.style]
        key = _h(VERSION["place"], self.keys["transcribe"], want_title, sorted(fps.values()), cfg,
                 ep.job.notes if want_title else "", ai_mod.ai_ready(ep) if (want_title or need) else None)
        out = ep.work / "placed.json"
        if plan_only:
            return key, [out]
        old = json.loads(out.read_text()) if out.is_file() else {}
        ctx = _h(self.keys["transcribe"], cfg)
        reuse = old.get("format") == PLACED_FORMAT and old.get("ctx") == ctx and "place" not in self.forcing
        pool: dict[str, dict] = dict(old.get("pool") or {}) if reuse else {}
        title_ctx = _h(ctx, ep.job.notes)
        title = old.get("title") if reuse and old.get("title_ctx") == title_ctx else None
        placements = {i: pool[fp] for i, fp in fps.items() if fp in pool}
        todo = [i for i in need if i not in placements]
        ask_title = want_title and not title
        if placements or (want_title and title):
            kept = [f"{len(placements)} cut-in picks"] if placements else []
            self.log(f"   reusing {' and '.join(kept + (['the title'] if want_title and title else []))} "
                     "from the last run")
        if todo or ask_title:
            provider, why = ai_mod.provider_for(ep)
            if provider is None:
                what = ([f"{len(todo)} cut-ins without `at`"] if todo else []) + (["no title"] if ask_title else [])
                self.log(f"   {' and '.join(what)}: AI unavailable ({why}); "
                         "cut-ins fall back to matching `about:` text, the title card shows the show name only")
            else:
                media = self.load_json("media.json", Media)
                sy = self.load_json("sync.json", Sync)
                tr = Transcript.load(ep.work / "transcript.json")
                base = plan_mod.build_base(ep, media, sy, tr, render_mod.render_intro(ep, self._encode_cfg()))
                t0 = time.time()
                new_title, got = ai_mod.prep(ep, tr, provider, base, todo, ask_title, earlier=placements,
                                             log=self.log)
                by = f"{provider.name} ({provider.model})"
                self.log(f"   asked {by} about {len(todo)} cut-ins{' and the title' if ask_title else ''} "
                         f"in {time.time() - t0:.0f}s")
                if ask_title and new_title:
                    title = new_title
                    self.log(f"   {provider.name} titled it: {title!r}")
                for i in todo:
                    if i not in got:
                        self.log(f"   {provider.name} did not place cut-in {i}")
                        continue
                    e = {**got[i], "key": fps[i], "by": by}
                    placements[i] = pool[fps[i]] = e
                    where = f"S{e['sentence']}" + (f"-S{e['end_sentence']}" if e["end_sentence"] is not None else "")
                    self.log(f"   {provider.name} put cut-in {i} at {where} ({e['mode']}, "
                             f"{base.m2o_snap(e['m0']) / 60:.0f}:{base.m2o_snap(e['m0']) % 60:04.1f}): "
                             f"{e['reason'][:90]}")
        bys = sorted({e["by"] for e in placements.values()})
        result = {"format": PLACED_FORMAT, "ctx": ctx, "by": ", ".join(bys) or None,
                  "screen_title": title if want_title else None, "title": title,
                  "title_ctx": title_ctx if title else None,
                  "placements": {str(i): placements[i] for i in sorted(placements)}, "pool": pool}
        out.write_text(json.dumps(result, indent=1))

    def _encode_cfg(self) -> render_mod.EncodeCfg:
        o = self.ep.show.output
        return render_mod.EncodeCfg(codec=o.codec, crf=o.crf, preset=o.preset, threads=self.threads,
                                    hwaccel=self.hwaccel)

    def stage_plan(self, plan_only: bool):
        ep = self.ep
        show_yaml = ep.show.root / "show.yaml"
        files = [ep.resolve(i.file) for i in ep.job.inserts if i.file]
        placed = ep.work / "placed.json"   # its content, not just its key: a forced re-prep changes it
        key = _h(VERSION["plan"], self.keys["sync"], self.keys["transcribe"], self.keys["place"],
                 placed.read_text() if placed.is_file() else "",
                 (ep.dir / "job.yaml").read_text(), show_yaml.read_text() if show_yaml.is_file() else "",
                 _files_key(files), self._encode_cfg().model_dump())
        out = ep.work / "plan.json"
        if plan_only:
            return key, [out]
        media = self.load_json("media.json", Media)
        sy = self.load_json("sync.json", Sync)
        tr = Transcript.load(ep.work / "transcript.json")
        prep = json.loads((ep.work / "placed.json").read_text())
        placed = ai_mod.to_placed(prep.get("placements"))
        intro = render_mod.render_intro(ep, self._encode_cfg())
        plan = plan_mod.build(ep, media, sy, tr, intro, placed, screen_title=prep.get("screen_title") or "")
        out.write_text(plan.model_dump_json(indent=1))
        kept = sum(p.m1 - p.m0 for p in plan.pieces)
        span = (plan.pieces[-1].m1 - plan.pieces[0].m0) if plan.pieces else 0
        self.log(f"   {len(plan.pieces)} pieces, {kept / 60:.1f} of {span / 60:.1f} min kept "
                 f"({ep.job.pace}); video {plan.duration / 60:.1f} min with intro")
        for o in plan.overlays:
            self.log(f"   {gfx_mod.describe(o)}")
        for w in plan.warnings:
            self.log(f"   warning: {w}")

    def stage_graphics(self, plan_only: bool):
        ep = self.ep
        key = _h(VERSION["graphics"], self.keys["plan"], ep.show.fonts, ep.show.colors, ep.show.pip.model_dump(),
                 ep.show.background.model_dump())
        out = ep.work / "gfx.json"
        if plan_only:
            return key, [out]
        plan = self.load_json("plan.json", plan_mod.EditPlan)
        gfx = gfx_mod.render_all(ep, plan)
        out.write_text(json.dumps(gfx, indent=1))
        # layout stills at each overlay's midpoint, over a real background frame: a fast visual check
        media = self.load_json("media.json", Media)
        sy = self.load_json("sync.json", Sync)
        self._previews(plan, gfx, media, sy)

    def _previews(self, plan, gfx, media, sy) -> None:
        from PIL import Image

        prev = self.ep.out / "preview"
        prev.mkdir(exist_ok=True)
        for f in prev.glob("*.jpg"):
            f.unlink()
        moments = [(o.id, (o.out0 + o.out1) / 2) for o in plan.overlays if o.kind != "logo"]
        moments.append(("body", plan.body_start + 30))
        for oid, t in moments:
            bg = None
            if media.pov:
                rec = media.rec(media.pov)
                m = next((p.m0 + (t - p.out0) for p in plan.pieces if p.out0 <= t < p.out1), None)
                if m is not None:
                    rt = sy.results[media.pov].to_rec(m)
                    try:
                        from .render import bg_filter

                        proc = ffmpeg.run(["-ss", f"{max(0, rt):.2f}", "-i", rec.files[0], "-frames:v", "1",
                                           "-vf", bg_filter(self.ep.show, plan.width, plan.height), "-f", "image2pipe",
                                           "-c:v", "png", "-"], capture=True)
                        import io

                        bg = Image.open(io.BytesIO(proc.stdout))
                    except ffmpeg.FFmpegError:
                        bg = None
            img = gfx_mod.preview(self.ep, plan, gfx, t, bg)
            img.resize((plan.width // 2, plan.height // 2)).save(prev / f"{t:07.1f}-{oid}.jpg", quality=85)

    def stage_audio(self, plan_only: bool):
        ep = self.ep
        key = _h(VERSION["audio"], self.keys["plan"], ep.show.audio.model_dump(), ep.show.music.model_dump())
        out = ep.work / "audio" / "mix.wav"
        if plan_only:
            return key, [out]
        media = self.load_json("media.json", Media)
        plan = self.load_json("plan.json", plan_mod.EditPlan)
        audio_mod.mix(ep, media, plan, log=lambda m: self.log(m))

    def _video_out(self) -> Path:
        return self.ep.out / f"{self.ep.slug}.mp4"

    def stage_render(self, plan_only: bool):
        ep = self.ep
        key = _h(VERSION["render"], self.keys["plan"], self.keys["graphics"], self.keys["audio"],
                 self._encode_cfg().model_dump(exclude={"threads"}), ep.show.captions.model_dump())
        out = self._video_out()
        if plan_only:
            return key, [out]
        media = self.load_json("media.json", Media)
        sy = self.load_json("sync.json", Sync)
        plan = self.load_json("plan.json", plan_mod.EditPlan)
        gfx = json.loads((ep.work / "gfx.json").read_text())
        render_mod.render(ep, media, sy, plan, gfx, ep.work / "audio" / "mix.wav", out, self._encode_cfg(),
                          jobs=self.jobs, log=lambda m: self.log(m))
        size = out.stat().st_size / 1e9
        self.log(f"   wrote {out} ({size:.2f} GB)")

    def stage_deliver(self, plan_only: bool):
        ep = self.ep
        key = _h(VERSION["deliver"], self.keys["render"], ep.show.ai.model_dump(), ep.job.links, ep.job.notes,
                 ep.show.description_footer, _files_key([ep.show.root / "examples.yaml"]))
        out = ep.out / "youtube.md"
        if plan_only:
            return key, [out]
        plan = self.load_json("plan.json", plan_mod.EditPlan)
        cap_mod.write_sidecars(ep.show, plan, ep.out, ep.slug)
        meta = self.package()
        from .deliver import contact_sheet, export_otio, output_checks, report, thumbnails

        video = self._video_out()
        contact_sheet(video, ep.out / "contact-sheet.jpg")
        thumbnails(ep, plan, meta, self.load_json("media.json", Media), self.load_json("sync.json", Sync))
        export_otio(ep, plan, self.load_json("media.json", Media), self.load_json("sync.json", Sync),
                    ep.out / f"{ep.slug}.otio")
        checks = output_checks(video, plan)
        for c in checks:
            self.log(f"   {c}")
        report(ep, plan, self.state, ep.out / "report.md", checks)
        self.log(f"   deliverables in {ep.out}")


    # ---------------------------------------------------------------- packaging

    def package(self, force: bool = False):
        """YouTube packaging from the plan and transcript alone (no render needed): out/youtube.md.

        Cached in work/metadata.json against everything it reads, so deliver reuses what
        `vf job package` already wrote instead of asking the model a second time."""
        ep = self.ep
        plan_path = ep.work / "plan.json"
        if not plan_path.is_file():
            raise JobError("no plan yet: run `vf job run <job> --until plan` first")
        plan = plan_mod.EditPlan.model_validate_json(plan_path.read_text())
        tr = Transcript.load(ep.work / "transcript.json")
        transcript = hashlib.sha1((ep.work / "transcript.json").read_bytes()).hexdigest()
        key = _h("package", 4, plan_path.read_text(), transcript,
                 ep.show.ai.model_dump(), ep.job.links, ep.job.notes, ep.job.episode, ep.job.date,
                 _files_key([ep.show.root / "examples.yaml"]))
        cache, key_file = ep.work / "metadata.json", ep.work / "metadata.key"
        meta, source = None, "the fallback template (no AI)"
        if not force and cache.is_file() and key_file.is_file() and key_file.read_text().split("\n")[0] == key:
            meta = ai_mod.Metadata.model_validate_json(cache.read_text())
            source = key_file.read_text().split("\n")[1] if "\n" in key_file.read_text() else source
            self.log(f"   packaging: reusing what {source} wrote")
        else:
            provider, why = ai_mod.provider_for(ep)
            if provider is not None:
                try:
                    t0 = time.time()
                    meta = ai_mod.metadata(ep, tr, plan, provider)
                    source = f"{provider.name} ({provider.model})"
                    self.log(f"   packaging written by {source} in {time.time() - t0:.0f}s")
                except Exception as e:  # noqa: BLE001  (a packaging hiccup must not fail an overnight render)
                    self.log(f"   AI packaging failed: {e}; using the template")
            else:
                self.log(f"   AI packaging skipped: {why}")
            if meta is None:
                meta = ai_mod.fallback_metadata(ep, plan)
            else:   # only cache what the model wrote; a template run should retry the model next time
                cache.write_text(meta.model_dump_json(indent=1))
                key_file.write_text(f"{key}\n{source}")
        (ep.out / "youtube.md").write_text(ai_mod.youtube_md(ep, meta, source))
        return meta


    # ---------------------------------------------------------------- placements

    def placements(self) -> list[dict]:
        """Where every cut-in ended up in the current plan: who placed it, and its screen and master time."""
        ep = self.ep
        plan = self.load_json("plan.json", plan_mod.EditPlan)
        placed_path = ep.work / "placed.json"
        picks = (json.loads(placed_path.read_text()).get("placements") or {}) if placed_path.is_file() else {}
        spots = {k: o for o in plan.overlays if (k := plan_mod.insert_index(o.id)) is not None}
        rows = []
        for i, ins in enumerate(ep.job.inserts):
            o, pick = spots.get(i), picks.get(str(i))
            fixed = ins.at not in (None, "", "auto")
            rows.append({
                "index": i, "label": ai_mod._label(ins), "about": ins.about,
                "source": "job.yaml" if fixed else (pick["by"] if isinstance(pick, dict) else
                                                    "AI" if pick is not None else "about: text match"),
                "mode": pick.get("mode") if isinstance(pick, dict) and not fixed else None,
                "reason": pick.get("reason", "") if isinstance(pick, dict) and not fixed else "",
                "out0": o.out0 if o else None, "out1": o.out1 if o else None,
                "master": plan.o2m(o.out0) if o else None})
        return rows

    def pin(self, dry_run: bool = False) -> list[str]:
        """Write the AI's picks into job.yaml as fixed `at:` times (and its on-screen title as `title:`), so
        they survive a wiped work/ folder and nothing re-rolls them. Comments and layout are kept; the
        old file goes to job.yaml.bak. Times are where the plan put each cut-in, on the master clock."""
        import shutil

        from ruamel.yaml import YAML
        from ruamel.yaml.scalarstring import DoubleQuotedScalarString as Q

        ep = self.ep
        path = ep.dir / "job.yaml"
        y = YAML()
        y.preserve_quotes = True
        y.width = 4096
        y.indent(mapping=2, sequence=4, offset=2)     # the job template's "  - file:" layout
        data = y.load(path.read_text())
        changes = []
        placed_path = ep.work / "placed.json"
        title = json.loads(placed_path.read_text()).get("screen_title") if placed_path.is_file() else None
        if not ep.job.title.strip() and title:
            data["title"] = Q(title)
            changes.append(f"title: {title!r}")
        for row in self.placements():
            if row["source"] == "job.yaml" or row["master"] is None:
                continue
            m = row["master"]
            at = f"{int(m // 60)}:{m % 60:05.2f}"
            item = data["inserts"][row["index"]]
            if "at" in item:
                item["at"] = Q(at)
            else:
                keys = list(item.keys())
                pos = next((keys.index(k) + 1 for k in ("file", "card") if k in keys), 0)
                item.insert(pos, "at", Q(at))
            changes.append(f"inserts[{row['index']}] ({row['label']}): at: {at!r} "
                           f"(on screen at {row['out0'] // 60:.0f}:{row['out0'] % 60:04.1f})")
        if changes and not dry_run:
            shutil.copy(path, path.with_name("job.yaml.bak"))
            with path.open("w") as f:
                y.dump(data, f)
        return changes


def nice_self(nice: int) -> None:
    """Lower this process's CPU and IO priority (children inherit), so a shared box stays responsive."""
    if nice:
        try:
            os.nice(nice)
        except OSError:
            pass
        if nice >= 10:
            subprocess.run(["ionice", "-c3", "-p", str(os.getpid())], check=False, capture_output=True)
