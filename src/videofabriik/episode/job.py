"""Run an episode job, stage by stage, resumable.

    discover -> sync -> transcribe -> place -> plan -> graphics -> audio -> render -> deliver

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
from .transcribe import Transcript, apply_fixes, join_fragments, transcribe, write_markdown

STAGES = ["fetch", "discover", "sync", "transcribe", "place", "plan", "graphics", "audio", "render", "deliver"]
VERSION = {"fetch": 1, "discover": 1, "sync": 1, "transcribe": 2, "place": 2, "plan": 3, "graphics": 2, "audio": 2,
           "render": 1, "deliver": 1}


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
        key = _h(VERSION["transcribe"], self.keys["discover"], cfg.model_dump(), ep.show.glossary, ep.show.fixes)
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
        tr.save(out)
        write_markdown(tr, md, ep.job.title)
        self.log(f"   {len(tr.words)} words; read it at {md}")

    def stage_place(self, plan_only: bool):
        """AI prep before the edit: the on-screen title if job.yaml has none, times for cut-ins without `at`."""
        ep = self.ep
        want_title, need = ai_mod.needs_prep(ep)
        files = [ep.resolve(ep.job.inserts[i].file) for i in need if ep.job.inserts[i].file]
        key = _h(VERSION["place"], self.keys["transcribe"], want_title, [ep.job.inserts[i].model_dump() for i in need],
                 _files_key(files), ep.show.ai.model_dump(), ep.job.notes)
        out = ep.work / "placed.json"
        if plan_only:
            return key, [out]
        result = {"placements": {}, "screen_title": None, "by": None}
        if want_title or need:
            provider, why = ai_mod.provider_for(ep)
            if provider is None:
                what = ([f"{len(need)} cut-ins without `at`"] if need else []) + (["no title"] if want_title else [])
                self.log(f"   {' and '.join(what)}: AI unavailable ({why}); "
                         "cut-ins fall back to matching `about:` text, the title card shows the show name only")
            else:
                tr = Transcript.load(ep.work / "transcript.json")
                res = ai_mod.prep(ep, tr, provider)
                result = {"placements": {str(p.index): p.at for p in res.placements},
                          "reasons": {str(p.index): p.reason for p in res.placements},
                          "screen_title": res.screen_title, "by": f"{provider.name} ({provider.model})"}
                if res.screen_title:
                    self.log(f"   {provider.name} titled it: {res.screen_title!r}")
                for p in res.placements:
                    self.log(f"   {provider.name} placed cut-in {p.index} at {p.at:.1f}s: {p.reason[:90]}")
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
        placed = {int(k): v for k, v in (prep.get("placements") or {}).items()}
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
        key = _h("package", 3, plan_path.read_text(), (ep.work / "transcript.json").stat().st_size,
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


def nice_self(nice: int) -> None:
    """Lower this process's CPU and IO priority (children inherit), so a shared box stays responsive."""
    if nice:
        try:
            os.nice(nice)
        except OSError:
            pass
        if nice >= 10:
            subprocess.run(["ionice", "-c3", "-p", str(os.getpid())], check=False, capture_output=True)
