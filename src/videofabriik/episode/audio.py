"""The episode soundtrack: cleaned lav voice cut to the plan, music bed ducked under speech, sound
effects, then one loudness pass. Mixed in numpy at 48 kHz stereo; ffmpeg does decode and loudness.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import ffmpeg
from .discover import Media, concat_list, input_args
from .plan import EditPlan
from .spec import Episode

SR = 48000
CHAINS = {
    # lav mics: rumble out, light broadband denoise, gentle leveling, de-ess
    "light": "highpass=f=80,afftdn=nr=8:nf=-50:tn=1,acompressor=threshold=-22dB:ratio=2.5:attack=8:release=180:makeup=2,deesser=i=0.25",
    "none": "anull",
}


def measure_lufs(path: Path | str, extra: list[str] | None = None) -> float:
    proc = ffmpeg.run([*(extra or ["-i", str(path)]), "-vn", "-af", "loudnorm=print_format=json", "-f", "null", "-"],
                      capture=True, loglevel="info")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr.decode())
    return float(json.loads(m.group(0))["input_i"]) if m else -23.0


def _decode(args: list[str], channels: int) -> np.ndarray:
    proc = ffmpeg.run([*args, "-vn", "-ac", str(channels), "-ar", str(SR), "-f", "f32le", "-"], capture=True)
    a = np.frombuffer(proc.stdout, np.float32)
    return a.reshape(-1, channels) if channels > 1 else a


def _db(x: float) -> float:
    return float(10 ** (x / 20))


def _fade(n: int, length: int, out: bool = False) -> np.ndarray:
    length = max(1, min(length, n))
    ramp = np.ones(n, np.float32)
    curve = np.linspace(0, 1, length, dtype=np.float32) ** 2
    if out:
        ramp[n - length:] = curve[::-1]
    else:
        ramp[:length] = curve
    return ramp


def speech_envelope(plan: EditPlan, n: int, quiet_db: float, open_db: float) -> np.ndarray:
    """Gain curve for anything that should sit under the voice: quiet_db while talking, open_db between."""
    is_speech = np.zeros(n, bool)
    for a, b in plan.speech:
        is_speech[max(0, int((a - 0.25) * SR)): min(n, int((b + 0.5) * SR))] = True
    target = np.where(is_speech, _db(quiet_db), _db(open_db)).astype(np.float32)
    # smooth: ~150 ms attack/release via a moving average at 100 Hz
    hop = SR // 100
    coarse = target[: n // hop * hop].reshape(-1, hop).mean(axis=1)
    k = 15
    coarse = np.convolve(np.pad(coarse, (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]
    smooth = np.repeat(coarse, hop)
    return np.pad(smooth, (0, n - len(smooth)), mode="edge").astype(np.float32)


def mix(ep: Episode, media: Media, plan: EditPlan, log=print) -> Path:
    show = ep.show
    out_wav = ep.work / "audio" / "mix.wav"
    out_wav.parent.mkdir(exist_ok=True)
    total = round(plan.duration * SR) + SR
    bus = np.zeros((total, 2), np.float32)

    # ---- voice
    master = media.rec(media.master)
    chain = "none" if media.enhanced else show.audio.chain
    voice_path = ep.work / "audio" / f"voice-{chain}.wav"
    if not voice_path.is_file():
        log(f"  voice chain: {chain}")
        ffmpeg.run([*input_args(concat_list(ep, master)), "-vn", "-ac", "1", "-ar", str(SR), "-af", CHAINS[chain],
                    "-c:a", "pcm_f32le", str(voice_path)])
    voice, _ = sf.read(voice_path, dtype="float32")
    gain = _db(-16.0 - measure_lufs(voice_path))
    xf = int(0.012 * SR)
    for p in plan.pieces:
        a, b = int(p.m0 * SR), int(p.m1 * SR)
        seg = voice[a:b] * gain
        seg = seg * _fade(len(seg), xf) * _fade(len(seg), xf, out=True)
        o = round(p.out0 * SR)
        bus[o: o + len(seg)] += seg[:, None]

    # ---- music, grab audio and effects
    duck = speech_envelope(plan, total, show.music.level_db, show.music.open_db)
    music_norm: dict[str, float] = {}
    for c in plan.cues:
        args = ["-ss", f"{c.src_in:.3f}", "-i", c.file]
        if c.out1 is not None:
            args = ["-ss", f"{c.src_in:.3f}", "-t", f"{c.out1 - c.out0:.3f}", "-i", c.file]
        try:
            snd = _decode(args, 2)
        except ffmpeg.FFmpegError as e:
            plan.warnings.append(f"audio cue {Path(c.file).name} unreadable: {str(e)[:120]}")
            continue
        if not len(snd):
            continue
        n = len(snd)
        env = _fade(n, int(c.fade_in * SR)) * _fade(n, int(c.fade_out * SR), out=True) if (c.fade_in or c.fade_out) \
            else np.ones(n, np.float32)
        o = round(c.out0 * SR)
        o0, o1 = max(0, o), min(total, o + n)
        if o1 <= o0:
            continue
        seg = snd[o0 - o: o1 - o] * env[o0 - o: o1 - o, None] * _db(c.gain_db)
        if c.kind == "music":
            if c.file not in music_norm:
                music_norm[c.file] = _db(-16.0 - measure_lufs(c.file))
            seg = seg * music_norm[c.file] * duck[o0:o1, None]
        elif c.kind == "grab":
            seg = seg * duck[o0:o1, None]
        bus[o0:o1] += seg

    bus = bus[: round(plan.duration * SR)]
    sf.write(ep.work / "audio" / "premix.wav", bus, SR, subtype="FLOAT")

    # ---- loudness: two-pass loudnorm to the show target, -1.5 dBTP
    tgt = show.audio.target_lufs
    pre = str(ep.work / "audio" / "premix.wav")
    proc = ffmpeg.run(["-i", pre, "-af", f"loudnorm=I={tgt}:TP=-2.5:LRA=11:print_format=json", "-f", "null", "-"],
                      capture=True, loglevel="info")
    m = json.loads(re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr.decode()).group(0))
    ln = (f"loudnorm=I={tgt}:TP=-2.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    # AAC adds ~1-2 dB of inter-sample peaks on top of loudnorm's target, so a brickwall at -2.5 dBFS
    # keeps the delivered file under -1 dBTP (Ep20 measured +0.65 dBTP without it)
    ffmpeg.run(["-y", "-i", pre, "-af", f"{ln},aresample={SR},alimiter=limit=0.75:attack=2:release=60:level=disabled",
                "-ar", str(SR), "-c:a", "pcm_s24le", str(out_wav)])
    log(f"  mixed {plan.duration / 60:.1f} min of audio to {tgt} LUFS")
    return out_wav
