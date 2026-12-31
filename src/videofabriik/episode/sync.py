"""Line every camera up with the master audio by cross-correlating what the microphones heard.

master_time = recording_time + offset + drift * recording_time

Coarse pass: 100 Hz loudness envelopes over the whole overlap (cheap, finds any offset).
Fine pass: band-passed 8 kHz audio in several windows around the coarse lag; a straight-line fit
through the window lags gives offset and clock drift (GoPro vs recorder crystals, ~10-50 ppm).
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from .. import ffmpeg
from .discover import Media, Recording, concat_list, input_args
from .spec import Episode

ENV_RATE = 100
FINE_RATE = 8000


class SyncResult(BaseModel):
    id: str
    offset: float          # seconds: master_time = rec_time + offset + drift * rec_time
    drift: float = 0.0     # dimensionless (1e-6 = 1 ppm)
    confidence: float      # fine-pass peak sharpness; < 4 is suspicious
    windows: list[tuple[float, float, float]] = []   # (rec_time, lag, peak) per fine window

    def to_master(self, t: float) -> float:
        return t + self.offset + self.drift * t

    def to_rec(self, master_t: float) -> float:
        return (master_t - self.offset) / (1 + self.drift)


class Sync(BaseModel):
    master: str
    results: dict[str, SyncResult]
    warnings: list[str] = []


def _audio(ep: Episode, rec: Recording, sr: int) -> np.ndarray:
    src = concat_list(ep, rec)
    proc = ffmpeg.run([*input_args(src), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture=True)
    return np.frombuffer(proc.stdout, np.float32)


def _envelope(x: np.ndarray, sr: int) -> np.ndarray:
    hop = sr // ENV_RATE
    n = len(x) // hop
    e = np.log1p(1000 * np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1)))
    d = np.diff(e, prepend=e[:1])            # onsets matter, absolute level doesn't
    return (d - d.mean()) / (d.std() + 1e-9)


def _xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full cross-correlation via FFT; index k <-> lag k - (len(b) - 1) where a[n] ~ b[n - lag]."""
    n = len(a) + len(b) - 1
    size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(a, size) * np.fft.rfft(b[::-1], size), size)[:n]


def _bandpass(x: np.ndarray, sr: int, lo: float = 250, hi: float = 3500) -> np.ndarray:
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    spec[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(spec, len(x))


def _peak(c: np.ndarray) -> tuple[int, float]:
    i = int(np.argmax(c))
    others = np.delete(c, slice(max(0, i - 25), i + 25))
    sharp = float((c[i] - others.mean()) / (others.std() + 1e-9)) if others.size else 0.0
    return i, sharp


def sync_recording(master_env: np.ndarray, master_fine: np.ndarray, rec_env: np.ndarray,
                   rec_fine: np.ndarray, rid: str, windows: int = 5, win_s: float = 20.0) -> SyncResult:
    # coarse: where does the recording sit inside the master?  master[n] ~ rec[n - lag]
    c = _xcorr(master_env, rec_env)
    i, _ = _peak(c)
    coarse = (i - (len(rec_env) - 1)) / ENV_RATE

    # fine: windows spread over the recording's overlap with the master
    rec_len = len(rec_fine) / FINE_RATE
    lo_t = max(0.0, -coarse) + 5
    hi_t = min(rec_len, len(master_fine) / FINE_RATE - coarse) - 5 - win_s
    pts = []
    if hi_t > lo_t:
        search = 0.25  # seconds either side of the coarse lag
        for t in np.linspace(lo_t, hi_t, windows):
            r0, r1 = int(t * FINE_RATE), int((t + win_s) * FINE_RATE)
            m0 = int((t + coarse - search) * FINE_RATE)
            m1 = int((t + coarse + win_s + search) * FINE_RATE)
            if m0 < 0 or m1 > len(master_fine):
                continue
            seg_r = _bandpass(rec_fine[r0:r1], FINE_RATE)
            seg_m = _bandpass(master_fine[m0:m1], FINE_RATE)
            cc = _xcorr(seg_m, seg_r)
            valid = cc[len(seg_r) - 1 : len(seg_r) - 1 + (m1 - m0) - (r1 - r0) + 1]
            j, sharp = _peak(valid)
            lag = coarse - search + j / FINE_RATE
            pts.append((float(t), float(lag), float(sharp)))
    if not pts:
        return SyncResult(id=rid, offset=coarse, confidence=0.0)
    good = [p for p in pts if p[2] >= 4] or pts
    ts, lags = np.array([p[0] for p in good]), np.array([p[1] for p in good])
    if len(good) >= 3:
        drift, offset = np.polyfit(ts, lags, 1)
        resid = lags - (offset + drift * ts)
        keep = np.abs(resid) < 0.01
        if keep.sum() >= 3 and not keep.all():
            drift, offset = np.polyfit(ts[keep], lags[keep], 1)
    else:
        drift, offset = 0.0, float(np.median(lags))
    return SyncResult(id=rid, offset=float(offset), drift=float(drift),
                      confidence=float(np.median([p[2] for p in good])), windows=pts)


def sync(ep: Episode, media: Media, log=print) -> Sync:
    master = media.rec(media.master)
    m_fine = _audio(ep, master, FINE_RATE)
    m_env = _envelope(m_fine, FINE_RATE)
    results = {master.id: SyncResult(id=master.id, offset=0.0, confidence=99.0)}
    warnings = []
    for rid in [media.pov, *media.faces]:
        if rid is None or rid == master.id:
            continue
        rec = media.rec(rid)
        if not rec.has_audio:
            warnings.append(f"{rid} has no audio track; assuming it started with the master")
            results[rid] = SyncResult(id=rid, offset=0.0, confidence=0.0)
            continue
        r_fine = _audio(ep, rec, FINE_RATE)
        res = sync_recording(m_env, m_fine, _envelope(r_fine, FINE_RATE), r_fine, rid)
        results[rid] = res
        log(f"  {rid}: offset {res.offset:+.3f}s, drift {res.drift * 1e6:+.1f} ppm, confidence {res.confidence:.1f}")
        if res.confidence < 4:
            warnings.append(f"{rid}: weak sync match (confidence {res.confidence:.1f}); check lip sync")
        if abs(res.drift) > 2e-4:
            warnings.append(f"{rid}: implausible clock drift {res.drift * 1e6:.0f} ppm; check sync")
    return Sync(master=master.id, results=results, warnings=warnings)
