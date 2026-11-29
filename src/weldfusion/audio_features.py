"""Feature set ``audio-stats-v1``: hand-made spectral statistics of the weld audio.

The audio counterpart of ``electrical-stats-v1`` (docs/DATA_CONTRACT.md section 5):
a named, split-independent feature set at window and weld level, keyed like the
window index, so it can be compared directly with a learned encoder (BEATs).
Nothing is fitted here.

Frames: 1,024-sample Hann windows (64 ms at 16 kHz), hop 512. Per frame: 24 log
mel-band energies (50 Hz to Nyquist), log RMS, spectral centroid, flatness and
85% roll-off. A window of the index (``[first_index, end_index)`` audio samples)
summarises the frames whose centre falls inside it. The weld level summarises
the frames inside the audio ``arc`` windows and adds the modulation spectrum of
the RMS envelope (how fast loudness fluctuates: spatter crackle, arc flicker).
"""

from __future__ import annotations

import numpy as np

FEATURE_SET_ID = "audio-stats-v1"
FRAME = 1024
HOP = 512
N_MELS = 24
FMIN_HZ = 50.0
ROLLOFF = 0.85
SCALARS = ("log_rms", "centroid_hz", "flatness", "rolloff_hz")
MOD_BANDS_HZ = ((0.5, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 15.0))
MIN_FRAMES = 2
EPS = 1e-10


def _mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_filterbank(sr: int, n_fft: int = FRAME, n_mels: int = N_MELS, fmin: float = FMIN_HZ) -> np.ndarray:
    """Triangular mel filters, shape (n_mels, n_fft // 2 + 1), each summing to 1."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = 700.0 * (10 ** (np.linspace(_mel(fmin), _mel(sr / 2), n_mels + 2) / 2595.0) - 1.0)
    bank = np.zeros((n_mels, freqs.size))
    for i in range(n_mels):
        lo, c, hi = edges[i], edges[i + 1], edges[i + 2]
        rise = (freqs - lo) / max(c - lo, EPS)
        fall = (hi - freqs) / max(hi - c, EPS)
        bank[i] = np.clip(np.minimum(rise, fall), 0.0, None)
        s = bank[i].sum()
        if s > 0:
            bank[i] /= s
    return bank


def frame_features(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame features, shape (frames, N_MELS + 4), and frame-centre sample indices."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < FRAME:
        return np.empty((0, N_MELS + len(SCALARS))), np.empty(0, dtype=np.int64)
    n = 1 + (x.size - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(FRAME)[None, :]
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(FRAME, 1.0 / sr)
    mel = np.log10(power @ mel_filterbank(sr).T + EPS)
    total = power.sum(1) + EPS
    log_rms = 0.5 * np.log10(np.mean(x[idx] ** 2, axis=1) + EPS)
    centroid = (power * freqs).sum(1) / total
    flatness = np.exp(np.mean(np.log(power + EPS), axis=1)) / (power.mean(1) + EPS)
    cum = np.cumsum(power, axis=1)
    rolloff = freqs[np.argmax(cum >= ROLLOFF * cum[:, -1:], axis=1)]
    feats = np.column_stack([mel, log_rms, centroid, flatness, rolloff])
    return feats, HOP * np.arange(n) + FRAME // 2


def window_feature_names() -> list[str]:
    return ([f"mel{i:02d}__mean" for i in range(N_MELS)] + [f"mel{i:02d}__std" for i in range(N_MELS)]
            + [f"{s}__{a}" for s in SCALARS for a in ("mean", "std")])


def weld_feature_names() -> list[str]:
    return (window_feature_names()
            + [f"log_rms__p{p:02d}" for p in (5, 50, 95)]
            + [f"rms_mod_{lo:g}_{hi:g}hz_rel" for lo, hi in MOD_BANDS_HZ]
            + ["arc_frames"])


def _summary(f: np.ndarray) -> np.ndarray:
    if f.shape[0] < MIN_FRAMES:
        return np.full(2 * N_MELS + 2 * len(SCALARS), np.nan)
    mel, sc = f[:, :N_MELS], f[:, N_MELS:]
    return np.concatenate([mel.mean(0), mel.std(0), np.column_stack([sc.mean(0), sc.std(0)]).ravel()])


def window_features(frames: np.ndarray, centres: np.ndarray, first: int, end: int) -> np.ndarray:
    sel = (centres >= first) & (centres < end)
    return _summary(frames[sel])


def modulation_bands(log_rms: np.ndarray, frame_rate_hz: float) -> list[float]:
    """Relative power of the loudness envelope in MOD_BANDS_HZ (mean removed)."""
    if log_rms.size < 32:
        return [np.nan] * len(MOD_BANDS_HZ)
    y = (log_rms - log_rms.mean()) * np.hanning(log_rms.size)
    p = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(log_rms.size, 1.0 / frame_rate_hz)
    total = p[f >= MOD_BANDS_HZ[0][0]].sum()
    if total <= 0:
        return [0.0] * len(MOD_BANDS_HZ)
    return [float(p[(f >= lo) & (f < hi)].sum() / total) for lo, hi in MOD_BANDS_HZ]


def weld_features(frames: np.ndarray, centres: np.ndarray, arc_spans: list[tuple[int, int]],
                  sr: int) -> np.ndarray:
    """Weld vector from frames whose centre lies in any arc window span (sample indices)."""
    sel = np.zeros(centres.size, dtype=bool)
    for first, end in arc_spans:
        sel |= (centres >= first) & (centres < end)
    f = frames[sel]
    log_rms = f[:, N_MELS] if f.size else np.empty(0)
    pct = np.percentile(log_rms, [5, 50, 95]).tolist() if log_rms.size >= MIN_FRAMES else [np.nan] * 3
    return np.concatenate([_summary(f), pct, modulation_bands(log_rms, sr / HOP), [float(sel.sum())]])
