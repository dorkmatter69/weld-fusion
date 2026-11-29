"""Feature set ``electrical-stats-v1``: hand-made statistics of the sensor CSV.

Follows docs/DATA_CONTRACT.md section 5 ("Electrical features stay separate").
Two tables with named columns and no split column, keyed like the window index:

- window level: one row per sensor window of the window index (1 s, 0.5 s hop),
  computed from the CSV rows ``[first_index, end_index)`` the index records;
- weld level: one row per episode, computed from the rows inside the sensor
  arc (windows whose ``region_hint`` is ``arc``), so idle time before and after
  the arc, which only reflects how long the capture ran, does not enter.

Nothing is fitted here; normalisation belongs to each (protocol, seed) run.
"""

from __future__ import annotations

import numpy as np

FEATURE_SET_ID = "electrical-stats-v1"
SIGNAL_COLUMNS = ("Primary Weld Current", "Secondary Weld Voltage", "Feed",
                  "Wire Consumed", "CO2 Weld Flow", "Pressure")
SPECTRAL_COLUMNS = ("Primary Weld Current", "Secondary Weld Voltage")
WELD_STATS = ("mean", "std", "min", "p05", "p25", "p50", "p75", "p95", "max", "diff_std")
WINDOW_STATS = ("mean", "std", "min", "p10", "p50", "p90", "max", "diff_std")
# The sensor CSV is sampled at about 8.6-10 Hz, so the Nyquist limit is ~4.3 Hz.
FFT_BANDS_HZ = ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.3))
MIN_SPECTRAL_SAMPLES = 16
MIN_WINDOW_SAMPLES = 3


def _short(column: str) -> str:
    return column.lower().replace(" ", "_")


def _stats(x: np.ndarray, names: tuple[str, ...]) -> list[float]:
    if x.size == 0:
        return [np.nan] * len(names)
    pct = {"p05": 5, "p10": 10, "p25": 25, "p50": 50, "p75": 75, "p90": 90, "p95": 95}
    out = []
    for name in names:
        if name == "mean":
            out.append(float(x.mean()))
        elif name == "std":
            out.append(float(x.std()))
        elif name == "min":
            out.append(float(x.min()))
        elif name == "max":
            out.append(float(x.max()))
        elif name == "diff_std":
            out.append(float(np.diff(x).std()) if x.size > 1 else np.nan)
        else:
            out.append(float(np.percentile(x, pct[name])))
    return out


def band_energies(x: np.ndarray, t: np.ndarray) -> list[float]:
    """Relative FFT band energies plus log total power of the mean-removed signal.

    The signal is linearly resampled onto a uniform grid at the median sample
    spacing first, since CSV rows are not evenly spaced.
    """
    n_out = len(FFT_BANDS_HZ) + 1
    if x.size < MIN_SPECTRAL_SAMPLES:
        return [np.nan] * n_out
    dt = float(np.median(np.diff(t)))
    grid = np.arange(t[0], t[-1], dt)
    y = np.interp(grid, t, x)
    y = (y - y.mean()) * np.hanning(y.size)
    power = np.abs(np.fft.rfft(y)) ** 2
    freq = np.fft.rfftfreq(y.size, dt)
    total = float(power[1:].sum())
    if total <= 0:
        return [0.0] * len(FFT_BANDS_HZ) + [float(np.log10(1e-12))]
    rel = [float(power[(freq > lo) & (freq <= hi)].sum() / total) for lo, hi in FFT_BANDS_HZ]
    return rel + [float(np.log10(total / y.size + 1e-12))]


def weld_feature_names(columns=SIGNAL_COLUMNS) -> list[str]:
    names = [f"{_short(c)}__{s}" for c in columns for s in WELD_STATS]
    for c in SPECTRAL_COLUMNS:
        if c in columns:
            names += [f"{_short(c)}__fft_{lo:g}_{hi:g}hz_rel" for lo, hi in FFT_BANDS_HZ]
            names.append(f"{_short(c)}__fft_log_power")
    return names + ["arc_rows"]


def window_feature_names(columns=SIGNAL_COLUMNS) -> list[str]:
    return [f"{_short(c)}__{s}" for c in columns for s in WINDOW_STATS]


def weld_features(table, rows: np.ndarray) -> np.ndarray:
    """Weld-level vector from the CSV rows ``rows`` (indices into ``table``)."""
    t = table.timestamps_s[rows]
    out = []
    for c in SIGNAL_COLUMNS:
        x = table.column(c)[rows] if c in table.columns else np.empty(0)
        out += _stats(x, WELD_STATS)
    for c in SPECTRAL_COLUMNS:
        x = table.column(c)[rows] if c in table.columns else np.empty(0)
        out += band_energies(x, t) if x.size else [np.nan] * (len(FFT_BANDS_HZ) + 1)
    out.append(float(rows.size))
    return np.asarray(out, dtype=np.float64)


def window_features(table, first: int, end: int) -> np.ndarray:
    out = []
    for c in SIGNAL_COLUMNS:
        x = table.column(c)[first:end] if c in table.columns else np.empty(0)
        out += _stats(x, WINDOW_STATS)
    return np.asarray(out, dtype=np.float64)


def arc_rows(windows: list[dict]) -> np.ndarray:
    """Union of CSV row indices covered by the episode's sensor ``arc`` windows."""
    idx = set()
    for w in windows:
        if w["region_hint"] == "arc" and w["first_index"] is not None:
            idx.update(range(w["first_index"], w["end_index"]))
    return np.array(sorted(idx), dtype=int)
