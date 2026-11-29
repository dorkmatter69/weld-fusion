"""Per-weld clock maps onto the sensor CSV clock, with held-out validation.

Usage: python -m weldfusion.clocksync build SAMPLE_ROOT OUT_DIR
       python -m weldfusion.clocksync review MAP.json --reviewer NAME --decision approved|rejected

The sensor CSV is the reference: it is the only stream with recorded Date/Time.
Each other stream gets ``t_sensor = scale * t_stream + offset_s``. The scale is
fixed *before* looking at the weld (video: header fps / assumed capture fps;
audio: 1.0 from the exact sample count), the offset is fitted on arc-on only,
and arc-off is the independent hold-out. Interior landmarks were too sparse on
the Intel recordings to be required. Where video and audio flicker correlate
confidently, those windows are reported as additional hold-outs.

Nothing here rewrites recordings or sets ``clock_alignment_verified``: a map is
at best a ``candidate`` until a separate human review approves it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import soundfile as sf

from .align import CURRENT_COLUMN, VOLTAGE_COLUMN, audio_rms_envelope, scan_video
from .dataset import load_sensor_table

CLOCK_MAP_VERSION = "1.0.0"  # file format; unchanged (strike_s is an added boundary field)
# 1.1.0: an arc strike (short burst, quiet gap, then the sustained arc) is found in
# every stream and arc-on is anchored on the first ignition. See detect_boundaries.
METHOD_VERSION = "clocksync-1.1.1"  # 1.1.1: odd smoothing kernel (see _smooth)
# Dataset-level hypothesis from 15 local welds: AVIs labelled 31 fps were captured
# at ~30 fps (video/sensor arc-duration ratio 0.964-0.970 vs 30/31 = 0.968).
ASSUMED_CAPTURE_FPS = 30.0
HOLDOUT_TOLERANCE_S = 0.12  # one ~9 Hz sensor period; matches the synthetic fusion gate
AUDIO_WINDOW_S = 0.02
# Detector settings chosen on the 15-weld local sample (see docs/CLOCK_SYNC.md).
# Tuning used arc-off residuals, so those welds are not an independent test of them.
SMOOTH_S = 0.2
VIDEO_MERGE_GAP_S = 1.0  # brightness dips inside the arc last up to ~1 s
MERGE_GAP_S = 0.5
# Arc strike (method 1.1.0). Many welds, most Spatter ones, open with a strike: the
# current spikes for 1-2 sensor rows and the camera sees one bright frame, then both
# fall back near the off state for ~0.5 s before the sustained arc starts. In 1.0.0,
# whether that gap survived each stream's merge rule and smoothing decided which
# onset a stream reported, so arc-on disagreed by ~0.5 s between streams.
# 1.1.0 finds the strike explicitly in every stream and anchors arc-on on the FIRST
# IGNITION (the strike's start; the arc start when there is no strike). That is the
# one onset all three streams can see: the microphone does not go quiet in the
# strike gap (gas and wire-feed noise stays near arc level), so audio cannot locate
# the sustained-arc onset, while current and unsmoothed video show the strike
# clearly. On 96 development welds (30 Spatter) this anchor gave the best
# three-way agreement; anchoring on the sustained arc fixed video but not audio.
# The sustained-arc onset is still recorded as evidence.
STRIKE_MAX_S = 0.35      # a strike burst lasts at most this long above threshold
STRIKE_GAP_S = 0.25      # ...and is followed by at least this long below it
STRIKE_QUIET_FRAC = 0.3  # gap mean at most this fraction of the way from floor to plateau
STRIKE_WINDOW_S = 1.5    # the strike starts at most this long before the sustained arc
VIDEO_STRIKE_SMOOTH_S = 0.0  # a strike is one frame: 0.2 s smoothing would erase it
# Strike bursts are runs above this fraction of the way from floor to plateau. Current
# and video have a true zero/dark floor, and a strike flash is often only 20-50% of
# the arc's brightness, so 15% is used there. Audio's floor is ambient noise, so it
# keeps the 50% arc threshold (15-30% turned that noise into false strikes).
STRIKE_LEVEL_FRAC = {"sensors": 0.15, "video": 0.15, "audio": 0.5}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive index runs where mask is true."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


def _smooth(x: np.ndarray, samples: int) -> np.ndarray:
    """Centred moving mean; edges use the available samples.

    The kernel is forced to an odd length: an even-length box in
    ``np.convolve(..., "same")`` is off-centre by half a sample, which
    (1.1.0) lengthened every smoothed arc by one sample and biased the
    arc-off hold-out by about -33 ms for video and -20 ms for audio."""
    if samples <= 1:
        return x
    samples = samples | 1
    kernel = np.ones(samples)
    return np.convolve(x, kernel, "same") / np.convolve(np.ones_like(x), kernel, "same")


def _levels(x: np.ndarray):
    """(floor, plateau) or None. The plateau is the median of the upper half, which
    is steadier than an upper percentile when the arc flickers or sags."""
    lo, hi = np.percentile(x, [5, 95])
    if hi - lo <= 1e-9:
        return None
    return float(lo), float(np.median(x[x >= (lo + hi) / 2]))


def _onset(x, t, start: int, low: float, half: float) -> list[float]:
    below = np.flatnonzero(x[:start] <= low)
    on_lo = t[below[-1]] if below.size else t[0]
    return [float(on_lo - half), float(t[start] + half)]


def detect_boundaries(signal, times_s, period_s: float, log_scale: bool = False,
                      low_frac: float = 0.5, high_frac: float = 0.5,
                      smooth_s: float = 0.0, merge_gap_s: float = MERGE_GAP_S,
                      split_strike: bool = True,
                      strike_smooth_s: float | None = None,
                      strike_level_frac: float | None = None) -> dict | None:
    """Arc-on and arc-off as uncertainty intervals on the stream's own clock.

    The arc is the longest run above the high threshold after merging gaps
    shorter than ``merge_gap_s``. Thresholds are fractions of the way from the
    off-state floor to the arc plateau; the default is a single 50% crossing.
    Each boundary interval runs from the last sample at or below the low
    threshold to the first sample at or above the high threshold (reversed at
    arc-off), widened by half a sample period plus half the smoothing.

    With ``split_strike`` (method 1.1.0) arc-on is the first ignition: if a
    strike precedes the sustained arc (see ``_sustained_start`` and
    ``_strike_before``), arc-on is the strike's start, searched on the signal
    smoothed over ``strike_smooth_s`` (default ``smooth_s``) with bursts above
    ``strike_level_frac`` of the way from floor to plateau (default ``high_frac``).
    """
    raw = np.asarray(signal, dtype=np.float64)
    t = np.asarray(times_s, dtype=np.float64)
    if raw.size < 8:
        return None
    if log_scale:
        raw = np.log10(np.maximum(raw, 1e-12))
    x = _smooth(raw, int(round(smooth_s / period_s)))
    levels = _levels(x)
    if levels is None:
        return None
    lo, plateau = levels
    low, high = lo + low_frac * (plateau - lo), lo + high_frac * (plateau - lo)
    runs = _runs(x >= high)
    if not runs:
        return None
    merged = [list(runs[0])]
    for start, end in runs[1:]:
        if t[start] - t[merged[-1][1]] < merge_gap_s:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    start, end = max(merged, key=lambda r: t[r[1]] - t[r[0]])
    half = period_s / 2 + smooth_s / 2
    arc_on = _onset(x, t, start, low, half)
    sustained_on, strike = arc_on, None
    if split_strike:
        sustained = _sustained_start(x, t, runs, start, end, lo, plateau)
        sustained_on = _onset(x, t, sustained, low, half)
        ss = smooth_s if strike_smooth_s is None else strike_smooth_s
        xs = x if ss == smooth_s else _smooth(raw, int(round(ss / period_s)))
        s_levels = _levels(xs)
        if s_levels is not None:
            s_lo, s_plateau = s_levels
            level = high_frac if strike_level_frac is None else strike_level_frac
            s_level = s_lo + level * (s_plateau - s_lo)
            found = _strike_before(xs, t, _runs(xs >= s_level), t[sustained],
                                   s_lo + min(STRIKE_QUIET_FRAC, level) * (s_plateau - s_lo))
            if found is not None:
                i0, i1 = found
                strike = [float(t[i0]), float(t[i1])]
                arc_on = _onset(xs, t, i0, s_lo + min(low_frac, level) * (s_plateau - s_lo),
                                period_s / 2 + ss / 2)
    after = np.flatnonzero(x[end + 1:] <= low)
    off_hi = t[end + 1 + after[0]] if after.size else t[-1]
    return {
        "arc_on_s": arc_on,
        "arc_off_s": [float(t[end] - half), float(off_hi + half)],
        "thresholds": {"floor": float(lo), "plateau": float(plateau),
                       "low": float(low), "high": float(high), "log10": log_scale,
                       "smooth_s": smooth_s},
        "runs_above_high": len(merged),
        # evidence only: the strike burst(s) and the onset of the arc that follows them
        "strike_s": strike,
        "sustained_arc_on_s": sustained_on,
    }


def _sustained_start(x, t, runs, start, end, floor, plateau) -> int:
    """Index where the sustained arc starts: leading strike bursts merged into the
    chosen arc are skipped (a burst of at most ``STRIKE_MAX_S``, then a gap of at
    least ``STRIKE_GAP_S`` whose mean stays within ``STRIKE_QUIET_FRAC`` of the floor)."""
    quiet = floor + STRIKE_QUIET_FRAC * (plateau - floor)
    k0 = next((i for i, r in enumerate(runs) if r[0] == start), None)
    if k0 is None:  # cannot happen today: start always comes from a run; guard refactors
        return int(start)
    k = k0
    while k + 1 < len(runs) and runs[k + 1][1] <= end:
        (a0, a1), (b0, _) = runs[k], runs[k + 1]
        gap = x[a1 + 1:b0]
        if not (t[a1] - t[a0] <= STRIKE_MAX_S and t[b0] - t[a1] >= STRIKE_GAP_S
                and gap.size and float(gap.mean()) <= quiet
                and t[b0] - t[runs[k0][0]] <= STRIKE_WINDOW_S):
            break
        k += 1
    return int(runs[k][0])


def _strike_before(x, t, runs, t_sustained: float, quiet: float) -> tuple[int, int] | None:
    """(first index, last index) of the strike burst(s) before the sustained arc, or None.

    Bursts are runs above threshold that start at most ``STRIKE_WINDOW_S`` before the
    sustained arc, last at most ``STRIKE_MAX_S`` and are followed by a quiet gap
    of at least ``STRIKE_GAP_S`` (mean within ``STRIKE_QUIET_FRAC`` of the floor).
    """
    bursts = []
    for k, (a0, a1) in enumerate(runs):
        if t[a0] < t_sustained - STRIKE_WINDOW_S or t[a1] > t_sustained - STRIKE_GAP_S:
            continue
        nxt = runs[k + 1][0] if k + 1 < len(runs) else len(x)
        gap = x[a1 + 1:nxt]
        gap_s = (t[nxt] if nxt < len(x) else t[-1]) - t[a1]
        if (t[a1] - t[a0] <= STRIKE_MAX_S and gap_s >= STRIKE_GAP_S
                and gap.size and float(gap.mean()) <= quiet):
            bursts.append((int(a0), int(a1)))
    return (bursts[0][0], bursts[-1][1]) if bursts else None


def _mid(interval) -> float:
    return (interval[0] + interval[1]) / 2


def fit_fixed_scale(stream: dict, sensor: dict, scale: float) -> dict:
    """Offset from arc-on at a fixed scale; arc-off is the hold-out residual."""
    def half(interval):
        return (interval[1] - interval[0]) / 2

    offset = _mid(sensor["arc_on_s"]) - scale * _mid(stream["arc_on_s"])
    offset_half = half(sensor["arc_on_s"]) + scale * half(stream["arc_on_s"])
    residual = _mid(sensor["arc_off_s"]) - (scale * _mid(stream["arc_off_s"]) + offset)
    spread = half(sensor["arc_off_s"]) + scale * half(stream["arc_off_s"]) + offset_half
    return {
        "scale": float(scale), "offset_s": float(offset),
        "offset_uncertainty_s": float(offset_half),
        "holdout": [{"id": "arc_off", "midpoint_residual_s": float(residual),
                     "residual_interval_s": [float(residual - spread), float(residual + spread)]}],
    }


def two_point_rate(stream: dict, sensor: dict) -> dict:
    """Diagnostic only: the rate implied by both boundaries (no hold-out remains)."""
    ds = _mid(sensor["arc_off_s"]) - _mid(sensor["arc_on_s"])
    dv = _mid(stream["arc_off_s"]) - _mid(stream["arc_on_s"])
    width = sum(i[1] - i[0] for i in (stream["arc_on_s"], stream["arc_off_s"],
                                       sensor["arc_on_s"], sensor["arc_off_s"])) / 2
    return {"scale": float(ds / dv) if dv > 0 else None,
            "scale_half_width": float(width / dv) if dv > 0 else None,
            "sensor_arc_s": float(ds), "stream_arc_s": float(dv)}


def interior_video_audio(video_t, brightness, audio_t, rms, offset_s: float,
                         arc_s, window_s: float = 4.0, step_s: float = 3.0,
                         search_s: float = 0.5, min_cc: float = 0.3,
                         min_sharpness: float = 1.3) -> list[dict]:
    """Lag of audio RMS behind video brightness in windows inside the arc.

    ``offset_s`` is the expected audio-minus-video lag from the boundary maps.
    Only windows whose correlation peak clears both thresholds are returned.
    """
    def z(v):
        v = v - v.mean()
        s = v.std()
        return v / s if s > 0 else v

    step = 1 / 60
    lags = np.arange(-search_s, search_s + step / 2, step)
    out = []
    for centre in np.arange(arc_s[0] + window_s, arc_s[1] - window_s + 1e-9, step_s):
        grid = np.arange(centre - window_s / 2, centre + window_s / 2, 1 / 30)
        a = z(np.interp(grid, video_t, brightness))
        cc = np.array([a @ z(np.interp(grid + offset_s + lag, audio_t, rms)) / grid.size
                       for lag in lags])
        k = int(np.argmax(cc))
        if k in (0, lags.size - 1):  # peak on the search edge: no lag was found
            continue
        far = np.abs(lags - lags[k]) > 0.15
        sharp = cc[k] / max(cc[far].max(), 1e-9) if far.any() else np.inf
        if cc[k] >= min_cc and sharp >= min_sharpness:
            out.append({"video_s": float(centre), "residual_s": float(lags[k]),
                        "correlation": float(cc[k]), "sharpness": float(sharp)})
    return out


def _ffprobe(path: Path) -> dict | None:
    if not shutil.which("ffprobe"):
        return None
    done = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=r_frame_rate,avg_frame_rate,time_base:format_tags=software,encoder",
         "-of", "json", str(path)], capture_output=True, text=True)
    if done.returncode:
        return None
    info = json.loads(done.stdout)
    stream = (info.get("streams") or [{}])[0]
    return {**stream, "format_tags": info.get("format", {}).get("tags", {})}


def _verdict(fit: dict, boundaries_ok: bool, extra: list[dict] = ()) -> tuple[str, list[str]]:
    reasons = []
    if not boundaries_ok:
        reasons.append("arc boundaries not detected")
    for h in fit.get("holdout", []):
        if abs(h["midpoint_residual_s"]) > HOLDOUT_TOLERANCE_S:
            reasons.append(f"{h['id']} hold-out residual {h['midpoint_residual_s']:+.3f} s "
                           f"exceeds ±{HOLDOUT_TOLERANCE_S} s")
    bad = [e["residual_s"] for e in extra if abs(e["residual_s"]) > HOLDOUT_TOLERANCE_S]
    if bad:  # a video-audio lag cannot say which of the two maps is wrong, so both fail
        reasons.append(f"{len(bad)} interior video-audio window(s) off by up to "
                       f"{max(bad, key=abs):+.3f} s")
    return ("rejected" if reasons else "candidate"), reasons


def build_clock_map(sample_dir: str | Path, episode_id: str | None = None,
                    capture_fps: float = ASSUMED_CAPTURE_FPS) -> dict:
    sample_dir = Path(sample_dir)
    stem = sample_dir.name
    paths = {k: sample_dir / f"{stem}.{ext}" for k, ext in
             (("sensors", "csv"), ("video", "avi"), ("audio", "flac"))}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    table = load_sensor_table(paths["sensors"], on_non_increasing="drop")
    if table.timestamps_s is None:
        raise ValueError("sensor CSV has no Date/Time: no reference clock")
    ts = table.timestamps_s
    gaps = np.diff(ts)
    sensor_b = detect_boundaries(table.column(CURRENT_COLUMN), ts, float(np.median(gaps)),
                                 strike_level_frac=STRIKE_LEVEL_FRAC["sensors"])
    voltage_b = (detect_boundaries(table.column(VOLTAGE_COLUMN), ts, float(np.median(gaps)))
                 if VOLTAGE_COLUMN in table.columns else None)

    video = scan_video(paths["video"])
    vt = video.frame_times_s()
    video_b = detect_boundaries(video.brightness, vt, 1 / video.fps, smooth_s=SMOOTH_S,
                                merge_gap_s=VIDEO_MERGE_GAP_S,
                                strike_smooth_s=VIDEO_STRIKE_SMOOTH_S,
                                strike_level_frac=STRIKE_LEVEL_FRAC["video"])

    with sf.SoundFile(paths["audio"]) as file:
        sr, n_samples = file.samplerate, len(file)
        samples = file.read(dtype="float32", always_2d=True)[:, 0]
    rms, at = audio_rms_envelope(samples, sr, AUDIO_WINDOW_S)
    at = at + AUDIO_WINDOW_S / 2
    audio_b = detect_boundaries(rms, at, AUDIO_WINDOW_S, log_scale=True, smooth_s=SMOOTH_S,
                                strike_level_frac=STRIKE_LEVEL_FRAC["audio"])

    streams = {}
    for name, b, scale, nominal in (
        ("video", video_b, video.fps / capture_fps, 1.0),
        ("audio", audio_b, 1.0, None),
    ):
        entry = {"boundaries": b, "model": "fixed_scale_offset_from_arc_on"}
        if b and sensor_b:
            fit = fit_fixed_scale(b, sensor_b, scale)
            entry.update(fit)
            entry["two_point_diagnostic"] = two_point_rate(b, sensor_b)
            if nominal is not None:
                entry["nominal_fps_alternative"] = fit_fixed_scale(b, sensor_b, nominal)
        streams[name] = entry

    interior = []
    if video_b and audio_b and sensor_b and "offset_s" in streams["video"]:
        v, a = streams["video"], streams["audio"]
        expected = (v["offset_s"] - a["offset_s"])  # audio_t = (v.scale*t_v + v.off - a.off)
        arc = [_mid(video_b["arc_on_s"]), _mid(video_b["arc_off_s"])]
        interior = interior_video_audio(vt * v["scale"], video.brightness, at, rms,
                                        expected, [x * v["scale"] for x in arc])
    for name in ("video", "audio"):
        entry = streams[name]
        entry["status"], entry["reasons"] = _verdict(
            entry, bool(entry["boundaries"] and sensor_b), interior)
    streams["sensors"] = {"boundaries": sensor_b, "voltage_boundaries": voltage_b,
                          "model": "reference", "scale": 1.0, "offset_s": 0.0,
                          "status": "candidate" if sensor_b else "rejected",
                          "reasons": [] if sensor_b else ["arc boundaries not detected"]}

    duplicates = video.duplicate_indices
    if video_b:
        arc = (vt[duplicates] > video_b["arc_on_s"][1]) & (vt[duplicates] < video_b["arc_off_s"][0])
        duplicates = duplicates[arc]
    tests = _tests(streams, video, gaps, sr, n_samples, interior, capture_fps, len(duplicates))
    return {
        "clock_map_version": CLOCK_MAP_VERSION, "method_version": METHOD_VERSION,
        "episode_id": episode_id or stem, "sample_id": stem,
        "created": date.today().isoformat(), "reference": "sensor_csv",
        "mapping": "t_sensor = scale * t_stream + offset_s (seconds from each file's start)",
        "inputs": {k: {"file": p.name, "sha256": _sha256(p), "bytes": p.stat().st_size}
                   for k, p in paths.items()},
        "stream_facts": {
            "video": {"header_fps": video.fps, "frames": video.frame_count,
                      "assumed_capture_fps": capture_fps,
                      "duplicate_frames_in_arc": len(duplicates),
                      "container": _ffprobe(paths["video"])},
            "audio": {"sample_rate_hz": sr, "samples": int(n_samples),
                      "duration_s": n_samples / sr},
            "sensors": {"rows": len(table), "first_timestamp_local": table.first_timestamp_local,
                        "timezone": None, "gap_median_s": float(np.median(gaps)),
                        "gap_p05_p95_s": [float(np.percentile(gaps, 5)),
                                          float(np.percentile(gaps, 95))],
                        "timestamp_repair": table.timestamp_repair},
        },
        "streams": streams,
        "interior_video_audio": interior,
        "tests": tests,
        "clock_alignment_verified": False,
        "review": None,
    }


def _tests(streams, video, gaps, sr, n_samples, interior, capture_fps, duplicates) -> dict:
    v, a, s = streams["video"], streams["audio"], streams["sensors"]

    def residual(entry):
        h = entry.get("holdout") or [{}]
        return h[0].get("midpoint_residual_s")

    def passes(r):
        return r is not None and abs(r) <= HOLDOUT_TOLERANCE_S

    vd = v.get("two_point_diagnostic") or {}
    nominal = v.get("nominal_fps_alternative")
    return {
        "arc_on": {"detected": {k: bool(e["boundaries"]) for k, e in streams.items()},
                   "note": "used to fit offsets; not independent"},
        "arc_off": {"video_residual_s": residual(v), "audio_residual_s": residual(a),
                    "passed": passes(residual(v)) and passes(residual(a))},
        "drift": {"video_two_point_scale": vd.get("scale"),
                  "video_fixed_scale": v.get("scale"),
                  "audio_two_point_scale": (a.get("two_point_diagnostic") or {}).get("scale"),
                  "interior_windows": len(interior),
                  "note": "constant rate assumed; within-weld drift observable only via interior windows"},
        "frame_accuracy": {
            "header_fps": video.fps, "assumed_capture_fps": capture_fps,
            "effective_fps_from_arc": (video.fps * vd["stream_arc_s"] / vd["sensor_arc_s"]
                                       if vd.get("sensor_arc_s") else None),
            "residual_at_header_fps_s": residual(nominal) if nominal else None,
            "residual_at_assumed_fps_s": residual(v),
            "duplicate_frames_in_arc": int(duplicates)},
        "audio_accuracy": {"sample_rate_hz": sr, "samples": int(n_samples),
                           "scale_fixed": 1.0, "arc_off_residual_s": residual(a)},
        "residuals": {"tolerance_s": HOLDOUT_TOLERANCE_S,
                      "holdouts": {k: streams[k].get("holdout") for k in ("video", "audio")},
                      "interior_max_abs_s": (max(abs(e["residual_s"]) for e in interior)
                                             if interior else None),
                      "sensor_resolution_s": float(np.median(gaps))},
    }


def clock_evidence_from_map(clock_map: dict, review: dict | None = None) -> dict:
    """Evidence for ``multimodal_benchmark.fusion_gate`` from a map and its review."""
    streams = [clock_map["streams"][k] for k in ("video", "audio")]
    passed = all(s.get("status") == "candidate" for s in streams)
    approved = bool(review and review.get("decision") == "approved"
                    and review.get("clock_map_sha256") == map_digest(clock_map))
    return {"independent_holdout_passed": passed,
            "review_status": "approved" if approved and passed else "pending",
            "source": clock_map["method_version"]}


def map_digest(clock_map: dict) -> str:
    """Canonical digest a review is bound to; editing the map invalidates the review."""
    return hashlib.sha256(json.dumps(clock_map, sort_keys=True).encode()).hexdigest()


def write_review(map_path: Path, reviewer: str, decision: str, note: str = "") -> Path:
    """Create-only human review record next to the map. Maps are never edited."""
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be approved or rejected")
    clock_map = json.loads(Path(map_path).read_text())
    if decision == "approved" and not clock_evidence_from_map(clock_map)["independent_holdout_passed"]:
        raise ValueError("cannot approve a map whose hold-out checks did not pass")
    out = Path(map_path).with_suffix(".review.json")
    write_create_only(out, {"clock_map": Path(map_path).name,
                            "clock_map_sha256": map_digest(clock_map),
                            "reviewer": reviewer, "decision": decision, "note": note,
                            "date": date.today().isoformat()})
    return out


def write_create_only(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def summarize(maps: list[dict]) -> dict:
    rows = []
    for m in maps:
        f = m["tests"]["frame_accuracy"]
        rows.append({"sample_id": m["episode_id"], "header_fps": f["header_fps"],
                     "effective_fps": f["effective_fps_from_arc"],
                     "video_residual_s": m["tests"]["arc_off"]["video_residual_s"],
                     "audio_residual_s": m["tests"]["arc_off"]["audio_residual_s"],
                     "video_residual_at_header_fps_s": f["residual_at_header_fps_s"],
                     "video_status": m["streams"]["video"]["status"],
                     "audio_status": m["streams"]["audio"]["status"],
                     "video_offset_s": m["streams"]["video"].get("offset_s"),
                     "audio_offset_s": m["streams"]["audio"].get("offset_s"),
                     "reasons": m["streams"]["video"]["reasons"] + m["streams"]["audio"]["reasons"]})
    groups = {}
    for r in rows:
        if r["effective_fps"] is not None:
            groups.setdefault(str(r["header_fps"]), []).append(r["effective_fps"])
    return {"method_version": METHOD_VERSION, "welds": len(rows),
            "candidates_both_streams": sum(r["video_status"] == r["audio_status"] == "candidate"
                                           for r in rows),
            "effective_fps_by_header": {k: {"n": len(v), "median": float(np.median(v)),
                                            "min": float(min(v)), "max": float(max(v))}
                                        for k, v in groups.items()},
            "rows": rows}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write one clock map per weld plus summary.json")
    build.add_argument("sample_root", type=Path, help="searched for **/<stem>/<stem>.avi")
    build.add_argument("out_dir", type=Path)
    build.add_argument("--capture-fps", type=float, default=ASSUMED_CAPTURE_FPS)
    review = sub.add_parser("review", help="record a human decision on one map")
    review.add_argument("clock_map", type=Path)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--decision", required=True, choices=["approved", "rejected"])
    review.add_argument("--note", default="")
    args = parser.parse_args(argv)
    if args.command == "review":
        print(write_review(args.clock_map, args.reviewer, args.decision, args.note))
        return 0
    maps = []
    for avi in sorted(args.sample_root.glob("**/*.avi")):
        sample_dir = avi.parent
        if avi.stem != sample_dir.name:
            continue
        rel = sample_dir.relative_to(args.sample_root).as_posix()
        out = args.out_dir / rel / f"{sample_dir.name}.clockmap.v{CLOCK_MAP_VERSION}.json"
        if out.exists():
            existing = json.loads(out.read_text())
            if existing.get("method_version") != METHOD_VERSION:
                raise SystemExit(f"{out} was made by {existing.get('method_version')}, "
                                 f"not {METHOD_VERSION}: write to a new OUT_DIR")
            maps.append(existing)
            print(f"exists  {rel}")
            continue
        try:
            clock_map = build_clock_map(sample_dir, episode_id=rel, capture_fps=args.capture_fps)
        except (OSError, ValueError) as exc:
            print(f"failed  {rel}: {exc}")
            continue
        write_create_only(out, clock_map)
        maps.append(clock_map)
        v, a = clock_map["streams"]["video"], clock_map["streams"]["audio"]
        print(f"{v['status']:9s} video / {a['status']:9s} audio  {rel}")
    summary = summarize(maps)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{summary['candidates_both_streams']}/{summary['welds']} welds candidate on both streams")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
