"""WeldOps data contract v2: episodes, splits, timelines and window indexes.

Implements docs/DATA_CONTRACT.md. The chain of keys is

    session -> WeldEpisode -> Timeline -> Window -> Embedding / Feature

and nothing downstream changes an episode's identity: ``episode_id`` is derived
from the manifest's ``SUBDIRS`` and nothing else.

Usage (all outputs are create-only and private; keep them under ~/weldops-private):

    python -m weldfusion.contract episodes MANIFEST.csv INVENTORY.json OUT_DIR
    python -m weldfusion.contract splits   MANIFEST.csv OUT_DIR/episodes.v2.0.0.jsonl OUT_DIR
    python -m weldfusion.contract timelines OUT_DIR/episodes.v2.0.0.jsonl CLOCKMAP_ROOT OUT_DIR
    python -m weldfusion.contract windows  OUT_DIR/episodes.v2.0.0.jsonl \
        OUT_DIR/timelines.v2.0.0.jsonl SAMPLE_ROOT OUT_DIR
    python -m weldfusion.contract validate OUT_DIR/episodes.v2.0.0.jsonl OUT_DIR/splits.v2.0.0.jsonl.gz \
        [--timelines T] [--windows W] [--inventory INVENTORY.json] [--sample-root SAMPLE_ROOT]

Only numpy and the standard library are needed. Tables are written as Parquet
when the output name ends in .parquet and pyarrow is installed, otherwise as
gzip-compressed JSON Lines.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

CONTRACT_VERSION = "2.0.0"
DATASET = "Intel Robotic Welding Multimodal Dataset"
INVENTORY_PREFIX = "raid/intel_robotic_welding_dataset/"
RECIPE_FIELDS = ("WELD_TYPE", "STEEL_TYPE", "THICKNESS_MM", "CURRENT_A", "VOLTAGE_V",
                 "GAS_BAR", "ROBOT_SPEED_CPM")
SESSION_SEEDS = (0, 1, 2, 3, 4)
REFERENCE_SEEDS = (7,)  # earlier audio runs; kept as a reference, not a result
SENSOR_PERIOD_S = 0.116  # ~9 Hz sensor log; floor for any alignment uncertainty
DEFAULT_WINDOW_SPEC = {"window_spec_id": "w1000-h500", "width_s": 1.0, "hop_s": 0.5,
                       "grid_origin_ref_s": 0.0}
MODALITIES = ("sensors", "video", "audio")
LATENCY_UNIDENTIFIABLE = {
    "value_s": None, "identifiable": False, "absorbed_into_offset": True,
    "note": "arc boundaries give relative offsets only; a constant capture delay "
            "is indistinguishable from a clock offset without a separate sync event",
}


# ---------------------------------------------------------------- identity

def episode_id_for(source_key: str) -> str:
    """Same rule as episode_export: stem plus 12 hex digits of sha256(SUBDIRS)."""
    source_key = source_key.strip()
    stem = source_key.rstrip("/").split("/")[-1]
    return f"intel-{stem}-{hashlib.sha256(source_key.encode()).hexdigest()[:12]}"


def recipe_id_for(row: dict) -> str:
    """Hash of the seven recipe fields E00 uses (scripts/recipe_leakage_check.py)."""
    key = "|".join(str(row[f]).strip() for f in RECIPE_FIELDS)
    return "recipe-" + hashlib.sha256(key.encode()).hexdigest()[:10]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value):
    value = (value or "").strip()
    if not value:
        return None
    number = float(value)
    return int(number) if number.is_integer() else number


# ---------------------------------------------------------------- episodes (step 1)

def load_inventory(path: str | Path, prefix: str = INVENTORY_PREFIX) -> dict:
    """{dataset-relative path: {"sha256", "bytes"}} from inventory-v1.json."""
    members = json.loads(Path(path).read_text())["members"]
    out = {}
    for m in members:
        p = m["archive_path"]
        if p.startswith(prefix):
            out[p[len(prefix):]] = {"sha256": m["sha256"], "bytes": m["size_bytes"]}
    return out


def build_episode(row: dict, inventory: dict, provenance: dict,
                  uri_prefix: str | None = None) -> dict:
    source_key = row["SUBDIRS"].strip()
    stem = source_key.rstrip("/").split("/")[-1]

    def file_ref(relative: str) -> dict:
        entry = inventory.get(relative)
        uri = f"{uri_prefix.rstrip('/')}/{relative}" if uri_prefix else relative
        return {"path": relative, "uri": uri,
                "sha256": entry["sha256"] if entry else None,
                "bytes": entry["bytes"] if entry else None}

    images = sorted(k for k in inventory
                    if k.startswith(f"{source_key}/images/") and k.endswith(".jpg"))
    return {
        "schema_version": CONTRACT_VERSION,
        "episode_id": episode_id_for(source_key),
        "source": {"kind": "recorded", "dataset": DATASET, "source_key": source_key,
                   "session_id": row["DIRECTORY"].strip(), "sample_stem": stem,
                   "use": "research"},
        "process": {"weld_type": row["WELD_TYPE"].strip(),
                    "steel_type": row["STEEL_TYPE"].strip(),
                    "thickness_mm": _number(row["THICKNESS_MM"])},
        "recipe": {"recipe_id": recipe_id_for(row),
                   "current_a": _number(row["CURRENT_A"]),
                   "voltage_v": _number(row["VOLTAGE_V"]),
                   "gas_bar": _number(row["GAS_BAR"]),
                   "robot_speed_cpm": _number(row["ROBOT_SPEED_CPM"])},
        "labels": {"category": row["CATEGORY"].strip(), "label_level": "weld",
                   "label_source": "intel_manifest"},
        "files": {"sensors": file_ref(f"{source_key}/{stem}.csv"),
                  "video": file_ref(f"{source_key}/{stem}.avi"),
                  "audio": file_ref(f"{source_key}/{stem}.flac"),
                  "post_weld_images": [file_ref(k) for k in images]},
        "provenance": provenance,
        "timeline_refs": [],
    }


def build_episodes(manifest: str | Path, inventory: str | Path | dict,
                   uri_prefix: str | None = None, code_commit: str | None = None) -> list[dict]:
    manifest = Path(manifest)
    inv = inventory if isinstance(inventory, dict) else load_inventory(inventory)
    provenance = {"manifest_sha256": _sha256_file(manifest),
                  "inventory_sha256": (None if isinstance(inventory, dict)
                                       else _sha256_file(Path(inventory))),
                  "exporter": f"weldfusion.contract {CONTRACT_VERSION}",
                  "code_commit": code_commit, "created": date.today().isoformat()}
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return [build_episode(r, inv, provenance, uri_prefix) for r in rows]


def validate_episodes(episodes: list[dict]) -> dict:
    """Checks from DATA_CONTRACT.md section 1. Returns a report; `ok` is False on any error."""
    errors = []
    ids = Counter(e["episode_id"] for e in episodes)
    keys = Counter(e["source"]["source_key"] for e in episodes)
    errors += [f"duplicate episode_id {k}" for k, n in ids.items() if n > 1]
    errors += [f"duplicate source_key {k}" for k, n in keys.items() if n > 1]

    categories = defaultdict(set)
    for e in episodes:
        categories[e["source"]["session_id"]].add(e["labels"]["category"])
    errors += [f"session {s} has categories {sorted(c)}" for s, c in categories.items()
               if len(c) != 1]

    missing = [(e["episode_id"], m) for e in episodes for m in MODALITIES
               if not e["files"][m]["sha256"]]
    errors += [f"{eid}: no {m} file in inventory" for eid, m in missing]

    # Same stem in more than one session (finding A): same recording or not?
    by_stem = defaultdict(list)
    for e in episodes:
        by_stem[e["source"]["sample_stem"]].append(e)
    shared_stems = []
    for stem, group in sorted(by_stem.items()):
        if len(group) < 2:
            continue
        identical = {m: len({g["files"][m]["sha256"] for g in group}) == 1 for m in MODALITIES}
        shared_stems.append({"sample_stem": stem,
                             "source_keys": [g["source"]["source_key"] for g in group],
                             "identical_files": identical})
        if any(identical.values()):
            errors.append(f"stem {stem}: identical {[m for m, v in identical.items() if v]} "
                          f"files in {len(group)} episodes")

    # Byte-identical media anywhere in the dataset would leak across splits.
    byte_duplicates = {}
    for m in MODALITIES:
        owners = defaultdict(list)
        for e in episodes:
            if e["files"][m]["sha256"]:
                owners[e["files"][m]["sha256"]].append(e["episode_id"])
        groups = [v for v in owners.values() if len(v) > 1]
        byte_duplicates[m] = groups
        errors += [f"identical {m} file in {g}" for g in groups]

    return {
        "ok": not errors, "errors": errors,
        "episodes": len(episodes), "unique_episode_ids": len(ids),
        "sessions": len(categories),
        "categories": dict(sorted(Counter(e["labels"]["category"] for e in episodes).items())),
        "recipes": len({e["recipe"]["recipe_id"] for e in episodes}),
        "shared_sample_stems": len(shared_stems),
        "shared_sample_stems_identical_recordings": sum(
            any(s["identical_files"].values()) for s in shared_stems),
        "shared_sample_stem_detail": shared_stems,
        "byte_identical_file_groups": {m: len(g) for m, g in byte_duplicates.items()},
        "post_weld_images": sum(len(e["files"]["post_weld_images"]) for e in episodes),
    }


# ---------------------------------------------------------------- splits

def build_split_assignments(manifest: str | Path, episodes: list[dict],
                            seeds=SESSION_SEEDS, reference_seeds=REFERENCE_SEEDS) -> list[dict]:
    """One row per (protocol, seed, episode). Uses the existing session_resplit."""
    from .audio_experiment import cohort_from_manifest, session_resplit

    manifest = Path(manifest)
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        cohort = cohort_from_manifest(list(csv.DictReader(file)))
    by_key = {e["source"]["source_key"]: e for e in episodes}
    if set(by_key) != {w["sample_id"] for w in cohort}:
        raise ValueError("episodes and manifest disagree on SUBDIRS")
    version = {"split_version": CONTRACT_VERSION,
               "manifest_sha256": _sha256_file(manifest)}

    def rows(protocol, seed, assigned, reference=False):
        return [{"protocol": protocol, "seed": seed, "reference_only": reference,
                 "session_id": w["session_id"],
                 "episode_id": by_key[w["sample_id"]]["episode_id"],
                 "split": w["split"], **version} for w in assigned]

    out = rows("paper", None, cohort)
    for seed in seeds:
        out += rows("session", seed, session_resplit(cohort, seed=seed))
    for seed in reference_seeds:
        out += rows("session", seed, session_resplit(cohort, seed=seed), reference=True)
    return out


def validate_splits(rows: list[dict], episodes: list[dict]) -> dict:
    errors = []
    category = {e["episode_id"]: e["labels"]["category"] for e in episodes}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["protocol"], r["seed"])].append(r)
    summary = {}
    for (protocol, seed), group in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or -1)):
        name = f"{protocol}" + ("" if seed is None else f"/seed{seed}")
        if len({r["episode_id"] for r in group}) != len(episodes):
            errors.append(f"{name}: does not cover every episode exactly once")
        bad_train = [r for r in group if r["split"] == "TRAIN"
                     and category[r["episode_id"]].lower() != "good"]
        if bad_train:
            errors.append(f"{name}: {len(bad_train)} defective welds in TRAIN")
        sessions = defaultdict(set)
        for r in group:
            sessions[r["session_id"]].add(r["split"])
        spanning = sum(len(s) > 1 for s in sessions.values())
        if protocol == "session" and spanning:
            errors.append(f"{name}: {spanning} sessions span more than one split")
        summary[name] = {"welds": dict(Counter(r["split"] for r in group)),
                         "sessions_spanning_splits": spanning}
    return {"ok": not errors, "errors": errors, "protocols": summary}


# ---------------------------------------------------------------- timelines (step 2)

def map_digest(clock_map: dict) -> str:
    """Same canonical digest as clocksync.map_digest (a review is bound to it)."""
    return hashlib.sha256(json.dumps(clock_map, sort_keys=True).encode()).hexdigest()


def _stream_duration_s(name: str, facts: dict) -> float | None:
    f = facts.get(name) or {}
    if name == "video" and f.get("frames") and f.get("header_fps"):
        return f["frames"] / f["header_fps"]
    if name == "audio" and f.get("samples") and f.get("sample_rate_hz"):
        return f["samples"] / f["sample_rate_hz"]
    if name == "sensors" and f.get("rows") and f.get("gap_median_s"):
        return (f["rows"] - 1) * f["gap_median_s"]  # approximate; windows use the real CSV
    return None


def timeline_from_clock_map(clock_map: dict, episode_id: str, clock_map_sha256: str,
                            clock_map_uri: str, review: dict | None = None,
                            review_uri: str | None = None) -> dict:
    """Wrap a clock map (and optional review) as a Timeline (DATA_CONTRACT.md section 3)."""
    approved = bool(review and review.get("decision") == "approved"
                    and review.get("clock_map_sha256") == map_digest(clock_map))
    facts = clock_map.get("stream_facts", {})
    period = (facts.get("sensors") or {}).get("gap_median_s") or SENSOR_PERIOD_S
    streams = {}
    for name in MODALITIES:
        s = clock_map["streams"][name]
        scale, offset = s.get("scale"), s.get("offset_s")
        if name == "sensors":
            status = "approved" if approved and s["status"] == "candidate" else s["status"]
        else:
            status = s["status"]
        unc = s.get("offset_uncertainty_s", 0.0 if name == "sensors" else None)
        residuals = [h["midpoint_residual_s"] for h in s.get("holdout", [])]
        alignment_unc = None
        if unc is not None:
            alignment_unc = max([unc, period] + [abs(r) for r in residuals])
        duration = _stream_duration_s(name, facts)
        span = None
        if duration is not None and scale is not None and offset is not None:
            span = [offset, scale * duration + offset]
        two = s.get("two_point_diagnostic") or {}
        streams[name] = {
            "status": status, "reasons": s.get("reasons", []),
            "scale": scale, "offset_s": offset,
            "offset_interval_s": (None if unc is None or offset is None
                                  else [offset - unc, offset + unc]),
            "drift": None if name == "sensors" else {
                "fixed_scale": scale, "two_point_scale": two.get("scale"),
                "two_point_half_width": two.get("scale_half_width"),
                "interior_windows": len([w for w in clock_map.get("interior_video_audio", [])])},
            "latency": None if name == "sensors" else LATENCY_UNIDENTIFIABLE,
            "holdout_residuals": s.get("holdout", []),
            "alignment_uncertainty_s": alignment_unc,
            "stream_duration_s": duration,
            "capture_span_ref_s": span,
            "capture_span_approximate": name == "sensors",
            "arc_evidence_stream_s": {  # detections with intervals: evidence, not labels
                k: (s.get("boundaries") or {}).get(k) for k in ("arc_on_s", "arc_off_s")},
        }
    both = all(streams[m]["status"] in ("candidate", "approved") for m in ("video", "audio"))
    if approved and both:
        for m in ("video", "audio"):
            streams[m]["status"] = "approved"
        overall = "approved"
    elif both:
        overall = "candidate"
    elif any(streams[m]["status"] == "candidate" for m in ("video", "audio")):
        overall = "partial"
    else:
        overall = "rejected"
    return {
        "schema_version": CONTRACT_VERSION,
        "timeline_id": f"{episode_id}:tl-{clock_map_sha256[:8]}",
        "episode_id": episode_id,
        "reference": "sensor_csv", "time_origin": "first sensor CSV row",
        "mapping": "t_ref = scale * t_stream + offset_s",
        "clock_map_uri": clock_map_uri, "clock_map_sha256": clock_map_sha256,
        "clock_map_version": clock_map.get("clock_map_version"),
        "method_version": clock_map.get("method_version"),
        "review_uri": review_uri, "review_decision": (review or {}).get("decision"),
        "review_bound_to_map": approved,
        "status": overall,
        "stream_facts": facts,
        "streams": streams,
    }


def build_timelines(episodes: list[dict], clock_map_root: str | Path) -> tuple[list[dict], dict]:
    """One Timeline per clock map found under the root (``*.clockmap.v*.json``)."""
    by_key = {e["source"]["source_key"]: e for e in episodes}
    by_stem = defaultdict(list)
    for e in episodes:
        by_stem[e["source"]["sample_stem"]].append(e)
    out, unmatched = [], []
    for path in sorted(Path(clock_map_root).rglob("*.clockmap.v*.json")):
        raw = path.read_bytes()
        clock_map = json.loads(raw)
        key = clock_map.get("episode_id", "")
        episode = by_key.get(key)
        if episode is None:  # older maps: fall back to the stem, only if unambiguous
            candidates = by_stem.get(clock_map.get("sample_id", ""), [])
            episode = candidates[0] if len(candidates) == 1 else None
        if episode is None:
            unmatched.append(str(path))
            continue
        review_path = path.with_suffix(".review.json")
        review = json.loads(review_path.read_text()) if review_path.is_file() else None
        out.append(timeline_from_clock_map(
            clock_map, episode["episode_id"], hashlib.sha256(raw).hexdigest(), str(path),
            review, str(review_path) if review else None))
    return out, {"timelines": len(out), "unmatched_clock_maps": unmatched,
                 "status": dict(Counter(t["status"] for t in out))}


# ---------------------------------------------------------------- window index (step 3)

def _largest_empty_s(samples: np.ndarray, start: float, end: float) -> float:
    """Longest stretch of [start, end) with no sample (the window lies inside the capture)."""
    points = np.concatenate([[start], samples, [end]])
    return float(np.max(np.diff(points)))


def _region(start: float, end: float, arc_on, arc_off) -> str | None:
    if not arc_on or not arc_off:
        return None
    if end <= arc_on[0]:
        return "pre_arc"
    if start >= arc_off[1]:
        return "post_arc"
    if start >= arc_on[1] and end <= arc_off[0]:
        return "arc"
    return "boundary"


def stream_sample_times(timeline: dict, sensor_times_s: np.ndarray | None) -> dict:
    """Native sample times on each stream's own clock. Video PTS are exactly n / header_fps."""
    facts = timeline["stream_facts"]
    out = {}
    if sensor_times_s is not None:
        out["sensors"] = np.asarray(sensor_times_s, dtype=np.float64)
    v, a = facts.get("video") or {}, facts.get("audio") or {}
    if v.get("frames") and v.get("header_fps"):
        out["video"] = np.arange(v["frames"]) / v["header_fps"]
    if a.get("samples") and a.get("sample_rate_hz"):
        out["audio"] = np.arange(a["samples"]) / a["sample_rate_hz"]
    return out


def _nominal_rate_hz(name: str, facts: dict, times: np.ndarray) -> float:
    f = facts.get(name) or {}
    if name == "video":
        return f["header_fps"]
    if name == "audio":
        return f["sample_rate_hz"]
    return 1.0 / float(np.median(np.diff(times)))


def build_windows(timeline: dict, sample_times: dict, spec: dict = DEFAULT_WINDOW_SPEC,
                  min_alignment: tuple = ("candidate", "approved")) -> list[dict]:
    """Window rows (one per window x modality) for one episode (DATA_CONTRACT.md section 4).

    Streams whose Timeline status is in ``min_alignment`` are windowed on the reference
    clock; others are windowed on their own clock (``clock = "stream_local"``) and must
    not be joined across modalities. Nothing is resampled and empty windows are kept.
    """
    width, hop, origin = spec["width_s"], spec["hop_s"], spec["grid_origin_ref_s"]
    facts = timeline["stream_facts"]
    streams = timeline["streams"]
    sensor_arc = streams["sensors"]["arc_evidence_stream_s"]

    mapped, local = {}, {}
    for name, times in sample_times.items():
        s = streams[name]
        if s["status"] in min_alignment and s["scale"] is not None and s["offset_s"] is not None:
            mapped[name] = times
        else:
            local[name] = times

    def span_ref(name, times):
        s = streams[name]
        period = 1.0 / _nominal_rate_hz(name, facts, times)
        end = times[-1] + period
        return s["scale"] * times[0] + s["offset_s"], s["scale"] * end + s["offset_s"]

    rows = []

    def emit(name, times, k_range, to_stream, clock, arc):
        s = streams[name]
        rate = _nominal_rate_hz(name, facts, times)
        period = 1.0 / rate
        cap_lo, cap_hi = times[0], times[-1] + period
        median_gap = float(np.median(np.diff(times))) if len(times) > 1 else period
        for k in k_range:
            t0 = origin + k * hop
            t1 = t0 + width
            a, b = to_stream(t0), to_stream(t1)
            i0, i1 = int(np.searchsorted(times, a, "left")), int(np.searchsorted(times, b, "left"))
            n_obs = i1 - i0
            n_exp = (b - a) * rate
            covered = max(0.0, min(b, cap_hi) - max(a, cap_lo))
            if covered <= 0:
                reason = "outside_capture"
            elif covered < (b - a) - 1e-9:
                reason = "partial_capture"
            elif name == "sensors" and _largest_empty_s(times[i0:i1], a, b) > 2 * median_gap:
                reason = "sensor_gap"
            else:
                reason = None
            rows.append({
                "window_id": f"{timeline['timeline_id']}:{spec['window_spec_id']}:{k:+05d}",
                "episode_id": timeline["episode_id"], "timeline_id": timeline["timeline_id"],
                "window_spec_id": spec["window_spec_id"], "k": k, "modality": name,
                "clock": clock,
                "t_start_ref_s": t0 if clock == "reference" else None,
                "t_end_ref_s": t1 if clock == "reference" else None,
                "t_start_stream_s": a, "t_end_stream_s": b,
                "native_rate_hz": rate, "first_index": i0, "end_index": i1,
                "n_expected": n_exp, "n_observed": n_obs,
                "coverage": min(1.0, n_obs / n_exp) if n_exp > 0 else 0.0,
                "missing_reason": reason,
                "alignment_status": s["status"] if clock == "reference" else "unmapped",
                "alignment_uncertainty_s": s["alignment_uncertainty_s"] if clock == "reference" else None,
                "region_hint": _region(a, b, *arc) if clock == "stream_local"
                               else _region(t0, t1, *sensor_arc_ref),
            })

    # Sensors are the reference (scale 1, offset 0), so sensor arc evidence is already on t_ref.
    sensor_arc_ref = (sensor_arc.get("arc_on_s"), sensor_arc.get("arc_off_s"))
    if mapped:
        spans = [span_ref(n, t) for n, t in mapped.items()]
        lo, hi = min(s[0] for s in spans), max(s[1] for s in spans)
        k_range = range(math.floor((lo - origin) / hop), math.ceil((hi - origin) / hop))
        for name, times in mapped.items():
            s = streams[name]
            emit(name, times, k_range,
                 lambda t, s=s: (t - s["offset_s"]) / s["scale"], "reference", None)
    for name, times in local.items():
        arc = streams[name]["arc_evidence_stream_s"]
        end = times[-1] + 1.0 / _nominal_rate_hz(name, facts, times)
        k_range = range(math.floor(times[0] / hop), math.ceil(end / hop))
        emit(name, times, k_range, lambda t: t, "stream_local",
             (arc.get("arc_on_s"), arc.get("arc_off_s")))
    return rows


def coverage_report(rows: list[dict]) -> dict:
    out = {}
    for m in MODALITIES:
        r = [x for x in rows if x["modality"] == m]
        if not r:
            continue
        out[m] = {"windows": len(r),
                  "mean_coverage": float(np.mean([x["coverage"] for x in r])),
                  "clock": dict(Counter(x["clock"] for x in r)),
                  "missing_reason": dict(Counter(str(x["missing_reason"]) for x in r)),
                  "region_hint": dict(Counter(str(x["region_hint"]) for x in r))}
    return out


# ---------------------------------------------------------------- invariant checks

MIN_MEAN_COVERAGE = 0.8
ALIGNED_STATUSES = ("candidate", "approved")
_EXAMPLES = 5


def _check(name: str, checked: int, failures: list[str], **extra) -> dict:
    """One invariant's result. ``examples`` is capped; it may hold IDs, so keep it private."""
    return {"name": name, "ok": not failures, "checked": checked, "failed": len(failures),
            "examples": failures[:_EXAMPLES], **extra}


def check_split_sessions(splits: list[dict], episodes: list[dict]) -> dict:
    """Invariant 1: under ``session`` no session is in two groups; TRAIN is Good only.

    The paper split is per weld by design, so sessions spanning its groups are counted,
    not failed. A split row's session_id must equal its episode's session_id.
    """
    by_id = {e["episode_id"]: e for e in episodes}
    failures, paper_spanning = [], 0
    groups = defaultdict(list)
    for r in splits:
        groups[(r["protocol"], r["seed"])].append(r)
    for (protocol, seed), rows in groups.items():
        name = protocol if seed is None else f"{protocol}/seed{seed}"
        sessions = defaultdict(set)
        for r in rows:
            sessions[r["session_id"]].add(r["split"])
            e = by_id.get(r["episode_id"])
            if e and e["source"]["session_id"] != r["session_id"]:
                failures.append(f"{name}: {r['episode_id']} session_id differs from its episode")
            if r["split"] == "TRAIN" and e and e["labels"]["category"].lower() != "good":
                failures.append(f"{name}: defective {r['episode_id']} in TRAIN")
        spanning = [s for s, g in sessions.items() if len(g) > 1]
        if protocol == "session":
            failures += [f"{name}: session {s} in {sorted(sessions[s])}" for s in spanning]
        else:
            paper_spanning = max(paper_spanning, len(spanning))
    return _check("split_sessions_disjoint_and_train_good_only", len(splits), failures,
                  split_versions=len(groups), paper_sessions_spanning_groups=paper_spanning)


def check_references(episodes: list[dict], splits: list[dict], timelines: list[dict] | None = None,
                     windows: list[dict] | None = None) -> dict:
    """Invariant 2: no orphan episode_ids, and exactly one assignment per (protocol, seed)."""
    ids = {e["episode_id"] for e in episodes}
    failures = []
    per_version = defaultdict(Counter)
    for r in splits:
        if r["episode_id"] not in ids:
            failures.append(f"split row for unknown episode {r['episode_id']}")
        per_version[(r["protocol"], r["seed"])][r["episode_id"]] += 1
    for (protocol, seed), counts in per_version.items():
        name = protocol if seed is None else f"{protocol}/seed{seed}"
        failures += [f"{name}: {e} assigned {n} times" for e, n in counts.items() if n > 1]
        failures += [f"{name}: {e} not assigned" for e in sorted(ids - set(counts))]
    checked = len(splits)
    if timelines is not None:
        checked += len(timelines)
        tl_eps = Counter(t["episode_id"] for t in timelines)
        failures += [f"timeline for unknown episode {e}" for e in tl_eps if e not in ids]
        failures += [f"{e} has {n} timelines" for e, n in tl_eps.items() if n > 1]
    if windows is not None:
        checked += len(windows)
        tl_ids = {t["timeline_id"]: t["episode_id"] for t in timelines or []}
        seen = set()
        for w in windows:
            key = (w["episode_id"], w["timeline_id"])
            if key in seen:
                continue
            seen.add(key)
            if w["episode_id"] not in ids:
                failures.append(f"window for unknown episode {w['episode_id']}")
            elif timelines is not None and tl_ids.get(w["timeline_id"]) != w["episode_id"]:
                failures.append(f"window timeline {w['timeline_id']} does not belong to {w['episode_id']}")
    return _check("no_orphans_one_assignment_per_version", checked, failures)


def check_sensor_clock(episodes: list[dict], timelines: list[dict], sample_root: str | Path) -> dict:
    """Invariant 3: after repair, sensor times strictly increase, and the repair counts and
    row count recorded in the clock map (copied into the timeline) match a fresh read."""
    from .dataset import load_sensor_table

    by_id = {e["episode_id"]: e for e in episodes}
    failures, repaired, missing = [], 0, 0
    for t in timelines:
        path = Path(sample_root) / by_id[t["episode_id"]]["files"]["sensors"]["path"]
        if not path.is_file():
            missing += 1
            continue
        table = load_sensor_table(path, on_non_increasing="drop")
        ts = table.timestamps_s
        facts = t["stream_facts"].get("sensors") or {}
        if ts is None or (len(ts) > 1 and np.any(np.diff(ts) <= 0)):
            failures.append(f"{t['episode_id']}: sensor times not strictly increasing")
        recorded = facts.get("timestamp_repair")
        if recorded != table.timestamp_repair:
            failures.append(f"{t['episode_id']}: recorded repair {recorded} != loader {table.timestamp_repair}")
        if facts.get("rows") is not None and facts["rows"] != len(table):
            failures.append(f"{t['episode_id']}: clock map rows {facts['rows']} != {len(table)}")
        repaired += table.timestamp_repair is not None
    return _check("sensor_times_increase_and_repairs_recorded", len(timelines) - missing, failures,
                  welds_repaired=repaired, csv_not_found=missing)


def check_windows(windows: list[dict], timelines: list[dict],
                  min_mean_coverage: float = MIN_MEAN_COVERAGE) -> dict:
    """Invariant 4: coverage in [0, 1]; per-modality mean coverage >= ``min_mean_coverage``;
    a stream whose timeline status is not aligned is windowed stream-local only, with no
    reference times, and an aligned stream is windowed on the reference clock."""
    status = {t["timeline_id"]: {m: s["status"] for m, s in t["streams"].items()} for t in timelines}
    failures = []
    sums, counts = Counter(), Counter()
    for w in windows:
        c = w["coverage"]
        if not (0.0 <= c <= 1.0):
            failures.append(f"{w['window_id']}: coverage {c}")
        sums[w["modality"]] += c
        counts[w["modality"]] += 1
        st = status.get(w["timeline_id"], {}).get(w["modality"])
        aligned = st in ALIGNED_STATUSES
        if not aligned and (w["clock"] != "stream_local" or w["t_start_ref_s"] is not None
                            or w["alignment_status"] != "unmapped"):
            failures.append(f"{w['window_id']}: {st} stream not flagged stream_local")
        if aligned and w["clock"] != "reference":
            failures.append(f"{w['window_id']}: aligned stream windowed on {w['clock']}")
    means = {m: sums[m] / counts[m] for m in counts}
    failures += [f"{m}: mean coverage {v:.3f} < {min_mean_coverage}" for m, v in means.items()
                 if v < min_mean_coverage]
    return _check("window_coverage_and_clock_flags", len(windows), failures,
                  mean_coverage={m: round(v, 4) for m, v in sorted(means.items())},
                  min_mean_coverage=min_mean_coverage)


def check_file_hashes(episodes: list[dict], inventory: str | Path | dict,
                      sample_root: str | Path | None = None) -> dict:
    """Invariant 5: every file hash in the episodes equals the inventory used to build them
    (and the inventory's own hash equals provenance). With ``sample_root``, local copies
    found there are re-hashed too, so a silently changed file is caught."""
    failures = []
    if not isinstance(inventory, dict):
        digest = _sha256_file(Path(inventory))
        recorded = {e["provenance"].get("inventory_sha256") for e in episodes}
        if recorded != {digest}:
            failures.append(f"inventory sha256 {digest[:12]} not the one in provenance")
        inventory = load_inventory(inventory)
    checked, rehashed = 0, 0
    for e in episodes:
        refs = [e["files"][m] for m in MODALITIES] + list(e["files"].get("post_weld_images", []))
        for ref in refs:
            checked += 1
            inv = inventory.get(ref["path"])
            if inv is None:
                failures.append(f"{ref['path']}: not in inventory")
            elif (ref["sha256"], ref["bytes"]) != (inv["sha256"], inv["bytes"]):
                failures.append(f"{ref['path']}: episode hash differs from inventory")
            if sample_root is not None and inv is not None:
                local = Path(sample_root) / ref["path"]
                if local.is_file():
                    rehashed += 1
                    if _sha256_file(local) != inv["sha256"]:
                        failures.append(f"{ref['path']}: local copy differs from inventory")
    return _check("file_hashes_match_inventory", checked, failures, local_files_rehashed=rehashed)


def validate_build(episodes: list[dict], splits: list[dict], *, timelines=None, windows=None,
                   inventory=None, sample_root=None,
                   min_mean_coverage: float = MIN_MEAN_COVERAGE) -> dict:
    """Run every invariant that the given tables allow. ``ok`` is False if any fails."""
    checks = [check_split_sessions(splits, episodes),
              check_references(episodes, splits, timelines, windows)]
    if timelines is not None and sample_root is not None:
        checks.append(check_sensor_clock(episodes, timelines, sample_root))
    if timelines is not None and windows is not None:
        checks.append(check_windows(windows, timelines, min_mean_coverage))
    if inventory is not None:
        checks.append(check_file_hashes(episodes, inventory, sample_root))
    return {"ok": all(c["ok"] for c in checks), "checks": checks}


# ---------------------------------------------------------------- annotations (step 7)

def annotation_to_ref(interval: dict, timeline: dict) -> tuple[float, float, float] | None:
    """Map an interval drawn on one stream's clock to (start, end, uncertainty) on t_ref.

    Returns None when that stream has no usable map; such intervals cannot be compared
    with predictions on another stream.
    """
    s = timeline["streams"].get(interval["annotated_stream"])
    if not s or s["scale"] is None or s["status"] not in ("candidate", "approved"):
        return None
    to_ref = lambda t: s["scale"] * t + s["offset_s"]
    unc = max(interval.get("start_uncertainty_s") or 0.0,
              interval.get("end_uncertainty_s") or 0.0) + (s["alignment_uncertainty_s"] or 0.0)
    return to_ref(interval["t_start_stream_s"]), to_ref(interval["t_end_stream_s"]), unc


def window_labels(intervals: list[dict], timeline: dict, windows: list[dict],
                  min_overlap: float = 0.5) -> list[dict]:
    """Derived view: overlap of each reference-clock window with each annotated interval."""
    mapped = [(iv, annotation_to_ref(iv, timeline)) for iv in intervals
              if iv["episode_id"] == timeline["episode_id"]]
    mapped = [(iv, r) for iv, r in mapped if r is not None]
    seen, out = set(), []
    for w in windows:
        if w["clock"] != "reference" or w["window_id"] in seen:
            continue
        seen.add(w["window_id"])
        t0, t1 = w["t_start_ref_s"], w["t_end_ref_s"]
        for iv, (a, b, unc) in mapped:
            overlap = max(0.0, min(t1, b) - max(t0, a)) / (t1 - t0)
            if overlap > 0:
                out.append({"window_id": w["window_id"], "annotation_id": iv["annotation_id"],
                            "annotation_set_id": iv["annotation_set_id"],
                            "defect_type": iv["defect_type"], "overlap": overlap,
                            "label": overlap >= min_overlap, "uncertainty_s": unc})
    return out


# ---------------------------------------------------------------- storage

def write_create_only(path: Path, data) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; outputs are create-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=float) + "\n")


def write_table(rows: list[dict], path: str | Path) -> Path:
    """Create-only. Parquet if the name ends in .parquet and pyarrow exists, else .jsonl.gz."""
    path = Path(path)
    if path.suffix == ".parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            path = path.with_suffix(".jsonl.gz")
        else:
            if path.exists():
                raise FileExistsError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), path)
            return path
    if path.exists():
        raise FileExistsError(f"{path} exists; outputs are create-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, default=float) + "\n")
    return path


def read_table(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


# ---------------------------------------------------------------- CLI

def _git_commit() -> str | None:
    try:
        from .tracking import git_state
        state = git_state()
        return f"{state['git_commit']}{'-dirty' if state['git_dirty'] == 'True' else ''}"
    except Exception:  # noqa: BLE001 - provenance is best effort
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("episodes")
    p.add_argument("manifest", type=Path)
    p.add_argument("inventory", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--uri-prefix")
    p = sub.add_parser("splits")
    p.add_argument("manifest", type=Path)
    p.add_argument("episodes", type=Path)
    p.add_argument("out_dir", type=Path)
    p = sub.add_parser("timelines")
    p.add_argument("episodes", type=Path)
    p.add_argument("clock_map_root", type=Path)
    p.add_argument("out_dir", type=Path)
    p = sub.add_parser("windows")
    p.add_argument("episodes", type=Path)
    p.add_argument("timelines", type=Path)
    p.add_argument("sample_root", type=Path, help="folder holding <session>/<stem>/<stem>.csv")
    p.add_argument("out_dir", type=Path)
    p = sub.add_parser("validate", help="run the invariant checks; prints counts, exit 1 on failure")
    p.add_argument("episodes", type=Path)
    p.add_argument("splits", type=Path)
    p.add_argument("--timelines", type=Path)
    p.add_argument("--windows", type=Path)
    p.add_argument("--inventory", type=Path)
    p.add_argument("--sample-root", type=Path)
    p.add_argument("--min-coverage", type=float, default=MIN_MEAN_COVERAGE)
    p.add_argument("--show-examples", action="store_true",
                   help="also print up to 5 failing items per check (may contain IDs)")
    args = parser.parse_args(argv)
    v = CONTRACT_VERSION

    if args.command == "episodes":
        episodes = build_episodes(args.manifest, args.inventory, args.uri_prefix, _git_commit())
        report = validate_episodes(episodes)
        write_table(episodes, args.out_dir / f"episodes.v{v}.jsonl")
        write_create_only(args.out_dir / f"episodes.v{v}.validation.json", report)
        print(json.dumps({k: report[k] for k in report if k != "shared_sample_stem_detail"},
                         indent=2))
        return 0 if report["ok"] else 1

    if args.command == "splits":
        episodes = read_table(args.episodes)
        rows = build_split_assignments(args.manifest, episodes)
        report = validate_splits(rows, episodes)
        write_table(rows, args.out_dir / f"splits.v{v}.jsonl.gz")
        write_create_only(args.out_dir / f"splits.v{v}.validation.json", report)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1

    if args.command == "timelines":
        episodes = read_table(args.episodes)
        timelines, report = build_timelines(episodes, args.clock_map_root)
        write_table(timelines, args.out_dir / f"timelines.v{v}.jsonl")
        write_create_only(args.out_dir / f"timelines.v{v}.report.json", report)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "windows":
        from .dataset import load_sensor_table
        episodes = {e["episode_id"]: e for e in read_table(args.episodes)}
        rows, skipped = [], []
        for t in read_table(args.timelines):
            e = episodes[t["episode_id"]]
            csv_path = args.sample_root / e["files"]["sensors"]["path"]
            if not csv_path.is_file():
                skipped.append({"episode_id": e["episode_id"], "reason": "sensor CSV not found"})
                continue
            table = load_sensor_table(csv_path, on_non_increasing="drop")
            rows += build_windows(t, stream_sample_times(t, table.timestamps_s))
        spec = DEFAULT_WINDOW_SPEC["window_spec_id"]
        write_table(rows, args.out_dir / f"windows.{spec}.v{v}.jsonl.gz")
        report = {"window_spec": DEFAULT_WINDOW_SPEC, "episodes": len({r["episode_id"] for r in rows}),
                  "rows": len(rows), "skipped": skipped, "coverage": coverage_report(rows)}
        write_create_only(args.out_dir / f"windows.{spec}.v{v}.report.json", report)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "validate":
        report = validate_build(
            read_table(args.episodes), read_table(args.splits),
            timelines=read_table(args.timelines) if args.timelines else None,
            windows=read_table(args.windows) if args.windows else None,
            inventory=args.inventory, sample_root=args.sample_root,
            min_mean_coverage=args.min_coverage)
        for c in report["checks"]:
            if not args.show_examples:
                c.pop("examples")
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
