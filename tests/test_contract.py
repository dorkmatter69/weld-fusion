import hashlib
import json

import numpy as np
import pytest

from weldfusion import contract
from weldfusion.clocksync import map_digest as clocksync_digest

HEADER = ("CATEGORY,WELD_TYPE,THICKNESS_MM,STEEL_TYPE,SAMPLES,CURRENT_A,VOLTAGE_V,"
          "GAS_BAR,ROBOT_SPEED_CPM,DIRECTORY,SUBDIRS,SPLIT\n")


def _manifest(tmp_path, rows):
    path = tmp_path / "manifest.csv"
    path.write_text(HEADER + "".join(rows))
    return path


def _row(category, session, stem, split, current=160):
    return (f"{category},FILLET,7,FE410,1,{current},21.0,4.5,25,{session},"
            f"{session}/{stem},{split}\n")


def _inventory(keys, same=()):
    inv = {}
    for key in keys:
        stem = key.split("/")[-1]
        for ext in ("csv", "avi", "flac"):
            content = f"{stem}.{ext}" if key in same else f"{key}.{ext}"
            inv[f"{key}/{stem}.{ext}"] = {"sha256": hashlib.sha256(content.encode()).hexdigest(),
                                         "bytes": 10}
        inv[f"{key}/images/a.jpg"] = {"sha256": "0" * 64, "bytes": 1}
    return inv


def test_episode_id_depends_only_on_source_key_and_matches_exporter():
    key = "good_weld_99_01-01-24_butt/01-01-24-0001-00"
    expected = f"intel-01-01-24-0001-00-{hashlib.sha256(key.encode()).hexdigest()[:12]}"
    assert contract.episode_id_for(key) == expected
    assert contract.episode_id_for(" " + key + " ") == expected


def test_episodes_carry_manifest_facts_hashes_and_no_split(tmp_path):
    m = _manifest(tmp_path, [_row("Good", "s1", "a-00", "TRAIN"), _row("Good", "s1", "b-00", "VAL")])
    eps = contract.build_episodes(m, _inventory(["s1/a-00", "s1/b-00"]), uri_prefix="gs://x/intel")
    e = eps[0]
    assert e["schema_version"] == "2.0.0"
    assert e["source"]["session_id"] == "s1" and e["source"]["sample_stem"] == "a-00"
    assert e["recipe"]["current_a"] == 160 and e["recipe"]["recipe_id"].startswith("recipe-")
    assert e["labels"] == {"category": "Good", "label_level": "weld", "label_source": "intel_manifest"}
    assert "split" not in json.dumps(e["labels"]) and "telemetry" not in e
    assert e["files"]["video"]["uri"] == "gs://x/intel/s1/a-00/a-00.avi"
    assert len(e["files"]["video"]["sha256"]) == 64
    assert len(e["files"]["post_weld_images"]) == 1
    assert eps[0]["recipe"]["recipe_id"] == eps[1]["recipe"]["recipe_id"]


def test_validation_separates_shared_names_from_duplicate_recordings(tmp_path):
    rows = [_row("Overlap", "s_a", "x-06", "VAL"), _row("Overlap", "s_b", "x-06", "TEST", 240)]
    m = _manifest(tmp_path, rows)
    different = contract.validate_episodes(
        contract.build_episodes(m, _inventory(["s_a/x-06", "s_b/x-06"])))
    assert different["ok"] and different["shared_sample_stems"] == 1
    assert different["shared_sample_stems_identical_recordings"] == 0
    copies = contract.validate_episodes(
        contract.build_episodes(m, _inventory(["s_a/x-06", "s_b/x-06"], same={"s_a/x-06", "s_b/x-06"})))
    assert not copies["ok"] and copies["shared_sample_stems_identical_recordings"] == 1
    assert copies["byte_identical_file_groups"]["video"] == 1


def test_validation_flags_mixed_category_session_and_missing_file(tmp_path):
    m = _manifest(tmp_path, [_row("Good", "s1", "a-00", "TRAIN"), _row("Spatter", "s1", "b-09", "TEST")])
    inv = _inventory(["s1/a-00", "s1/b-09"])
    del inv["s1/b-09/b-09.flac"]
    report = contract.validate_episodes(contract.build_episodes(m, inv))
    assert not report["ok"]
    assert any("categories" in e for e in report["errors"])
    assert any("no audio file" in e for e in report["errors"])


def test_splits_are_session_disjoint_and_train_is_good_only(tmp_path):
    rows, keys = [], []
    for s in range(10):
        for w in range(3):
            rows.append(_row("Good", f"good{s}", f"g{s}{w}-00", "TRAIN"))
            keys.append(f"good{s}/g{s}{w}-00")
    for s in range(4):
        for w in range(3):
            rows.append(_row("Spatter", f"sp{s}", f"p{s}{w}-09", "TEST", 300))
            keys.append(f"sp{s}/p{s}{w}-09")
    m = _manifest(tmp_path, rows)
    eps = contract.build_episodes(m, _inventory(keys))
    split_rows = contract.build_split_assignments(m, eps)
    report = contract.validate_splits(split_rows, eps)
    assert report["ok"], report["errors"]
    assert set(report["protocols"]) == {"paper", "session/seed0", "session/seed1", "session/seed2",
                                        "session/seed3", "session/seed4", "session/seed7"}
    assert all(r["reference_only"] for r in split_rows if r["seed"] == 7)
    # A different seed gives a different assignment; the same seed is reproducible.
    again = contract.build_split_assignments(m, eps)
    assert split_rows == again
    s0 = {r["session_id"]: r["split"] for r in split_rows if r["seed"] == 0}
    s1 = {r["session_id"]: r["split"] for r in split_rows if r["seed"] == 1}
    assert s0 != s1


def _clock_map(video_status="candidate", audio_status="candidate"):
    return {
        "clock_map_version": "1.0.0", "method_version": "clocksync-1.0.0",
        "episode_id": "s1/a-00", "sample_id": "a-00",
        "stream_facts": {
            "video": {"header_fps": 31.0, "frames": 310},
            "audio": {"sample_rate_hz": 100, "samples": 1200},
            "sensors": {"rows": 91, "gap_median_s": 0.1},
        },
        "streams": {
            "sensors": {"status": "candidate", "scale": 1.0, "offset_s": 0.0, "reasons": [],
                        "boundaries": {"arc_on_s": [2.0, 2.1], "arc_off_s": [7.0, 7.1]}},
            "video": {"status": video_status, "scale": 31 / 30, "offset_s": 0.5,
                      "offset_uncertainty_s": 0.05, "reasons": [],
                      "holdout": [{"id": "arc_off", "midpoint_residual_s": -0.03,
                                   "residual_interval_s": [-0.1, 0.04]}],
                      "boundaries": {"arc_on_s": [1.4, 1.5], "arc_off_s": [6.3, 6.4]},
                      "two_point_diagnostic": {"scale": 1.03, "scale_half_width": 0.01}},
            "audio": {"status": audio_status, "scale": 1.0, "offset_s": -2.0,
                      "offset_uncertainty_s": 0.02, "reasons": ["arc-off residual"],
                      "holdout": [{"id": "arc_off", "midpoint_residual_s": 0.4,
                                   "residual_interval_s": [0.3, 0.5]}],
                      "boundaries": {"arc_on_s": [4.0, 4.1], "arc_off_s": [9.0, 9.1]}},
        },
        "interior_video_audio": [],
    }


def test_digest_matches_clocksync():
    m = _clock_map()
    assert contract.map_digest(m) == clocksync_digest(m)


def test_timeline_needs_a_bound_review_to_be_approved():
    m = _clock_map()
    t = contract.timeline_from_clock_map(m, "ep", "f" * 64, "map.json")
    assert t["status"] == "candidate" and t["timeline_id"] == "ep:tl-ffffffff"
    v = t["streams"]["video"]
    assert v["offset_interval_s"] == pytest.approx([0.45, 0.55])
    assert v["alignment_uncertainty_s"] == pytest.approx(0.1)  # sensor period floor
    assert t["streams"]["audio"]["alignment_uncertainty_s"] == pytest.approx(0.4)
    assert v["latency"]["identifiable"] is False
    assert v["capture_span_ref_s"] == pytest.approx([0.5, 31 / 30 * 10 + 0.5])

    stale = {"decision": "approved", "clock_map_sha256": "0" * 64}
    assert contract.timeline_from_clock_map(m, "ep", "f" * 64, "m", stale)["status"] == "candidate"
    good = {"decision": "approved", "clock_map_sha256": contract.map_digest(m)}
    approved = contract.timeline_from_clock_map(m, "ep", "f" * 64, "m", good)
    assert approved["status"] == "approved"
    assert approved["streams"]["video"]["status"] == "approved"

    rejected = contract.timeline_from_clock_map(_clock_map(audio_status="rejected"), "ep",
                                                "f" * 64, "m", good)
    assert rejected["status"] == "partial"
    assert rejected["streams"]["audio"]["status"] == "rejected"


def test_windows_keep_native_samples_record_missing_and_isolate_rejected_streams():
    t = contract.timeline_from_clock_map(_clock_map(audio_status="rejected"), "ep", "a" * 64, "m")
    sensor_t = np.arange(91) * 0.1
    sensor_t[50:] += 0.5  # a 0.6 s logging gap
    rows = contract.build_windows(t, contract.stream_sample_times(t, sensor_t))
    by = lambda mod: [r for r in rows if r["modality"] == mod]

    video = by("video")
    assert all(r["clock"] == "reference" for r in video)
    full = [r for r in video if r["missing_reason"] is None]
    # 1 s on the reference clock is 30 frames of a 31 fps-labelled file captured at 30 fps.
    assert {r["n_observed"] for r in full} <= {29, 30, 31}
    assert all(r["n_expected"] == pytest.approx(30.0) for r in video)
    assert video[0]["missing_reason"] in ("outside_capture", "partial_capture")
    assert len({r["window_id"] for r in rows if r["clock"] == "reference"}) == len(video)

    sensors = by("sensors")
    assert {r["k"] for r in sensors} == {r["k"] for r in video}  # same grid for mapped streams
    assert any(r["missing_reason"] == "sensor_gap" for r in sensors)
    assert {r["region_hint"] for r in sensors} >= {"pre_arc", "arc", "boundary", "post_arc"}

    audio = by("audio")
    assert audio and all(r["clock"] == "stream_local" and r["alignment_status"] == "unmapped"
                         and r["t_start_ref_s"] is None for r in audio)
    assert all(r["first_index"] <= r["end_index"] for r in rows)
    w = next(r for r in sensors if r["k"] == 4)
    assert (w["t_start_ref_s"], w["t_end_ref_s"]) == (2.0, 3.0)
    assert w["window_id"] == "ep:tl-aaaaaaaa:w1000-h500:+0004"


def test_annotations_project_onto_windows_without_touching_the_episode():
    t = contract.timeline_from_clock_map(_clock_map(), "ep", "a" * 64, "m")
    rows = contract.build_windows(t, contract.stream_sample_times(t, np.arange(91) * 0.1))
    interval = {"annotation_id": "an1", "annotation_set_id": "expert-v1", "episode_id": "ep",
                "defect_type": "Spatter", "annotated_stream": "video",
                "t_start_stream_s": 3.0, "t_end_stream_s": 3.6,
                "start_uncertainty_s": 0.1, "end_uncertainty_s": 0.1}
    a, b, unc = contract.annotation_to_ref(interval, t)
    assert a == pytest.approx(31 / 30 * 3.0 + 0.5) and unc == pytest.approx(0.2)
    labels = contract.window_labels([interval], t, rows)
    assert labels and all(0 < x["overlap"] <= 1 for x in labels)
    assert any(x["label"] for x in labels)
    rejected = contract.timeline_from_clock_map(_clock_map(video_status="rejected"), "ep", "a" * 64, "m")
    assert contract.annotation_to_ref(interval, rejected) is None


def test_tables_are_create_only(tmp_path):
    path = contract.write_table([{"a": 1}], tmp_path / "t.jsonl.gz")
    assert contract.read_table(path) == [{"a": 1}]
    with pytest.raises(FileExistsError):
        contract.write_table([{"a": 2}], path)


def test_schemas_accept_built_objects(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "contract"
    m = _manifest(tmp_path, [_row("Good", "s1", "a-00", "TRAIN")])
    episode = contract.build_episodes(m, _inventory(["s1/a-00"]))[0]
    jsonschema.validate(episode, json.loads((root / "weld-episode.v2.schema.json").read_text()))
    t = contract.timeline_from_clock_map(_clock_map(), episode["episode_id"], "a" * 64, "m")
    jsonschema.validate(t, json.loads((root / "timeline.schema.json").read_text()))
    window_schema = json.loads((root / "window.schema.json").read_text())
    for row in contract.build_windows(t, contract.stream_sample_times(t, np.arange(91) * 0.1)):
        jsonschema.validate(row, window_schema)
    splits = contract.build_split_assignments(m, [episode], seeds=(), reference_seeds=())
    split_schema = json.loads((root / "split-assignment.schema.json").read_text())
    for row in splits:
        jsonschema.validate(row, split_schema)


# ---------------------------------------------------------------- invariant checks

def _small_build(tmp_path):
    rows, keys = [], []
    for s in range(6):
        for w in range(3):
            rows.append(_row("Good", f"good{s}", f"g{s}{w}-00", "TRAIN" if s < 4 else "TEST"))
            keys.append(f"good{s}/g{s}{w}-00")
    for s in range(4):
        for w in range(3):
            rows.append(_row("Spatter", f"sp{s}", f"p{s}{w}-09", "TEST", 300))
            keys.append(f"sp{s}/p{s}{w}-09")
    m = _manifest(tmp_path, rows)
    inv = _inventory(keys)
    eps = contract.build_episodes(m, inv)
    return eps, contract.build_split_assignments(m, eps), inv


def _failed(report, name):
    return next(c for c in report["checks"] if c["name"] == name)


def test_invariants_pass_on_a_consistent_build(tmp_path):
    eps, splits, inv = _small_build(tmp_path)
    report = contract.validate_build(eps, splits, inventory=inv)
    assert report["ok"], [c for c in report["checks"] if not c["ok"]]
    sessions = _failed(report, "split_sessions_disjoint_and_train_good_only")
    assert sessions["split_versions"] == 7 and sessions["paper_sessions_spanning_groups"] == 0


def test_session_spanning_groups_and_defects_in_train_fail(tmp_path):
    eps, splits, _ = _small_build(tmp_path)
    s0 = [dict(r) for r in splits if r["protocol"] == "session" and r["seed"] == 0]
    good = [r for r in s0 if r["session_id"] == "good0"]
    good[0]["split"] = "TEST" if good[1]["split"] != "TEST" else "VALIDATION"
    next(r for r in s0 if r["session_id"] == "sp0")["split"] = "TRAIN"
    c = contract.check_split_sessions(s0, eps)
    # good0 spans two groups; the sp0 weld is a defect in TRAIN and also splits sp0.
    assert not c["ok"] and c["failed"] == 3
    # The paper split is per weld by design: spanning is counted, not failed.
    paper = [dict(r) for r in splits if r["protocol"] == "paper"]
    paper[0]["split"] = "VALIDATION"
    c = contract.check_split_sessions(paper, eps)
    assert c["ok"] and c["paper_sessions_spanning_groups"] == 1


def test_orphans_and_double_assignments_fail(tmp_path):
    eps, splits, _ = _small_build(tmp_path)
    paper = [r for r in splits if r["protocol"] == "paper"]
    bad = paper + [dict(paper[0]), {**paper[1], "episode_id": "intel-ghost"}]
    bad.remove(paper[2])
    c = contract.check_references(eps, bad)
    assert not c["ok"]
    text = " ".join(c["examples"])
    assert "assigned 2 times" in text and "unknown episode" in text and "not assigned" in text
    timelines = [{"episode_id": "intel-ghost", "timeline_id": "intel-ghost:tl-1"}]
    windows = [{"episode_id": eps[0]["episode_id"], "timeline_id": "intel-ghost:tl-1"}]
    c = contract.check_references(eps, paper, timelines, windows)
    assert c["failed"] == 2


def _windows_for(audio_status="rejected"):
    t = contract.timeline_from_clock_map(_clock_map(audio_status=audio_status), "ep", "a" * 64, "m")
    rows = contract.build_windows(t, contract.stream_sample_times(t, np.arange(91) * 0.1))
    return t, rows


def test_window_check_accepts_built_windows_and_flags_mislabelled_clocks():
    t, rows = _windows_for()
    c = contract.check_windows(rows, [t], min_mean_coverage=0.5)
    assert c["ok"], c["examples"]
    assert set(c["mean_coverage"]) == {"sensors", "video", "audio"}
    audio = next(r for r in rows if r["modality"] == "audio")
    broken = [dict(r) for r in rows]
    i = rows.index(audio)
    broken[i].update(clock="reference", t_start_ref_s=0.0, alignment_status="rejected")
    broken[0]["coverage"] = 1.5
    c = contract.check_windows(broken, [t], min_mean_coverage=0.5)
    assert not c["ok"] and c["failed"] == 2


def test_window_check_enforces_mean_coverage_floor():
    t, rows = _windows_for(audio_status="candidate")
    starved = [dict(r, coverage=0.1) if r["modality"] == "video" else r for r in rows]
    c = contract.check_windows(starved, [t], min_mean_coverage=0.8)
    assert not c["ok"] and any("video: mean coverage" in e for e in c["examples"])


def test_sensor_clock_check_reads_repairs_and_compares_with_timeline(tmp_path):
    folder = tmp_path / "s1" / "a-00"
    folder.mkdir(parents=True)
    (folder / "a-00.csv").write_text(
        "Date,Time,Primary Weld Current\n"
        "4/1/2023,05:22:48.100,1\n4/1/2023,05:22:48.200,2\n"
        "4/1/2023,05:22:48.200,3\n4/1/2023,05:22:48.300,4\n")
    eps = [{"episode_id": "ep", "files": {"sensors": {"path": "s1/a-00/a-00.csv"}}}]
    repair = {"policy": "drop_rows_not_strictly_later_than_last_kept", "rows_in": 4,
              "rows_dropped_repeated_time": 1, "rows_dropped_earlier_time": 0, "rows_out": 3}
    good = [{"episode_id": "ep", "stream_facts": {"sensors": {"rows": 3, "timestamp_repair": repair}}}]
    c = contract.check_sensor_clock(eps, good, tmp_path)
    assert c["ok"] and c["welds_repaired"] == 1
    stale = [{"episode_id": "ep", "stream_facts": {"sensors": {"rows": 4, "timestamp_repair": None}}}]
    c = contract.check_sensor_clock(eps, stale, tmp_path)
    assert not c["ok"] and c["failed"] == 2


def test_file_hash_check_catches_changed_inventory_and_local_files(tmp_path):
    eps, _, inv = _small_build(tmp_path)
    assert contract.check_file_hashes(eps, inv)["ok"]
    changed = {k: dict(v) for k, v in inv.items()}
    first = eps[0]["files"]["sensors"]["path"]
    changed[first]["sha256"] = "1" * 64
    c = contract.check_file_hashes(eps, changed)
    assert not c["ok"] and c["failed"] == 1
    # A local copy whose bytes differ from the inventory hash is caught as well.
    root = tmp_path / "local"
    (root / first).parent.mkdir(parents=True)
    (root / first).write_text("not the original")
    c = contract.check_file_hashes(eps, inv, root)
    assert c["local_files_rehashed"] == 1 and c["failed"] == 1


def test_inventory_file_must_match_provenance(tmp_path):
    eps, _, inv = _small_build(tmp_path)
    path = tmp_path / "inventory.json"
    path.write_text(json.dumps({"members": [
        {"archive_path": contract.INVENTORY_PREFIX + k, "sha256": v["sha256"], "size_bytes": v["bytes"]}
        for k, v in inv.items()]}))
    eps = [dict(e, provenance={**e["provenance"], "inventory_sha256": "0" * 64}) for e in eps]
    c = contract.check_file_hashes(eps, path)
    assert not c["ok"] and "provenance" in c["examples"][0]
