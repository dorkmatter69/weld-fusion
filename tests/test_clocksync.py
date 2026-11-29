"""Clock maps on synthetic recordings with known clock errors (no licensed data)."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf

from weldfusion import clocksync
from weldfusion.clocksync import (
    build_clock_map, clock_evidence_from_map, detect_boundaries, write_review)
from weldfusion.episode_export import export_pilot
from weldfusion.multimodal_benchmark import fusion_gate

ROOT = Path(__file__).resolve().parents[1]
ARC = (5.0, 20.0)  # true arc, seconds after the camera's first frame
SENSOR_START = 0.3  # true time of the first CSV row
AUDIO_START = -1.0  # FLAC starts before the camera


def make_recording(folder: Path, header_fps=31, capture_fps=30, audio_arc_off=None,
                   seed=0, strike_s=None) -> Path:
    """One weld: camera captured at ``capture_fps`` but labelled ``header_fps``.

    ``strike_s`` adds an arc strike that long before the sustained arc, as on the
    Intel Spatter welds: one current row and one dim video frame, then a dark,
    zero-current gap. The microphone stays loud from the strike on (no quiet gap).
    """
    rng = np.random.default_rng(seed)
    stem = folder.name
    folder.mkdir(parents=True)
    on, off = ARC
    strike = None if strike_s is None else on - strike_s

    writer = cv2.VideoWriter(str(folder / f"{stem}.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                             header_fps, (64, 40))
    for n in range(int(25 * capture_fps)):
        t = n / capture_fps
        level = 10 if not on <= t <= off else rng.uniform(25, 90)  # flickering arc
        if strike is not None and strike <= t < strike + 1 / capture_fps:
            level = 25  # a strike flash is far dimmer than the arc
        writer.write(np.full((40, 64, 3), level, np.uint8))
    writer.release()

    sr = 16000
    t = AUDIO_START + np.arange(int(27 * sr)) / sr
    a_off = off if audio_arc_off is None else audio_arc_off
    gain = np.where((t >= (on if strike is None else strike)) & (t <= a_off), 0.3, 0.003)
    sf.write(str(folder / f"{stem}.flac"),
             (rng.normal(0, 1, t.size) * gain).astype(np.float32), sr)

    start = datetime(2023, 4, 1, 5, 22, 48)
    rows, t = [], SENSOR_START
    while t < 24.5:
        arc = on <= t <= off or (strike is not None and strike <= t < strike + 0.1)
        stamp = start + timedelta(seconds=t - SENSOR_START)
        rows.append(f"4/1/2023,{stamp:%H:%M:%S}.{stamp.microsecond // 1000:03d},{stem},"
                    f"{0.1 if arc else 4.4},{15 if arc else 0},0.2,"
                    f"{180 + rng.normal(0, 4) if arc else 0.5:.2f},3.0,"
                    f"{17 + rng.normal(0, .3) if arc else 0:.2f}")
        t += 0.100 if len(rows) % 2 else 0.116  # the Intel CSV's alternating gaps
    (folder / f"{stem}.csv").write_text(
        "Date,Time,Part No,Pressure,CO2 Weld Flow,Feed,Primary Weld Current,"
        "Wire Consumed,Secondary Weld Voltage,Remarks \n" + "\n".join(rows) + "\n")
    return folder


@pytest.fixture(scope="module")
def mislabelled(tmp_path_factory):
    folder = make_recording(tmp_path_factory.mktemp("w") / "04-01-23-0024-00")
    return folder, build_clock_map(folder)


def test_recovers_fixed_scale_maps_and_validates_on_arc_off(mislabelled):
    _, m = mislabelled
    v, a = m["streams"]["video"], m["streams"]["audio"]
    assert v["scale"] == pytest.approx(31 / 30)
    # true: t_sensor = t_real - 0.3; t_real = t_video * 31/30; t_real = t_audio - 1.0
    assert v["offset_s"] == pytest.approx(-SENSOR_START, abs=0.12)
    assert a["offset_s"] == pytest.approx(AUDIO_START - SENSOR_START, abs=0.12)
    assert (v["status"], a["status"]) == ("candidate", "candidate")
    assert m["tests"]["arc_off"]["passed"]
    assert m["clock_alignment_verified"] is False and m["review"] is None


def test_header_fps_mislabel_shows_in_frame_accuracy(mislabelled):
    _, m = mislabelled
    f = m["tests"]["frame_accuracy"]
    assert f["effective_fps_from_arc"] == pytest.approx(30, abs=0.4)
    # a 15 s arc at 31 instead of 30 fps ends ~0.5 s early on the sensor clock
    assert f["residual_at_header_fps_s"] == pytest.approx(15 * (1 - 30 / 31) + 0, abs=0.15)
    assert abs(f["residual_at_assumed_fps_s"]) < clocksync.HOLDOUT_TOLERANCE_S


def test_hidden_end_misalignment_is_rejected(tmp_path):
    # Arc-on agrees, so the offset fit looks fine; only the hold-out can catch this.
    m = build_clock_map(make_recording(tmp_path / "w-1", audio_arc_off=ARC[1] - 0.6))
    assert m["streams"]["video"]["status"] == "candidate"
    assert m["streams"]["audio"]["status"] == "rejected"
    assert "arc_off" in m["streams"]["audio"]["reasons"][0]


def test_flicker_dips_do_not_split_the_arc():
    t = np.arange(0, 30, 1 / 30)
    x = np.where((t > 5) & (t < 25), 80.0, 10.0)
    x[(t > 14) & (t < 14.8)] = 12.0  # dark spell inside the arc
    whole = detect_boundaries(x, t, 1 / 30, smooth_s=0.2, merge_gap_s=1.0)
    split = detect_boundaries(x, t, 1 / 30, smooth_s=0.2, merge_gap_s=0.5)
    assert whole["arc_on_s"][0] < 5 < whole["arc_on_s"][1] + 0.2
    assert whole["arc_off_s"][0] - 0.2 < 25 < whole["arc_off_s"][1]
    assert split["arc_off_s"][1] < 15 or split["arc_on_s"][0] > 14


def test_smoothing_widens_boundary_intervals():
    t = np.arange(0, 30, 0.02)
    x = np.where((t > 5) & (t < 25), 1.0, 0.0)
    narrow = detect_boundaries(x, t, 0.02)
    wide = detect_boundaries(x, t, 0.02, smooth_s=0.4)
    width = lambda b: b["arc_on_s"][1] - b["arc_on_s"][0]
    assert width(wide) > width(narrow)


def test_artifact_matches_contract(mislabelled):
    _, m = mislabelled
    schema = json.loads((ROOT / "contract" / "clock-map.schema.json").read_text())
    for key in schema["required"]:
        assert key in m
    for name in ("video", "audio", "sensors"):
        assert m["streams"][name]["status"] in ("candidate", "rejected")
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(json.loads(json.dumps(m)), schema)


def test_review_gates_fusion_and_episode(tmp_path, mislabelled):
    folder, m = mislabelled
    path = tmp_path / "map.clockmap.v1.0.0.json"
    clocksync.write_create_only(path, m)
    assert not fusion_gate("recorded", clock_evidence_from_map(m))["aligned_fusion_allowed"]
    episode = export_pilot(folder, clock_map=path)
    assert episode["timeline"]["clock_alignment_verified"] is False
    assert episode["timeline"]["clock_maps"][0]["status"] == "candidate"

    review = write_review(path, "reviewer", "approved")
    evidence = clock_evidence_from_map(m, json.loads(review.read_text()))
    assert fusion_gate("recorded", evidence)["aligned_fusion_allowed"]
    episode = export_pilot(folder, clock_map=path, clock_review=review)
    assert episode["timeline"]["clock_alignment_verified"] is True
    with pytest.raises(FileExistsError):
        write_review(path, "reviewer", "rejected")

    edited = json.loads(path.read_text())
    edited["streams"]["video"]["offset_s"] += 0.5
    assert clock_evidence_from_map(edited, json.loads(review.read_text()))["review_status"] == "pending"


def test_rejected_map_cannot_be_approved(tmp_path):
    m = build_clock_map(make_recording(tmp_path / "w-2", audio_arc_off=ARC[1] - 0.6))
    path = tmp_path / "m.json"
    clocksync.write_create_only(path, m)
    with pytest.raises(ValueError, match="hold-out"):
        write_review(path, "reviewer", "approved")


# ---- arc strike (method 1.1.0) ------------------------------------------------

def strike_trace(dt, strike=True, gap_level=0.0, arc_level=150.0, seed=0):
    """Off, [strike burst at 5.0-5.1 s, gap], sustained arc 5.6-25 s, off."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, 30, dt)
    x = np.where((t >= 5.6) & (t < 25), arc_level + rng.normal(0, 10, t.size), 0.0)
    if strike:
        x[(t >= 5.0) & (t < 5.1)] = arc_level * 1.4
        x[(t >= 5.1) & (t < 5.6)] = gap_level
    return t, x


@pytest.mark.parametrize("merge_gap_s", [0.5, 1.0])
def test_strike_anchors_arc_on_at_first_ignition_whatever_the_merge_rule(merge_gap_s):
    # 1.0.0 reported the strike or the sustained arc depending on whether the 0.5 s
    # gap was shorter than the stream's merge gap; 1.1.0 reports the same onset.
    t, x = strike_trace(0.108)
    old = detect_boundaries(x, t, 0.108, merge_gap_s=merge_gap_s, split_strike=False)
    b = detect_boundaries(x, t, 0.108, merge_gap_s=merge_gap_s)
    assert b["arc_on_s"][0] < 5.0 < b["arc_on_s"][1]
    assert b["strike_s"] == pytest.approx([5.0, 5.0], abs=0.11)
    assert b["sustained_arc_on_s"][0] < 5.6 < b["sustained_arc_on_s"][1]
    assert b["arc_off_s"][0] < 25 < b["arc_off_s"][1]
    on = 5.0 if merge_gap_s == 1.0 else 5.6
    assert old["arc_on_s"][0] < on < old["arc_on_s"][1]


def test_normal_arc_has_no_strike():
    t, x = strike_trace(0.108, strike=False)
    b = detect_boundaries(x, t, 0.108)
    assert b["strike_s"] is None
    assert b["arc_on_s"] == b["sustained_arc_on_s"]
    assert b["arc_on_s"][0] < 5.6 < b["arc_on_s"][1]
    assert b == {**detect_boundaries(x, t, 0.108, split_strike=False),
                 "strike_s": None, "sustained_arc_on_s": b["arc_on_s"]}


def test_dim_single_frame_strike_found_on_unsmoothed_video():
    t, x = strike_trace(1 / 30, arc_level=60.0)
    x[(t >= 5.0) & (t < 5.1)] = 0
    x[np.argmin(np.abs(t - 5.03))] = 15.0  # one frame at 25% of the arc's brightness
    smoothed = detect_boundaries(x, t, 1 / 30, smooth_s=0.2, merge_gap_s=1.0)
    assert smoothed["strike_s"] is None  # the 0.2 s smoothing erases it
    b = detect_boundaries(x, t, 1 / 30, smooth_s=0.2, merge_gap_s=1.0,
                          strike_smooth_s=clocksync.VIDEO_STRIKE_SMOOTH_S,
                          strike_level_frac=clocksync.STRIKE_LEVEL_FRAC["video"])
    assert b["strike_s"] == pytest.approx([5.03, 5.03], abs=0.02)
    assert b["arc_on_s"][0] < 5.03 < b["arc_on_s"][1]


def test_strike_needs_a_quiet_gap():
    # a gap that stays near arc level (e.g. audio: gas and wire noise) is not a strike
    # gap; arc-on then falls at the first ignition anyway
    t, x = strike_trace(0.02, gap_level=110.0)
    b = detect_boundaries(x, t, 0.02)
    assert b["strike_s"] is None
    assert b["arc_on_s"][0] < 5.0 < b["arc_on_s"][1]


def test_dips_inside_the_arc_and_distant_blips_are_not_strikes():
    t, x = strike_trace(0.108, strike=False)
    x[(t >= 3.0) & (t < 3.1)] = 200.0  # blip 2.6 s before the arc: outside the window
    x[(t >= 12.0) & (t < 12.4)] = 0.0  # current dropout inside the arc
    b = detect_boundaries(x, t, 0.108)
    assert b["strike_s"] is None
    assert b["arc_on_s"][0] < 5.6 < b["arc_on_s"][1]


def test_strike_weld_maps_pass_on_all_streams(tmp_path):
    # Sensor and video show strike + dark gap; audio is loud from the strike on.
    # All three anchor on the strike, so the arc-off hold-out passes on both streams.
    m = build_clock_map(make_recording(tmp_path / "w-strike", strike_s=0.55))
    assert m["method_version"] == clocksync.METHOD_VERSION
    s, v, a = (m["streams"][k] for k in ("sensors", "video", "audio"))
    assert s["boundaries"]["strike_s"] is not None
    assert v["boundaries"]["strike_s"] is not None
    assert v["offset_s"] == pytest.approx(-SENSOR_START, abs=0.12)
    assert a["offset_s"] == pytest.approx(AUDIO_START - SENSOR_START, abs=0.12)
    assert (v["status"], a["status"]) == ("candidate", "candidate"), (v["reasons"], a["reasons"])
    sustained = clocksync._mid(s["boundaries"]["sustained_arc_on_s"])
    assert sustained - clocksync._mid(s["boundaries"]["arc_on_s"]) == pytest.approx(0.55, abs=0.15)


def test_smoothing_kernel_is_odd_so_arc_duration_is_unbiased():
    """An even box kernel shifts np.convolve(..., "same") by half a sample, which made
    smoothed streams report arcs one sample too long (clocksync-1.1.0)."""
    for period, smooth in ((1 / 31, 0.2), (1 / 30, 0.2), (0.02, 0.2)):
        t = np.arange(0, 38, period)
        x = np.where((t >= 5.0) & (t < 25.0), 200.0, 5.0)
        smoothed = detect_boundaries(x, t, period, smooth_s=smooth)
        raw = detect_boundaries(x, t, period, smooth_s=0.0)
        dur = lambda b: sum(b["arc_off_s"]) / 2 - sum(b["arc_on_s"]) / 2
        assert abs(dur(smoothed) - dur(raw)) < 1e-9
