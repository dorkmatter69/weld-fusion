"""Checks derived from the observed Intel sample schema, without licensed data."""

import numpy as np
import pytest

from weldfusion.dataset import discover_samples, load_sensor_table


def test_intel_date_time_and_blank_trailing_remark(tmp_path):
    path = tmp_path / "04-01-23-0024-00.csv"
    path.write_text(
        "Date,Time,Part No,Pressure,CO2 Weld Flow,Feed,Primary Weld Current,"
        "Wire Consumed,Secondary Weld Voltage,Remarks \n"
        "4/1/2023,05:22:48.385,04-01-23-0024-00,4.38,-0.01,0.02,0.00,0.98,0.00\n"
        "4/1/2023,05:22:48.494,04-01-23-0024-00,4.38,0.01,0.02,0.00,1.15,0.00\n"
        "4/1/2023,05:22:48.603,04-01-23-0024-00,4.38,0.00,0.02,193.3,1.15,40.23\n"
    )
    table = load_sensor_table(path)
    assert np.allclose(table.timestamps_s, [0, 0.109, 0.218])
    assert "Remarks" in table.dropped_columns
    assert table.column("Primary Weld Current")[-1] == 193.3
    assert table.column("CO2 Weld Flow")[0] == -0.01


def test_non_monotonic_recorded_times_are_rejected(tmp_path):
    path = tmp_path / "backwards.csv"
    path.write_text(
        "Date,Time,Primary Weld Current\n"
        "4/1/2023,05:22:48.494,0\n"
        "4/1/2023,05:22:48.385,10\n"
    )
    with pytest.raises(ValueError, match="non-increasing"):
        load_sensor_table(path)


def test_manifest_joins_by_directory_and_is_not_a_sample(tmp_path):
    (tmp_path / "manifest.csv").write_text(
        "CATEGORY,SUBDIRS,WELD_TYPE,SPLIT\n"
        "Good,group-a/04-01-23-0024-00,FILLET,TRAIN\n"
        "Bad,group-b/04-01-23-0024-00,NON_FILLET,TEST\n"
    )
    for group in ("group-a", "group-b"):
        folder = tmp_path / group / "04-01-23-0024-00"
        folder.mkdir(parents=True)
        (folder / "04-01-23-0024-00.avi").write_bytes(b"avi")
    samples = discover_samples(tmp_path)
    assert len(samples) == 2
    assert {s.label for s in samples} == {"Good", "Bad"}
    assert {s.extra["manifest"]["SPLIT"] for s in samples} == {"TRAIN", "TEST"}
    assert sum(s.is_defect is False for s in samples) == 1
    assert len({s.output_name(duplicate_stem=True) for s in samples}) == 2


def test_non_increasing_recorded_times_can_be_dropped_and_are_counted(tmp_path):
    path = tmp_path / "repeats.csv"
    path.write_text(
        "Date,Time,Primary Weld Current\n"
        "4/1/2023,07:45:40.678,1\n"
        "4/1/2023,07:45:40.778,2\n"
        "4/1/2023,07:45:40.778,3\n"   # repeated reading: dropped
        "4/1/2023,07:45:40.910,4\n"
        "4/1/2023,07:45:40.10,5\n"    # earlier than the last kept row: dropped
        "4/1/2023,07:45:41.095,6\n"
    )
    table = load_sensor_table(path, on_non_increasing="drop")
    assert np.allclose(table.timestamps_s, [0, 0.1, 0.232, 0.417])
    assert table.column("Primary Weld Current").tolist() == [1, 2, 4, 6]
    assert table.timestamp_repair == {
        "policy": "drop_rows_not_strictly_later_than_last_kept",
        "rows_in": 6, "rows_dropped_repeated_time": 1,
        "rows_dropped_earlier_time": 1, "rows_out": 4,
    }
    assert len(table) == 4


def test_clean_recorded_times_report_no_repair(tmp_path):
    path = tmp_path / "clean.csv"
    path.write_text("Date,Time,Primary Weld Current\n"
                    "4/1/2023,05:22:48.385,0\n4/1/2023,05:22:48.494,10\n")
    assert load_sensor_table(path, on_non_increasing="drop").timestamp_repair is None


def test_unknown_policy_is_refused(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("Date,Time,Primary Weld Current\n4/1/2023,05:22:48.385,0\n")
    with pytest.raises(ValueError, match="on_non_increasing"):
        load_sensor_table(path, on_non_increasing="sort")
