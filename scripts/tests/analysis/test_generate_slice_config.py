#!/usr/bin/env python3
import csv
from pathlib import Path


def test_help(script_runner):
    ret = script_runner.run(["linum-generate-slice-config", "--help"])
    assert ret.success


def test_from_shifts_file(script_runner, tmp_path):
    """Test generating slice config from an existing shifts file."""
    # Create a sample shifts file
    shifts_file = tmp_path / "shifts_xy.csv"
    with Path(shifts_file).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fixed_id", "moving_id", "x_shift", "y_shift", "x_shift_mm", "y_shift_mm"])
        writer.writerow([0, 1, 10, 5, 0.01, 0.005])
        writer.writerow([1, 2, 8, 3, 0.008, 0.003])
        writer.writerow([2, 3, 12, 7, 0.012, 0.007])

    output = tmp_path / "slice_config.csv"
    ret = script_runner.run(
        ["linum-generate-slice-config", str(shifts_file), str(output), "--from_shifts", "--exclude_first", "0"]
    )
    assert ret.success
    assert output.exists()

    # Verify the content
    with Path(output).open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 4  # slices 0, 1, 2, 3
    for row in rows:
        assert row["use"] == "true"
        assert row["slice_id"] in ["00", "01", "02", "03"]


def test_from_shifts_file_with_exclude(script_runner, tmp_path):
    """Test generating slice config with exclusions."""
    # Create a sample shifts file
    shifts_file = tmp_path / "shifts_xy.csv"
    with Path(shifts_file).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fixed_id", "moving_id", "x_shift", "y_shift", "x_shift_mm", "y_shift_mm"])
        writer.writerow([0, 1, 10, 5, 0.01, 0.005])
        writer.writerow([1, 2, 8, 3, 0.008, 0.003])
        writer.writerow([2, 3, 12, 7, 0.012, 0.007])

    output = tmp_path / "slice_config.csv"
    ret = script_runner.run(
        [
            "linum-generate-slice-config",
            str(shifts_file),
            str(output),
            "--from_shifts",
            "--exclude_first",
            "0",
            "--exclude",
            "1",
            "2",
        ]
    )
    assert ret.success
    assert output.exists()

    # Verify the content
    with Path(output).open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 4
    for row in rows:
        if row["slice_id"] in ["01", "02"]:
            assert row["use"] == "false"
        else:
            assert row["use"] == "true"


def test_existing_rows_are_kept_and_only_new_slices_are_added(script_runner, tmp_path):
    """A config that is generated again keeps what was set by hand."""
    from linumpy.io import slice_config as slice_config_io

    shifts_file = tmp_path / "shifts_xy.csv"
    with Path(shifts_file).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fixed_id", "moving_id", "x_shift", "y_shift", "x_shift_mm", "y_shift_mm"])
        writer.writerow([1, 2, 10, 5, 0.01, 0.005])
        writer.writerow([2, 3, 8, 3, 0.008, 0.003])
        writer.writerow([3, 4, 8, 3, 0.008, 0.003])

    output = tmp_path / "slice_config.csv"
    output.write_text(
        "slice_id,use,notes,signal_lost,galvo_shift_override\n"
        '02,true,"kept, with a comma",true,\n'
        "03,false,overview scan,,\n"
        "21,true,not in the shifts file,,282\n"
    )
    ret = script_runner.run(
        [
            "linum-generate-slice-config",
            str(shifts_file),
            str(output),
            "--from_shifts",
            "--exclude_first",
            "1",
            "--existing",
            str(output),
            "-f",
        ]
    )
    assert ret.success, ret.stderr
    rows = slice_config_io.read(output)
    assert sorted(rows) == ["01", "02", "03", "04", "21"]
    # Rows that were there are unchanged, also the one for a slice the shifts file does not have.
    assert rows["02"]["use"] == "true"
    assert rows["02"]["notes"] == "kept, with a comma"
    assert rows["02"]["signal_lost"] == "true"
    assert rows["03"]["use"] == "false"
    assert rows["03"]["notes"] == "overview scan"
    assert slice_config_io.galvo_shift_overrides(output) == {"21": 282}
    # New slices are added with the generated defaults.
    assert rows["01"]["use"] == "false"
    assert rows["01"]["notes"] == "calibration_slice"
    assert rows["04"]["use"] == "true"
    # Without --existing nothing of the old file is read: the path may not exist.
    fresh = tmp_path / "fresh.csv"
    ret = script_runner.run(
        [
            "linum-generate-slice-config",
            str(shifts_file),
            str(fresh),
            "--from_shifts",
            "--existing",
            str(tmp_path / "none.csv"),
        ]
    )
    assert ret.success, ret.stderr
    assert sorted(slice_config_io.read(fresh)) == ["01", "02", "03", "04"]
