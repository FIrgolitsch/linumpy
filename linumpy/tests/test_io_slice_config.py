"""Tests for linumpy/io/slice_config.py."""

import csv
from pathlib import Path

import pytest

from linumpy.io import slice_config


def _write(path: Path, header: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in header})


def _read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open() as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def test_normalize_slice_id_variants():
    assert slice_config.normalize_slice_id(1) == "01"
    assert slice_config.normalize_slice_id("1") == "01"
    assert slice_config.normalize_slice_id("01") == "01"
    assert slice_config.normalize_slice_id("1.0") == "01"
    assert slice_config.normalize_slice_id(" 7 ") == "07"
    assert slice_config.normalize_slice_id("") == ""
    assert slice_config.normalize_slice_id("a_custom_id") == "a_custom_id"


def test_read_round_trip(tmp_path: Path):
    path = tmp_path / "slice_config.csv"
    _write(
        path,
        ["slice_id", "use", "notes"],
        [
            {"slice_id": "00", "use": "true", "notes": ""},
            {"slice_id": "01", "use": "false", "notes": "bad"},
        ],
    )
    rows = slice_config.read(path)
    assert list(rows.keys()) == ["00", "01"]
    assert rows["01"]["use"] == "false"
    assert rows["01"]["notes"] == "bad"


def test_read_normalises_ids(tmp_path: Path):
    path = tmp_path / "slice_config.csv"
    _write(
        path,
        ["slice_id", "use"],
        [
            {"slice_id": "1", "use": "true"},
            {"slice_id": "2.0", "use": "false"},
        ],
    )
    rows = slice_config.read(path)
    assert set(rows) == {"01", "02"}


def test_write_orders_canonical_first(tmp_path: Path):
    path = tmp_path / "slice_config.csv"
    slice_config.write(
        path,
        [
            {"slice_id": "02", "use": True, "custom": "extra", "interpolated": "true"},
            {"slice_id": "01", "use": False, "custom": "foo"},
        ],
    )
    header, rows = _read_rows(path)
    assert header[0] == "slice_id"
    assert "use" in header
    assert "interpolated" in header
    assert "custom" in header
    assert header.index("use") < header.index("custom")
    assert header.index("interpolated") < header.index("custom")
    assert [r["slice_id"] for r in rows] == ["01", "02"]
    assert rows[0]["use"] == "false"
    assert rows[1]["use"] == "true"


def test_stamp_updates_existing_row(tmp_path: Path):
    path_in = tmp_path / "in.csv"
    path_out = tmp_path / "out.csv"
    _write(
        path_in,
        ["slice_id", "use"],
        [{"slice_id": "00", "use": "true"}, {"slice_id": "01", "use": "true"}],
    )
    slice_config.stamp(path_in, path_out, "01", rehomed=True, rehoming_reliable=0)
    rows = slice_config.read(path_out)
    assert rows["01"]["rehomed"] == "true"
    assert rows["01"]["rehoming_reliable"] == "0"
    assert rows["00"].get("rehomed", "") == ""


def test_stamp_adds_unknown_slice(tmp_path: Path):
    path_in = tmp_path / "in.csv"
    path_out = tmp_path / "out.csv"
    _write(path_in, ["slice_id", "use"], [{"slice_id": "00", "use": "true"}])
    slice_config.stamp(path_in, path_out, "03", interpolated=True)
    rows = slice_config.read(path_out)
    assert "03" in rows
    assert rows["03"]["use"] == "false"
    assert rows["03"]["interpolated"] == "true"


def test_merge_fragments(tmp_path: Path):
    base = tmp_path / "base.csv"
    out = tmp_path / "out.csv"
    _write(
        base,
        ["slice_id", "use", "notes"],
        [
            {"slice_id": "00", "use": "true", "notes": ""},
            {"slice_id": "01", "use": "false", "notes": "bad"},
            {"slice_id": "02", "use": "true", "notes": ""},
        ],
    )
    frag1 = tmp_path / "frag1.csv"
    _write(
        frag1,
        ["slice_id", "method_used", "fallback_reason"],
        [{"slice_id": "01", "method_used": "zmorph", "fallback_reason": ""}],
    )
    frag2 = tmp_path / "frag2.csv"
    _write(
        frag2,
        ["slice_id", "method_used"],
        [{"slice_id": "05", "method_used": "weighted"}],
    )
    slice_config.merge_fragments(
        base,
        [frag1, frag2],
        out,
        column_map={
            "method_used": "interpolation_method_used",
            "fallback_reason": "interpolation_fallback_reason",
        },
    )
    rows = slice_config.read(out)
    assert rows["01"]["interpolation_method_used"] == "zmorph"
    assert rows["01"]["notes"] == "bad"
    assert rows["05"]["use"] == "false"
    assert rows["05"]["interpolation_method_used"] == "weighted"


def test_filter_slices_to_use(tmp_path: Path):
    path = tmp_path / "sc.csv"
    _write(
        path,
        ["slice_id", "use"],
        [
            {"slice_id": "00", "use": "true"},
            {"slice_id": "01", "use": "false"},
            {"slice_id": "02", "use": "YES"},
            {"slice_id": "03", "use": ""},
        ],
    )
    assert slice_config.filter_slices_to_use(path) == {"00", "02"}


def test_force_skip_slices(tmp_path: Path):
    path = tmp_path / "sc.csv"
    _write(
        path,
        ["slice_id", "use", "auto_excluded"],
        [
            {"slice_id": "00", "use": "true", "auto_excluded": "false"},
            {"slice_id": "01", "use": "false", "auto_excluded": "false"},
            {"slice_id": "02", "use": "true", "auto_excluded": "true"},
        ],
    )
    assert slice_config.force_skip_slices(path) == {"01", "02"}


def test_is_interpolated(tmp_path: Path):
    path = tmp_path / "sc.csv"
    _write(
        path,
        ["slice_id", "use", "interpolated"],
        [
            {"slice_id": "00", "use": "true", "interpolated": "false"},
            {"slice_id": "01", "use": "false", "interpolated": "true"},
        ],
    )
    assert slice_config.is_interpolated(path, "01") is True
    assert slice_config.is_interpolated(path, 0) is False
    assert slice_config.is_interpolated(path, 99) is False


def test_read_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        slice_config.read(tmp_path / "does_not_exist.csv")


def test_stamp_preserves_unknown_extra_columns(tmp_path: Path):
    path_in = tmp_path / "in.csv"
    path_out = tmp_path / "out.csv"
    _write(
        path_in,
        ["slice_id", "use", "legacy_metric"],
        [{"slice_id": "00", "use": "true", "legacy_metric": "42.0"}],
    )
    slice_config.stamp(path_in, path_out, "00", interpolated=True)
    rows = slice_config.read(path_out)
    assert rows["00"]["legacy_metric"] == "42.0"
    assert rows["00"]["interpolated"] == "true"


def test_signal_lost_slices_reads_the_flag_and_survives_a_stamp(tmp_path: Path):
    src = tmp_path / "slice_config.csv"
    _write(
        src,
        ["slice_id", "use", "signal_lost"],
        [
            {"slice_id": "20", "use": "true", "signal_lost": ""},
            {"slice_id": "21", "use": "true", "signal_lost": "true"},
            {"slice_id": "22", "use": "true", "signal_lost": "false"},
        ],
    )
    assert slice_config.signal_lost_slices(src) == {"21"}
    # A stage that stamps another column keeps the flag.
    out = tmp_path / "stamped.csv"
    slice_config.stamp(src, out, "20", rehomed=True)
    assert slice_config.signal_lost_slices(out) == {"21"}
    # A file from before the column flags nothing.
    old = tmp_path / "old.csv"
    _write(old, ["slice_id", "use"], [{"slice_id": "21", "use": "true"}])
    assert slice_config.signal_lost_slices(old) == set()


def test_shift_overrides_reads_complete_rows_and_refuses_partial_ones(tmp_path: Path):
    header = ["slice_id", "use", "shift_override_from", "shift_override_x_mm", "shift_override_y_mm", "shift_override_source"]
    src = tmp_path / "slice_config.csv"
    _write(
        src,
        header,
        [
            {"slice_id": "33", "use": "true"},
            {
                "slice_id": "34",
                "use": "true",
                "shift_override_from": "33",
                "shift_override_x_mm": "0.13207",
                "shift_override_y_mm": "-0.07637",
                "shift_override_source": "measured on the slabs",
            },
        ],
    )
    assert slice_config.shift_overrides(src) == [
        {"fixed_id": 33, "moving_id": 34, "x_shift_mm": 0.13207, "y_shift_mm": -0.07637}
    ]
    # A file from before the columns has no override.
    old = tmp_path / "old.csv"
    _write(old, ["slice_id", "use"], [{"slice_id": "34", "use": "true"}])
    assert slice_config.shift_overrides(old) == []
    # Half an override is an error, not a silent zero.
    partial = tmp_path / "partial.csv"
    _write(partial, header, [{"slice_id": "34", "use": "true", "shift_override_x_mm": "0.1"}])
    with pytest.raises(ValueError, match="slice 34"):
        slice_config.shift_overrides(partial)
    bad = tmp_path / "bad.csv"
    row: dict[str, object] = {
        "slice_id": "34",
        "use": "true",
        "shift_override_from": "33",
        "shift_override_x_mm": "a",
        "shift_override_y_mm": "0",
    }
    _write(bad, header, [row])
    with pytest.raises(ValueError, match="not numeric"):
        slice_config.shift_overrides(bad)


def test_galvo_shift_overrides_reads_whole_numbers_only(tmp_path: Path):
    src = tmp_path / "slice_config.csv"
    header = ["slice_id", "use", "notes", "galvo_shift_override"]
    _write(
        src,
        header,
        [
            {"slice_id": "39", "use": "true"},
            {"slice_id": "40", "use": "true", "notes": "detection missed it, 251 of 280 tiles", "galvo_shift_override": "282"},
            {"slice_id": "41", "use": "true", "galvo_shift_override": "148.0"},
        ],
    )
    assert slice_config.galvo_shift_overrides(src) == {"40": 282, "41": 148}
    old = tmp_path / "old.csv"
    _write(old, ["slice_id", "use"], [{"slice_id": "40", "use": "true"}])
    assert slice_config.galvo_shift_overrides(old) == {}
    for bad_value in ("28.5", "many"):
        bad = tmp_path / f"bad_{bad_value}.csv"
        _write(bad, header, [{"slice_id": "40", "use": "true", "galvo_shift_override": bad_value}])
        with pytest.raises(ValueError, match="slice 40"):
            slice_config.galvo_shift_overrides(bad)


def test_cuts_between_leaves_out_slices_that_share_their_face_with_the_next(tmp_path: Path):
    src = tmp_path / "slice_config.csv"
    _write(
        src,
        ["slice_id", "use", "same_face_as_next"],
        [
            {"slice_id": "20", "use": "true"},
            {"slice_id": "21", "use": "false", "same_face_as_next": "true"},
            {"slice_id": "22", "use": "true"},
            {"slice_id": "23", "use": "true"},
        ],
    )
    shared = slice_config.same_face_slices(src)
    assert shared == {"21"}
    # z21 is a second scan of the face of z22: z20 to z22 is one interval, not two.
    assert slice_config.cuts_between(20, 22, shared) == 1
    assert slice_config.cuts_between(20, 21, shared) == 1
    assert slice_config.cuts_between(21, 22, shared) == 1
    assert slice_config.cuts_between(21, 23, shared) == 1
    assert slice_config.cuts_between(20, 23, shared) == 2
    assert slice_config.cuts_between(22, 23, shared) == 1
    # Without the flag the numbers count.
    assert slice_config.cuts_between(20, 22) == 2
    old = tmp_path / "old.csv"
    _write(old, ["slice_id", "use"], [{"slice_id": "21", "use": "true"}])
    assert slice_config.same_face_slices(old) == set()


def test_keep_dim_tissue_slices_reads_the_flag(tmp_path: Path):
    src = tmp_path / "slice_config.csv"
    src.write_text(
        "slice_id,use,face_above_window,keep_dim_tissue\n21,true,,true\n22,true,true,\n23,true,,no\n", encoding="utf-8"
    )
    assert slice_config.keep_dim_tissue_slices(src) == {"21"}
    old = tmp_path / "old.csv"
    old.write_text("slice_id,use\n21,true\n", encoding="utf-8")
    assert slice_config.keep_dim_tissue_slices(old) == set()


def test_face_above_window_slices_reads_the_flag(tmp_path: Path):
    src = tmp_path / "slice_config.csv"
    _write(
        src,
        ["slice_id", "use", "notes", "face_above_window"],
        [
            {"slice_id": "18", "use": "true", "notes": "window below the face, set by hand", "face_above_window": "true"},
            {"slice_id": "19", "use": "true", "face_above_window": "TRUE"},
            {"slice_id": "22", "use": "true", "face_above_window": ""},
        ],
    )
    assert slice_config.face_above_window_slices(src) == {"18", "19"}
    old = tmp_path / "old.csv"
    _write(old, ["slice_id", "use"], [{"slice_id": "19", "use": "true"}])
    assert slice_config.face_above_window_slices(old) == set()


def test_depth_step_overrides_reads_whole_planes_of_one_or_more(tmp_path: Path):
    src = tmp_path / "slice_config.csv"
    header = ["slice_id", "use", "depth_step_override"]
    _write(
        src,
        header,
        [
            {"slice_id": "19", "use": "true"},
            {"slice_id": "20", "use": "false"},
            {"slice_id": "22", "use": "true", "depth_step_override": "22"},
            {"slice_id": "23", "use": "true", "depth_step_override": "18.0"},
        ],
    )
    assert slice_config.depth_step_overrides(src) == {"22": 22, "23": 18}
    old = tmp_path / "old.csv"
    _write(old, ["slice_id", "use"], [{"slice_id": "22", "use": "true"}])
    assert slice_config.depth_step_overrides(old) == {}
    for bad_value in ("21.5", "0", "-10", "deep"):
        bad = tmp_path / f"bad_{bad_value}.csv"
        _write(bad, header, [{"slice_id": "22", "use": "true", "depth_step_override": bad_value}])
        with pytest.raises(ValueError, match="slice 22"):
            slice_config.depth_step_overrides(bad)
