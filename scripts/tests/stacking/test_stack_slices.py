#!/usr/bin/env python3
"""Tests for ``scripts/stacking/linum_stack_slices_motor.py``.

The motor-stacking script is loaded via :mod:`importlib` so its pure helper
functions (canvas sizing, transform loading) can be characterized on small
synthetic inputs, without depending on real OME-Zarr slice volumes.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "stacking" / "linum_stack_slices_motor.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("linum_stack_slices_motor", SCRIPT_PATH)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_help(script_runner):
    ret = script_runner.run(["linum-stack-slices-2d", "--help"])
    assert ret.success


def test_stack_slices_motor_help(script_runner):
    ret = script_runner.run(["linum-stack-slices-motor", "--help"])
    assert ret.success


# ---------------------------------------------------------------------------
# compute_output_shape (canvas sizing)
# ---------------------------------------------------------------------------


class TestComputeOutputShape:
    def test_single_slice_no_shift(self):
        mod = _load_module()
        first_vol_shape = (10, 20, 30)  # Z, Y, X
        ny, nx, x0, y0 = mod.compute_output_shape({0: "slice0"}, {0: (0.0, 0.0)}, first_vol_shape)
        assert (ny, nx) == (20, 30)
        assert (x0, y0) == (0, 0)

    def test_two_slices_offset_expands_canvas(self):
        mod = _load_module()
        first_vol_shape = (10, 20, 30)
        cumsum_px = {0: (0.0, 0.0), 1: (5.0, -3.0)}
        ny, nx, x0, y0 = mod.compute_output_shape({0: "slice0", 1: "slice1"}, cumsum_px, first_vol_shape)
        assert nx == 35
        assert ny == 23
        assert x0 == 0
        assert y0 == -3


# ---------------------------------------------------------------------------
# load_registration_transforms
# ---------------------------------------------------------------------------


class TestLoadRegistrationTransforms:
    def _write_transform_dir(self, tmp_path: Path, metrics: dict | None) -> None:
        transform_dir = tmp_path / "slice_z01"
        transform_dir.mkdir()
        sitk.WriteTransform(sitk.Euler2DTransform(), str(transform_dir / "transform.tfm"))
        (transform_dir / "offsets.txt").write_text("5\n10\n")
        if metrics is not None:
            (transform_dir / "pairwise_registration_metrics.json").write_text(json.dumps(metrics))

    def test_loads_transform_offsets_and_confidence(self, tmp_path: Path):
        mod = _load_module()
        metrics = {
            "overall_status": "ok",
            "metrics": {
                "registration_confidence": {"value": 0.9},
                "translation_x": {"value": 1.5},
                "translation_y": {"value": -2.0},
                "z_correlation": {"value": 0.8},
                "rotation": {"value": 0.1},
            },
        }
        self._write_transform_dir(tmp_path, metrics)

        transforms, pairwise, _sources = mod.load_registration_transforms(tmp_path, [0, 1])

        assert transforms[1] is not None
        _tfm, fixed_z, moving_z, confidence = transforms[1]
        assert fixed_z == 5
        assert moving_z == 10
        assert abs(confidence - 0.9) < 1e-9
        assert pairwise[1] == (1.5, -2.0, 0.8)

    def test_missing_transform_dir_returns_none(self, tmp_path: Path):
        mod = _load_module()
        transforms, pairwise, _sources = mod.load_registration_transforms(tmp_path, [0, 1])
        assert transforms[1] is None
        assert pairwise == {}

    def test_skip_error_status_discards_transform(self, tmp_path: Path):
        mod = _load_module()
        self._write_transform_dir(tmp_path, {"overall_status": "error", "metrics": {}})

        transforms, _pairwise, _sources = mod.load_registration_transforms(tmp_path, [0, 1], skip_error_status=True)

        assert transforms[1] is None


# ---------------------------------------------------------------------------
# Depth of the joints, end to end
# ---------------------------------------------------------------------------


def _textured_block(nz: int, shape: tuple[int, int] = (160, 160)) -> np.ndarray:
    """Tissue whose fine structure changes smoothly with depth, in a round footprint."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(7)
    noise = gaussian_filter(rng.normal(size=(nz, *shape)).astype(np.float32), (4.0, 3.0, 3.0))
    noise /= noise.std()
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    inside = ((yy - shape[0] / 2) ** 2 + (xx - shape[1] / 2) ** 2) < (0.45 * shape[0]) ** 2
    return np.where(inside[None], 0.3 * (1.0 + 0.4 * noise), 0.0).astype(np.float32)


def _plane_correlation(a: np.ndarray, b: np.ndarray) -> float:
    mask = (a > 0) & (b > 0)
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def test_stack_places_each_slab_at_its_measured_depth(script_runner, tmp_path):
    """Slabs that start 17, 23 and 20 planes below the one above, with slabs of unequal depth."""
    import dask.array as da
    import zarr

    from linumpy.io.zarr import read_omezarr, save_omezarr

    block = _textured_block(140)
    tops = [0, 17, 40, 60]
    depths = [44, 58, 36, 44]
    slices_dir = tmp_path / "slices"
    slices_dir.mkdir()
    for index, (top, depth) in enumerate(zip(tops, depths, strict=True)):
        decay = np.exp(-0.03 * np.arange(depth, dtype=np.float32))[:, None, None]
        slab = block[top : top + depth] * decay
        save_omezarr(da.from_array(slab), slices_dir / f"slice_z{index:02d}.ome.zarr", (0.01, 0.01, 0.01))
    shifts = tmp_path / "shifts_xy.csv"
    rows = ["fixed_id,moving_id,x_shift,y_shift,x_shift_mm,y_shift_mm,reliable"]
    rows += [f"{index},{index + 1},0,0,0,0,1" for index in range(len(tops) - 1)]
    shifts.write_text("\n".join(rows) + "\n")
    out = tmp_path / "stack.ome.zarr"

    ret = script_runner.run(
        [
            "linum-stack-slices-motor",
            str(slices_dir),
            str(shifts),
            str(out),
            "--use_expected_overlap",
            "--no_xy_shift",
            "--blend",
            "--blend_cut_face_planes",
            "8",
            "--z_step_from_structure",
            "--z_step_search_vox",
            "8",
            "--output_stacking_decisions",
            str(tmp_path / "decisions.csv"),
        ]
    )
    assert ret.success, ret.stderr

    # The table of decisions says, per joint, the step between the cut faces and how it was set.
    import csv

    with (tmp_path / "decisions.csv").open(newline="") as handle:
        decisions = {int(row["slice_id"]): row for row in csv.DictReader(handle)}
    assert [int(decisions[sid]["z_step"]) for sid in (1, 2, 3)] == [17, 23, 20]
    assert int(decisions[1]["moving_z_start"]) == 3 and int(decisions[2]["moving_z_start"]) == 0
    assert all(decisions[sid]["overlap_source"] == "structure" and decisions[sid]["z_step_reason"] == "" for sid in (1, 2, 3))
    assert all(0.7 <= float(decisions[sid]["z_step_slope"]) <= 1.3 for sid in (1, 2, 3))
    assert decisions[1]["signal_lost"] == "False"

    # The second slab starts three planes above the interval: those planes are
    # left out and it is handed over at the interval. The others start at
    # their own top. No slab is moved because its overlap differs from the others'.
    attrs = zarr.open_group(str(out), mode="r").attrs
    assert attrs["slab_z_starts"] == [0, 20, 40, 60]
    stack, _ = read_omezarr(out, level=0)
    stack = np.asarray(stack[:])
    assert stack.shape[0] == 60 + depths[-1]
    for plane in (5, 18, 22, 35, 45, 58, 62, 90):
        assert _plane_correlation(stack[plane], block[plane]) > 0.97, plane


def test_stack_levels_a_local_brightness_difference_at_a_joint(script_runner, tmp_path):
    """One slab is brighter than its neighbours on one side of the image."""
    import dask.array as da

    from linumpy.io.zarr import read_omezarr, save_omezarr

    block = _textured_block(110)
    brighter = np.ones(block.shape[1:], dtype=np.float32)
    brighter[:, : block.shape[2] // 2] = 1.3
    slices_dir = tmp_path / "slices"
    slices_dir.mkdir()
    for index, top in enumerate((0, 20, 40)):
        slab = block[top : top + 44] * (brighter[None] if index == 1 else 1.0)
        save_omezarr(da.from_array(slab), slices_dir / f"slice_z{index:02d}.ome.zarr", (0.01, 0.01, 0.01))
    shifts = tmp_path / "shifts_xy.csv"
    shifts.write_text("fixed_id,moving_id,x_shift,y_shift,x_shift_mm,y_shift_mm,reliable\n0,1,0,0,0,0,1\n1,2,0,0,0,0,1\n")

    def stack(name: str, *options: str) -> np.ndarray:
        out = tmp_path / name
        ret = script_runner.run(
            [
                "linum-stack-slices-motor",
                str(slices_dir),
                str(shifts),
                str(out),
                "--use_expected_overlap",
                "--no_xy_shift",
                "--blend",
                "--blend_cut_face_planes",
                "8",
                "--no-local_depth_gain",
                *options,
            ]
        )
        assert ret.success, ret.stderr
        volume, _ = read_omezarr(out, level=0)
        return np.asarray(volume[:])

    def largest_step(volume: np.ndarray) -> float:
        """Largest change of the bright side from one plane to the next, relative to the block."""
        half = block.shape[2] // 2
        inside = block[0, :, :half] > 0
        ratio = [volume[z, :, :half][inside] / block[z, :, :half][inside] for z in range(84)]
        level = np.array([np.log(np.median(plane)) for plane in ratio])
        return float(np.abs(np.diff(level)).max())

    plain = stack("plain.ome.zarr")
    levelled = stack("levelled.ome.zarr", "--joint_level_planes", "10")
    assert largest_step(plain) > 0.04
    assert largest_step(levelled) < 0.5 * largest_step(plain)
    # The other side of the image was the same in all three slabs and stays as it was.
    right = (slice(None), slice(None), slice(block.shape[2] // 2 + 48, None))
    np.testing.assert_allclose(levelled[right], plain[right], rtol=0.02, atol=1e-4)


def test_stack_hands_over_below_a_cut_face_that_dips(script_runner, tmp_path):
    """The cut face of one slab lies up to six planes lower on one side, with a dim ramp under it."""
    import dask.array as da

    from linumpy.io.zarr import read_omezarr, save_omezarr

    block = _textured_block(110)
    slices_dir = tmp_path / "slices"
    slices_dir.mkdir()
    surface = np.round(np.linspace(0, 6, block.shape[2])).astype(int)
    for index, top in enumerate((0, 20, 40)):
        slab = block[top : top + 44].copy()
        if index == 1:
            for x in range(slab.shape[2]):
                slab[: surface[x], :, x] = 0.0
                for step in range(3):
                    slab[surface[x] + step, :, x] *= 0.15 + 0.25 * step
        save_omezarr(da.from_array(slab), slices_dir / f"slice_z{index:02d}.ome.zarr", (0.01, 0.01, 0.01))
    shifts = tmp_path / "shifts_xy.csv"
    shifts.write_text("fixed_id,moving_id,x_shift,y_shift,x_shift_mm,y_shift_mm,reliable\n0,1,0,0,0,0,1\n1,2,0,0,0,0,1\n")

    def dark_fraction(name: str, *options: str) -> float:
        out = tmp_path / name
        ret = script_runner.run(
            [
                "linum-stack-slices-motor",
                str(slices_dir),
                str(shifts),
                str(out),
                "--use_expected_overlap",
                "--no_xy_shift",
                "--blend",
                "--blend_cut_face_planes",
                "8",
                "--no-local_depth_gain",
                *options,
            ]
        )
        assert ret.success, ret.stderr
        volume, _ = read_omezarr(out, level=0)
        volume = np.asarray(volume[:])
        tissue = block[: volume.shape[0]] > 0.1
        return float(((volume[tissue] / block[: volume.shape[0]][tissue]) < 0.8).mean())

    plain = dark_fraction("plain.ome.zarr")
    followed = dark_fraction("followed.ome.zarr", "--surface_handover_planes", "12")
    assert plain > 0.002
    assert followed < 0.1 * plain


def test_stack_keeps_the_slab_above_under_a_slab_flagged_signal_lost(script_runner, tmp_path):
    """One slab is bright for five planes and black below on half of its area; slice_config flags it."""
    import dask.array as da

    from linumpy.io.zarr import read_omezarr, save_omezarr

    block = _textured_block(110)
    half = block.shape[2] // 2
    slices_dir = tmp_path / "slices"
    slices_dir.mkdir()
    for index, top in enumerate((0, 20, 40)):
        slab = block[top : top + 44].copy()
        if index == 1:
            slab[5:, :, :half] *= 0.1
        save_omezarr(da.from_array(slab), slices_dir / f"slice_z{index:02d}.ome.zarr", (0.01, 0.01, 0.01))
    shifts = tmp_path / "shifts_xy.csv"
    shifts.write_text("fixed_id,moving_id,x_shift,y_shift,x_shift_mm,y_shift_mm,reliable\n0,1,0,0,0,0,1\n1,2,0,0,0,0,1\n")
    plain_config = tmp_path / "plain.csv"
    plain_config.write_text("slice_id,use\n00,true\n01,true\n02,true\n")
    flagged_config = tmp_path / "flagged.csv"
    flagged_config.write_text("slice_id,use,signal_lost\n00,true,\n01,true,true\n02,true,false\n")

    def dark_fraction(name: str, *options: str) -> float:
        out = tmp_path / name
        ret = script_runner.run(
            [
                "linum-stack-slices-motor",
                str(slices_dir),
                str(shifts),
                str(out),
                "--use_expected_overlap",
                "--no_xy_shift",
                "--blend",
                "--blend_cut_face_planes",
                "8",
                "--no-local_depth_gain",
                "--surface_handover_planes",
                "40",
                *options,
            ]
        )
        assert ret.success, ret.stderr
        volume, _ = read_omezarr(out, level=0)
        volume = np.asarray(volume[:])
        # The overlap of the first two slabs, where the slab above still has the tissue.
        overlap = (slice(26, 42), slice(None), slice(8, half - 8))
        tissue = block[overlap] > 0.1
        return float(((volume[overlap][tissue] / block[overlap][tissue]) < 0.5).mean())

    plain = dark_fraction("plain.ome.zarr", "--slice_config", str(plain_config))
    flagged = dark_fraction("flagged.ome.zarr", "--slice_config", str(flagged_config))
    assert plain > 0.8
    assert flagged < 0.05


def test_stack_writes_its_depth_decisions_into_the_slice_config(script_runner, tmp_path):
    """Three slabs, the second one missing: the copy of slice_config says how deep each slab was put and why."""
    import dask.array as da

    from linumpy.io import slice_config as slice_config_io
    from linumpy.io.zarr import save_omezarr

    block = _textured_block(130)
    slices_dir = tmp_path / "slices"
    slices_dir.mkdir()
    for index, top in ((0, 0), (1, 23), (3, 63)):
        save_omezarr(da.from_array(block[top : top + 44]), slices_dir / f"slice_z{index:02d}.ome.zarr", (0.01, 0.01, 0.01))
    shifts = tmp_path / "shifts_xy.csv"
    shifts.write_text("fixed_id,moving_id,x_shift,y_shift,x_shift_mm,y_shift_mm,reliable\n0,1,0,0,0,0,1\n1,3,0,0,0,0,1\n")
    config = tmp_path / "slice_config.csv"
    config.write_text("slice_id,use,notes\n00,true,first\n01,true,\n02,false,lost\n03,true,\n")
    stamped = tmp_path / "slice_config_stacked.csv"
    ret = script_runner.run(
        [
            "linum-stack-slices-motor",
            str(slices_dir),
            str(shifts),
            str(tmp_path / "stack.ome.zarr"),
            "--use_expected_overlap",
            "--no_xy_shift",
            "--blend",
            "--no-local_depth_gain",
            "--z_step_from_structure",
            "--z_step_search_vox",
            "8",
            "--slice_config",
            str(config),
            "--slice_config_out",
            str(stamped),
        ]
    )
    assert ret.success, ret.stderr
    rows = slice_config_io.read(stamped)
    # The input rows are kept as they were.
    assert rows["00"]["notes"] == "first"
    assert rows["02"]["use"] == "false"
    # The first slab has no slab above; the excluded one was not stacked.
    assert rows["00"]["depth_step_planes"] == ""
    assert rows["02"]["depth_step_planes"] == ""
    # Slab 1 lies 23 planes under slab 0 and was measured.
    assert rows["01"]["depth_step_planes"] == "23"
    assert rows["01"]["depth_step_source"] == "measured"
    assert rows["01"]["depth_planes_left_out"] == "0"
    # Slab 3 follows a missing slab: two intervals, not measured.
    assert rows["03"]["depth_step_planes"] == "40"
    assert rows["03"]["depth_step_source"] == "interval (1 slice missing above)"


def test_stack_counts_one_interval_across_a_slice_that_shares_its_face_with_the_next(script_runner, tmp_path):
    """Slice 2 is a second scan of the face of slice 3 and is excluded: slice 3 lies one interval under slice 1."""
    import dask.array as da

    from linumpy.io import slice_config as slice_config_io
    from linumpy.io.zarr import save_omezarr

    block = _textured_block(130)
    slices_dir = tmp_path / "slices"
    slices_dir.mkdir()
    for index, top in ((0, 0), (1, 20), (3, 41)):
        save_omezarr(da.from_array(block[top : top + 44]), slices_dir / f"slice_z{index:02d}.ome.zarr", (0.01, 0.01, 0.01))
    shifts = tmp_path / "shifts_xy.csv"
    shifts.write_text("fixed_id,moving_id,x_shift,y_shift,x_shift_mm,y_shift_mm,reliable\n0,1,0,0,0,0,1\n1,3,0,0,0,0,1\n")
    config = tmp_path / "slice_config.csv"
    config.write_text("slice_id,use,same_face_as_next\n00,true,\n01,true,\n02,false,true\n03,true,\n")
    stamped = tmp_path / "slice_config_stacked.csv"
    ret = script_runner.run(
        [
            "linum-stack-slices-motor",
            str(slices_dir),
            str(shifts),
            str(tmp_path / "stack.ome.zarr"),
            "--use_expected_overlap",
            "--no_xy_shift",
            "--blend",
            "--no-local_depth_gain",
            "--z_step_from_structure",
            "--z_step_search_vox",
            "8",
            "--slice_config",
            str(config),
            "--slice_config_out",
            str(stamped),
        ]
    )
    assert ret.success, ret.stderr
    rows = slice_config_io.read(stamped)
    # One interval, so the joint is measured like any other: 21 planes, not the 40 of a missing slice.
    assert rows["03"]["depth_step_planes"] == "21"
    assert rows["03"]["depth_step_source"] == "measured"
    assert rows["02"]["same_face_as_next"] == "true"


def test_stack_puts_a_slab_at_the_depth_step_set_in_the_slice_config(script_runner, tmp_path):
    """Slice 3 starts 8 planes under slice 1 (slice 2 is left out): no interval count and no match gives that."""
    import dask.array as da
    import zarr

    from linumpy.io import slice_config as slice_config_io
    from linumpy.io.zarr import read_omezarr, save_omezarr

    block = _textured_block(130)
    slices_dir = tmp_path / "slices"
    slices_dir.mkdir()
    for index, top in ((0, 0), (1, 20), (3, 28)):
        save_omezarr(da.from_array(block[top : top + 44]), slices_dir / f"slice_z{index:02d}.ome.zarr", (0.01, 0.01, 0.01))
    shifts = tmp_path / "shifts_xy.csv"
    shifts.write_text("fixed_id,moving_id,x_shift,y_shift,x_shift_mm,y_shift_mm,reliable\n0,1,0,0,0,0,1\n1,3,0,0,0,0,1\n")
    config = tmp_path / "slice_config.csv"
    config.write_text("slice_id,use,depth_step_override\n00,true,\n01,true,\n02,false,\n03,true,8\n")
    stamped = tmp_path / "slice_config_stacked.csv"
    out = tmp_path / "stack.ome.zarr"
    ret = script_runner.run(
        [
            "linum-stack-slices-motor",
            str(slices_dir),
            str(shifts),
            str(out),
            "--use_expected_overlap",
            "--no_xy_shift",
            "--blend",
            "--no-local_depth_gain",
            "--z_step_from_structure",
            "--z_step_search_vox",
            "8",
            "--slice_config",
            str(config),
            "--slice_config_out",
            str(stamped),
        ]
    )
    assert ret.success, ret.stderr
    rows = slice_config_io.read(stamped)
    assert rows["03"]["depth_step_planes"] == "8"
    assert rows["03"]["depth_step_source"] == "slice config (depth_step_override)"
    assert rows["03"]["depth_planes_left_out"] == "0"
    assert rows["01"]["depth_step_source"] == "measured"
    assert zarr.open_group(str(out), mode="r").attrs["slab_z_starts"] == [0, 20, 28]
    stack, _ = read_omezarr(out, level=0)
    stack = np.asarray(stack[:])
    assert stack.shape[0] == 28 + 44
    for plane in (5, 22, 30, 45, 65):
        assert _plane_correlation(stack[plane], block[plane]) > 0.97, plane
