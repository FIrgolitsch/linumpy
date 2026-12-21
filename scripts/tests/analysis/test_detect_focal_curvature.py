#!/usr/bin/env python3
import json

import numpy as np
import pytest

from linumpy.io.test_data import get_data
from linumpy.io.zarr import read_omezarr, save_omezarr


@pytest.mark.parametrize("command", ["detect", "estimate", "pool"])
def test_help_of_each_command(script_runner, command):
    ret = script_runner.run([f"linum-{command}-focal-curvature", "--help"])
    assert ret.success


# PyTorch starts a native thread pool that conflicts with threads left by other in-process tests.
@pytest.mark.script_launch_mode("subprocess")
def test_one_shape_is_taken_out_of_every_slab(script_runner, tmp_path):
    """Two slabs show the optics; the third one shows another surface and gets the shape of the two."""
    size, n, planes = 30, 5, 50
    ramp = np.linspace(-0.5, 0.5, size)
    optics, other = np.broadcast_to(3.0 * ramp[:, None], (size, size)), np.broadcast_to(6.0 * ramp[:, None], (size, size))
    shapes = []
    for k, seen in enumerate((optics, optics, optics, other)):
        depth = np.arange(planes)[:, None, None] - np.tile(20.0 + seen, (n, n))[None]
        mosaic = (0.1 + 1.0 / (1.0 + np.exp(-2.0 * depth))).astype(np.float32)
        save_omezarr(mosaic, tmp_path / f"slab{k}.ome.zarr", (0.01, 0.01, 0.01), chunks=(planes, size, size), n_levels=0)
        shapes.append(tmp_path / f"shape{k}.npz")
        ret = script_runner.run(
            [
                "linum-estimate-focal-curvature",
                tmp_path / f"slab{k}.ome.zarr",
                shapes[-1],
                "--overlap_fraction",
                "0",
                "--no-use_gpu",
            ]
        )
        assert ret.success, ret.stderr

    pooled, report = tmp_path / "pooled.npz", tmp_path / "report.json"
    ret = script_runner.run(["linum-pool-focal-curvature", pooled, *shapes, "--report", report])
    assert ret.success, ret.stderr
    slabs = json.loads(report.read_text())["slabs"]
    assert [slabs[f"shape{k}"]["kept"] for k in range(4)] == [True, True, True, False]
    np.testing.assert_allclose(np.load(pooled)["shape"], optics, atol=0.15)

    slab, flattened = tmp_path / "slab3.ome.zarr", tmp_path / "flat.ome.zarr"
    ret = script_runner.run(
        ["linum-detect-focal-curvature", slab, flattened, "--shape", pooled, "--n_levels", "0", "--no-use_gpu"]
    )
    assert ret.success, ret.stderr
    flat = np.asarray(read_omezarr(flattened, level=0)[0])
    face = (flat > 0.6).argmax(axis=0)[:size]
    # The shape of the optics is gone, the slope that belongs to this slab alone is left: 3 planes over the tile.
    assert 2 <= face[-1].mean() - face[0].mean() <= 4


@pytest.mark.script_launch_mode("subprocess")
def test_shape_for_other_tiles_is_refused(script_runner, tmp_path):
    np.savez(tmp_path / "shape.npz", shape=np.zeros((3, 3), dtype=np.float32))
    ret = script_runner.run(
        [
            "linum-detect-focal-curvature",
            get_data("mosaic_3d_omezarr"),
            tmp_path / "o.ome.zarr",
            "--shape",
            tmp_path / "shape.npz",
        ]
    )
    assert not ret.success
    assert "for tiles of (3, 3)" in ret.stderr


# PyTorch starts a native thread pool that conflicts with threads left by other
# in-process tests (e.g. dask from mosaic grid). Run in a subprocess to ensure a
# clean process-level state.
@pytest.mark.script_launch_mode("subprocess")
def test_execute(script_runner, tmp_path):
    input = get_data("mosaic_3d_omezarr")
    output = tmp_path / "fix_focal.ome.zarr"
    ret = script_runner.run(["linum-detect-focal-curvature", input, output])
    assert ret.success


@pytest.mark.script_launch_mode("subprocess")
def test_preserves_voxel_size_n_levels_0(script_runner, tmp_path):
    """Round-trip physical resolution through the focal CLI at --n_levels 0."""
    from linumpy.io.zarr import read_omezarr

    # mosaic_3d_omezarr is cached under LINUMPY_HOME; a pre-fix save_omezarr store
    # would read back [1.0, 1.0, 1.0]. Delete and rebuild if stale before asserting.
    input_path = get_data("mosaic_3d_omezarr")
    _, input_res = read_omezarr(input_path, level=0)
    expected_res = [0.001, 0.001, 0.001]
    if input_res != expected_res:
        import shutil

        shutil.rmtree(input_path)
        input_path = get_data("mosaic_3d_omezarr")
        _, input_res = read_omezarr(input_path, level=0)
    assert input_res == expected_res

    output = tmp_path / "fix_focal_n0.ome.zarr"
    ret = script_runner.run(
        [
            "linum-detect-focal-curvature",
            input_path,
            output,
            "--n_levels",
            "0",
            "--no-use_gpu",
        ]
    )
    assert ret.success, ret.stderr

    _, output_res = read_omezarr(output, level=0)
    assert output_res == expected_res
