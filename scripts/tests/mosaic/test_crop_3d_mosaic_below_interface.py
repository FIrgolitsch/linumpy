#!/usr/bin/env python3
import pytest

from linumpy.geometry.resampling import resolution_is_mm


def test_help(script_runner):
    ret = script_runner.run(["linum-crop-3d-mosaic-below-interface", "--help"])
    assert ret.success


@pytest.mark.parametrize(
    ("resolution", "expected_mm"),
    [
        ((0.0035, 0.0035, 0.0035), True),  # stored as mm (3.5 µm)
        ((3.5, 3.5, 3.5), False),  # stored as µm
        ((10.0, 10.0, 10.0), False),
        ((1e-3, 1e-3, 1e-3), True),
    ],
)
def test_resolution_is_mm_heuristic(resolution, expected_mm):
    """Sub-micron voxels are impossible in practice, so <1 ⇒ mm, ≥1 ⇒ µm."""
    assert resolution_is_mm(resolution) is expected_mm


def test_crop_depth_voxels_respects_um_resolution():
    """Regression for the crop depth calculation when resolution is in µm.

    The script historically assumed ``res[0]`` was in mm, which inflated
    ``resolution_um`` by 1000x for legacy mosaics that still stored µm in
    their NGFF metadata -- effectively asking for ``depth_um/1000`` voxels
    and returning a single-voxel crop regardless of the requested depth.
    """
    depth_um = 400.0

    res_mm = (0.0035, 0.0035, 0.0035)
    resolution_um_from_mm = res_mm[0] * 1000 if resolution_is_mm(res_mm) else float(res_mm[0])
    depth_px_from_mm = round(depth_um / resolution_um_from_mm)

    res_um = (3.5, 3.5, 3.5)
    resolution_um_from_um = res_um[0] * 1000 if resolution_is_mm(res_um) else float(res_um[0])
    depth_px_from_um = round(depth_um / resolution_um_from_um)

    assert depth_px_from_mm == depth_px_from_um
    assert depth_px_from_mm == round(depth_um / 3.5)


def test_surface_index_keeps_the_window_from_that_plane_without_detection(script_runner, tmp_path):
    """A slab that is tissue from its first plane on: the detection lands inside it, --surface_index 0 keeps it all."""
    import dask.array as da
    import numpy as np

    from linumpy.io.zarr import read_omezarr, save_omezarr

    rng = np.random.default_rng(5)
    nz = 55
    decay = np.exp(-0.05 * np.arange(nz, dtype=np.float32))[:, None, None]
    vol = (20.0 * decay * (1.0 + 0.1 * rng.random((nz, 48, 48)))).astype(np.float32)
    vol[:, :8, :] = 1.0  # agarose on one side
    src = tmp_path / "slab.ome.zarr"
    save_omezarr(da.from_array(vol), src, (0.01, 0.01, 0.01), n_levels=0)
    out = tmp_path / "cropped.ome.zarr"

    ret = script_runner.run(
        [
            "linum-crop-3d-mosaic-below-interface",
            str(src),
            str(out),
            "--depth",
            "600",
            "--crop_before_interface",
            "--flatten_tilt",
            "--surface_index",
            "0",
            "--n_levels",
            "0",
        ]
    )
    assert ret.success, ret.stderr
    assert "Surface set by hand at plane 0" in ret.stdout
    cropped, _ = read_omezarr(out, level=0)
    cropped = np.asarray(cropped[:])
    assert cropped.shape == vol.shape
    np.testing.assert_allclose(cropped, vol, rtol=1e-6)
