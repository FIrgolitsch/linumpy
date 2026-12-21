#!/usr/bin/env python3
import numpy as np
import pytest
import SimpleITK as sitk


def test_help(script_runner):
    ret = script_runner.run(["linum-estimate-illumination", "--help"])
    assert ret.success


# PyTorch starts a native thread pool that conflicts with threads left by other in-process tests.
@pytest.mark.script_launch_mode("subprocess")
def test_finds_a_known_flatfield(script_runner, tmp_path):
    size, grid = 64, 8
    y, x = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size), indexing="ij")
    field = np.exp(-0.5 * ((x - 0.2) ** 2 + y**2))
    field /= field.mean()
    rng = np.random.default_rng(0)
    level = rng.uniform(80, 120, size=(grid, grid))
    mosaic = np.kron(level, np.ones((size, size))) * np.tile(field, (grid, grid))
    mosaic += rng.normal(0, 1, size=mosaic.shape)
    source, found = tmp_path / "mosaic.nii.gz", tmp_path / "flatfield.nii.gz"
    sitk.WriteImage(sitk.GetImageFromArray(mosaic.astype(np.float32)), str(source))

    ret = script_runner.run(["linum-estimate-illumination", str(source), str(found), "--tile_shape", str(size), str(size)])

    assert ret.success, ret.stderr
    flatfield = sitk.GetArrayFromImage(sitk.ReadImage(str(found)))
    assert flatfield.shape == (size, size)
    np.testing.assert_allclose(flatfield, field, atol=0.05)
