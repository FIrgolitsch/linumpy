#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import zarr
import zarr.storage

from linumpy.io.zarr import AnalysisOmeZarrWriter, read_omezarr


def test_help(script_runner):
    ret = script_runner.run(["linum-pack-zarr-zipstore", "--help"])
    assert ret.success


def test_packs_a_folder_and_refuses_to_overwrite(script_runner, tmp_path: Path):
    folder = tmp_path / "volume.ome.zarr"
    volume = np.random.default_rng(0).random((20, 30, 30), dtype=np.float32)
    writer = AnalysisOmeZarrWriter(folder, volume.shape, chunk_shape=(16, 16, 16), dtype=np.float32)
    writer[:] = volume
    writer.finalize([0.01, 0.01, 0.01], target_resolutions_um=[10, 25], use_gpu=False)

    ret = script_runner.run(["linum-pack-zarr-zipstore", folder, tmp_path / "release" / "B1.ome.zarr.zip"])
    assert not ret.success  # the release folder does not exist: nothing is created on the way

    archive = tmp_path / "B1.ome.zarr.zip"
    ret = script_runner.run(["linum-pack-zarr-zipstore", folder, archive])
    assert ret.success
    level0 = zarr.open_array(store=zarr.storage.ZipStore(archive, mode="r"), path="0", mode="r")
    np.testing.assert_array_equal(np.asarray(level0[:]), volume)
    np.testing.assert_array_equal(np.asarray(read_omezarr(archive, level=0)[0][:]), volume)
    assert folder.is_dir()

    ret = script_runner.run(["linum-pack-zarr-zipstore", folder, archive])
    assert not ret.success
    assert "not overwritten" in ret.stderr
