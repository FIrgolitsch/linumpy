#!/usr/bin/env python3
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import zarr
import zarr.storage

from linumpy.io.zarr import read_omezarr, read_omezarr_origins, read_omezarr_resolutions


def _nifti(path: Path, data: np.ndarray, voxel_mm: float, origin_mm: tuple[float, float, float]) -> Path:
    affine = np.diag([voxel_mm, voxel_mm, voxel_mm, 1.0])
    affine[:3, 3] = origin_mm
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)
    return path


def _multiscales(folder: Path) -> dict:
    return json.loads((folder / "zarr.json").read_text())["attributes"]["ome"]["multiscales"][0]


def test_help(script_runner):
    ret = script_runner.run(["linum-nifti-levels-to-omezarr", "--help"])
    assert ret.success


def test_levels_keep_their_voxels_and_the_place_their_affines_give(script_runner, tmp_path: Path):
    """Two sizes on grids that share their first voxel on x and are shifted on y and z, as the Allen CCF sizes are."""
    rng = np.random.default_rng(0)
    fine = rng.integers(0, 60000, (12, 10, 8), dtype=np.uint16)  # (x, y, z)
    coarse = rng.integers(0, 60000, (6, 5, 4), dtype=np.uint16)
    files = [
        _nifti(tmp_path / "a_10um.nii.gz", fine, 0.01, (-5.7, -5.3, -4.0)),
        _nifti(tmp_path / "a_25um.nii.gz", coarse, 0.025, (-5.7, -5.285, -3.985)),
    ]
    (tmp_path / "about.json").write_text(json.dumps({"description": "average", "levels": ["as rendered", "as rendered"]}))
    folder = tmp_path / "a.ome.zarr"

    ret = script_runner.run(
        [
            "linum-nifti-levels-to-omezarr",
            folder,
            *files,
            "--name",
            "average",
            "--metadata",
            tmp_path / "about.json",
            "--type",
            "rendered at each size",
            "--zipstore",
        ]
    )
    assert ret.success, ret.stderr

    multiscales = _multiscales(folder)
    assert multiscales["name"] == "average"
    assert multiscales["type"] == "rendered at each size"
    assert [axis["name"] for axis in multiscales["coordinateSystems"][0]["axes"]] == ["z", "y", "x"]
    assert multiscales["datasets"][0]["coordinateTransformations"] == [
        {"type": "scale", "scale": [0.01, 0.01, 0.01], "input": {"path": "0"}, "output": {"name": "intrinsic"}}
    ]
    assert multiscales["datasets"][1]["coordinateTransformations"][0]["transformations"] == [
        {"type": "scale", "scale": [0.025, 0.025, 0.025]},
        {"type": "translation", "translation": [0.015, 0.015, 0.0]},  # (z, y, x): not the 0.0075 of shared edges
    ]
    assert multiscales["metadata"]["description"] == "average"
    assert multiscales["metadata"]["files"] == ["a_10um.nii.gz", "a_25um.nii.gz"]
    assert multiscales["metadata"]["nifti_origin_of_level_0_mm_zyx"] == [-4.0, -5.3, -5.7]

    archive = tmp_path / "a.ome.zarr.zip"
    assert read_omezarr_resolutions(archive) == [[0.01] * 3, [0.025] * 3]
    assert read_omezarr_origins(archive) == [[0.0, 0.0, 0.0], [0.015, 0.015, 0.0]]
    for level, data in enumerate((fine, coarse)):
        stored = read_omezarr(archive, level=level)[0]
        assert stored.dtype == np.uint16
        np.testing.assert_array_equal(np.asarray(stored[:]), data.T)


def test_a_4d_file_becomes_channels_and_a_label_volume_carries_its_labels(script_runner, tmp_path: Path):
    rng = np.random.default_rng(1)
    fine = rng.random((8, 6, 4, 3), dtype=np.float32)  # (x, y, z, volume)
    fine[0, 0, 0, :] = np.nan
    coarse = rng.random((4, 3, 2, 3), dtype=np.float32)
    files = [
        _nifti(tmp_path / "m_50um.nii.gz", fine, 0.05, (0.0, 0.0, 0.0)),
        _nifti(tmp_path / "m_100um.nii.gz", coarse, 0.1, (0.025, 0.025, 0.025)),
    ]
    (tmp_path / "label.json").write_text(json.dumps({"colors": [{"label-value": 1, "rgba": [255, 0, 0, 255]}]}))
    folder = tmp_path / "m.ome.zarr"

    ret = script_runner.run(["linum-nifti-levels-to-omezarr", folder, *files, "--image_label", tmp_path / "label.json"])
    assert ret.success, ret.stderr

    multiscales = _multiscales(folder)
    axes = multiscales["coordinateSystems"][0]["axes"]
    assert [axis["name"] for axis in axes] == ["c", "z", "y", "x"]
    assert axes[0] == {"name": "c", "type": "channel", "discrete": True}
    assert multiscales["datasets"][1]["coordinateTransformations"][0]["transformations"] == [
        {"type": "scale", "scale": [1.0, 0.1, 0.1, 0.1]},
        {"type": "translation", "translation": [0.0, 0.025, 0.025, 0.025]},
    ]
    ome = json.loads((folder / "zarr.json").read_text())["attributes"]["ome"]
    assert ome["image-label"] == {"colors": [{"label-value": 1, "rgba": [255, 0, 0, 255]}]}
    level0 = zarr.open_array(store=zarr.storage.LocalStore(folder), path="0", mode="r")
    assert level0.shape == (3, 4, 6, 8)
    assert level0.chunks[0] == 1
    np.testing.assert_array_equal(np.asarray(level0[:]), fine.T)  # NaN stays NaN


def test_refuses_a_rotated_affine_and_an_existing_folder(script_runner, tmp_path: Path):
    data = np.zeros((4, 4, 4), dtype=np.uint8)
    good = _nifti(tmp_path / "good.nii.gz", data, 0.01, (0.0, 0.0, 0.0))
    affine = np.diag([-0.01, 0.01, 0.01, 1.0])  # x runs to the left
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "left.nii.gz")
    folder = tmp_path / "out.ome.zarr"

    ret = script_runner.run(["linum-nifti-levels-to-omezarr", folder, tmp_path / "left.nii.gz"])
    assert not ret.success
    assert "positive diagonal" in ret.stderr
    assert not folder.exists()

    assert script_runner.run(["linum-nifti-levels-to-omezarr", folder, good]).success
    ret = script_runner.run(["linum-nifti-levels-to-omezarr", folder, good])
    assert not ret.success
    assert "already exists" in ret.stderr
