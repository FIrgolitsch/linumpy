from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from linumpy.imaging.orientation import (
    compute_centered_reference_and_transform,
    sitk_transform_to_affine_matrix,
    store_transform_in_metadata,
)


class TestSitkTransformToAffineMatrix:
    def test_identity_transform_yields_identity_matrix(self):
        transform = sitk.Euler3DTransform()
        matrix = sitk_transform_to_affine_matrix(transform)
        assert matrix.shape == (4, 4)
        np.testing.assert_allclose(matrix, np.eye(4), atol=1e-12)

    def test_affine_transform_translation_is_permuted_to_zyx(self):
        transform = sitk.AffineTransform(3)
        transform.SetTranslation((1.0, 2.0, 3.0))
        matrix = sitk_transform_to_affine_matrix(transform)
        np.testing.assert_allclose(matrix[:3, 3], [3.0, 2.0, 1.0], atol=1e-12)

    def test_unsupported_transform_type_raises(self):
        transform = sitk.TranslationTransform(3)
        with pytest.raises(ValueError, match="Unsupported transform type"):
            sitk_transform_to_affine_matrix(transform)


class TestComputeCenteredReferenceAndTransform:
    @staticmethod
    def _make_moving(shape=(20, 20, 20), spacing=(0.1, 0.1, 0.1)):
        z, y, x = np.indices(shape, dtype=np.float32)
        cz, cy, cx = shape[0] / 2, shape[1] / 2, shape[2] / 2
        rz, ry, rx = shape[0] * 0.3, shape[1] * 0.3, shape[2] * 0.3
        mask = ((z - cz) / rz) ** 2 + ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 < 1
        image = sitk.GetImageFromArray(mask.astype(np.float32))
        image.SetSpacing((spacing[2], spacing[1], spacing[0]))
        image.SetOrigin((0.0, 0.0, 0.0))
        image.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
        return image, int(mask.sum())

    def test_reference_origin_is_zero(self):
        moving, _ = self._make_moving()
        reference, _ = compute_centered_reference_and_transform(moving, sitk.Euler3DTransform())
        assert reference.GetOrigin() == pytest.approx((0.0, 0.0, 0.0))

    def test_rotation_preserves_brain_volume(self):
        moving, brain_voxels = self._make_moving()
        transform = sitk.Euler3DTransform()
        transform.SetRotation(np.deg2rad(15), np.deg2rad(-10), np.deg2rad(30))
        transform.SetTranslation((0.3, -0.2, 0.1))
        center_mm = moving.TransformContinuousIndexToPhysicalPoint([axis / 2.0 for axis in moving.GetSize()])
        transform.SetCenter(center_mm)

        reference, composite = compute_centered_reference_and_transform(moving, transform)

        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(reference)
        resampler.SetTransform(composite)
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetDefaultPixelValue(0.0)
        output = resampler.Execute(moving)
        array = sitk.GetArrayFromImage(output)

        nonzero = (array > 0.5).sum()
        assert abs(int(nonzero) - brain_voxels) / brain_voxels < 0.05


def test_store_transform_in_metadata_writes_affine_block(tmp_path: Path):
    import json

    store_path = tmp_path / "test.ome.zarr"
    store_path.mkdir()
    initial_attrs = {
        "multiscales": [
            {
                "version": "0.4",
                "axes": [
                    {"name": "z", "type": "space", "unit": "millimeter"},
                    {"name": "y", "type": "space", "unit": "millimeter"},
                    {"name": "x", "type": "space", "unit": "millimeter"},
                ],
                "datasets": [{"path": "0", "coordinateTransformations": []}],
            }
        ]
    }
    (store_path / ".zattrs").write_text(json.dumps(initial_attrs))

    transform = sitk.Euler3DTransform()
    transform.SetTranslation((0.5, 1.5, 2.5))

    store_transform_in_metadata(store_path, transform)

    with (store_path / ".zattrs").open() as handle:
        metadata = json.load(handle)

    affine = metadata["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]
    matrix = np.array(affine["affine"]).reshape(4, 4)
    np.testing.assert_allclose(matrix[:3, 3], [2.5, 1.5, 0.5], atol=1e-12)


def test_resampling_onto_the_grid_matches_resampling_onto_the_reference_image():
    import numpy as np
    import SimpleITK as sitk

    from linumpy.imaging.orientation import compute_centered_grid_and_transform

    volume = np.random.default_rng(16).random((12, 20, 16), dtype=np.float32)
    moving = sitk.GetImageFromArray(volume)
    moving.SetSpacing((0.02, 0.01, 0.03))
    transform = sitk.Euler3DTransform()
    transform.SetCenter(moving.TransformContinuousIndexToPhysicalPoint([8, 10, 6]))
    transform.SetRotation(0.1, -0.2, 0.3)
    transform.SetTranslation((0.01, -0.02, 0.03))

    reference, composite = compute_centered_reference_and_transform(moving, transform)
    by_reference = sitk.ResampleImageFilter()
    by_reference.SetReferenceImage(reference)
    by_reference.SetInterpolator(sitk.sitkLinear)
    by_reference.SetDefaultPixelValue(0.25)
    by_reference.SetTransform(composite)
    expected = by_reference.Execute(moving)

    size, spacing, composite_grid = compute_centered_grid_and_transform(moving, transform)
    by_grid = sitk.ResampleImageFilter()
    by_grid.SetSize(size)
    by_grid.SetOutputSpacing(spacing)
    by_grid.SetOutputOrigin((0.0, 0.0, 0.0))
    by_grid.SetOutputDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
    by_grid.SetInterpolator(sitk.sitkLinear)
    by_grid.SetDefaultPixelValue(0.25)
    by_grid.SetTransform(composite_grid)
    result = by_grid.Execute(moving)

    assert result.GetSize() == expected.GetSize()
    assert result.GetSpacing() == expected.GetSpacing()
    assert result.GetPixelID() == expected.GetPixelID()
    assert np.array_equal(sitk.GetArrayViewFromImage(result), sitk.GetArrayViewFromImage(expected))


def test_affine_matrix_maps_points_as_simpleitk_does_for_rotations_about_three_axes():
    """An Euler transform composes its rotations in SimpleITK's order, not in the order z, y, x."""
    transform = sitk.Euler3DTransform()
    transform.SetCenter((0.1, 0.15, 0.05))
    transform.SetRotation(0.4, -0.5, 0.6)
    transform.SetTranslation((0.01, -0.02, 0.03))
    point = (0.12, 0.2, 0.07)

    matrix = sitk_transform_to_affine_matrix(transform)

    np.testing.assert_allclose((matrix @ [*point[::-1], 1.0])[:3], transform.TransformPoint(point)[::-1], atol=1e-12)


def _pyramid_06(tmp_path: Path) -> Path:
    from linumpy.io.zarr import AnalysisOmeZarrWriter

    folder = tmp_path / "volume.ome.zarr"
    volume = np.random.default_rng(0).random((20, 30, 30), dtype=np.float32)
    writer = AnalysisOmeZarrWriter(folder, volume.shape, chunk_shape=(16, 16, 16), dtype=np.float32)
    writer[:] = volume
    writer.finalize([0.01, 0.01, 0.01], target_resolutions_um=[10, 25], use_gpu=False)
    return folder


def test_store_transform_in_an_ngff_06_store_adds_a_coordinate_system_and_the_affine_into_it(tmp_path: Path):
    """The affine maps a point of the volume to where the registration puts it; the levels stay as they were."""
    import json

    from linumpy.io.zarr import read_omezarr_origins, read_omezarr_resolutions

    folder = _pyramid_06(tmp_path)
    before = json.loads((folder / "zarr.json").read_text())["attributes"]["ome"]["multiscales"][0]
    transform = sitk.Euler3DTransform()
    transform.SetCenter((0.1, 0.15, 0.05))
    transform.SetRotation(0.1, -0.2, 0.3)
    transform.SetTranslation((0.01, -0.02, 0.03))

    store_transform_in_metadata(folder, transform)
    store_transform_in_metadata(folder, transform)  # storing again replaces, it does not add a second one

    ome = json.loads((folder / "zarr.json").read_text())["attributes"]["ome"]
    after = ome["multiscales"][0]
    assert ome["version"] == "0.6"
    assert after["datasets"] == before["datasets"]
    assert [system["name"] for system in after["coordinateSystems"]] == ["intrinsic", "ras"]
    assert after["coordinateSystems"][1]["axes"] == before["coordinateSystems"][0]["axes"]
    (affine,) = after["coordinateTransformations"]
    assert affine["type"] == "affine"
    assert affine["input"] == {"name": "intrinsic"}
    assert affine["output"] == {"name": "ras"}
    matrix = np.array(affine["affine"])
    assert matrix.shape == (3, 4)
    # SimpleITK maps a point of the target to a point of the volume (x, y, z); the stored affine goes the
    # other way, in (z, y, x).
    in_target = (0.12, 0.2, 0.07)
    in_volume = transform.TransformPoint(in_target)
    np.testing.assert_allclose(matrix @ [*in_volume[::-1], 1.0], in_target[::-1], atol=1e-12)

    assert read_omezarr_resolutions(folder) == [[0.01] * 3, [0.025] * 3]
    assert read_omezarr_origins(folder)[1] == [0.0075] * 3


def test_store_transform_refuses_a_zarr_v3_store_older_than_ngff_06(tmp_path: Path):
    import zarr

    folder = tmp_path / "old.ome.zarr"
    group = zarr.open_group(str(folder), mode="w", zarr_format=3)
    axes = [{"name": name, "type": "space", "unit": "millimeter"} for name in "zyx"]
    datasets = [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [0.01, 0.01, 0.01]}]}]
    group.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": axes, "datasets": datasets}]}

    with pytest.raises(ValueError, match=r"older than OME-Zarr 0\.6"):
        store_transform_in_metadata(folder, sitk.Euler3DTransform())
