"""Tests for linumpy/io/zarr.py OME-Zarr metadata round-trip."""

from pathlib import Path

import dask.array as da
import numpy as np
import pytest

from linumpy.io.zarr import read_omezarr, save_omezarr

VOXEL_SIZE_MM = (0.01, 0.01, 0.01)
TILE_FOV_MM = 0.875


def _small_volume() -> da.Array:
    return da.from_array(np.zeros((2, 10, 10), dtype=np.float32))


def test_save_omezarr_preserves_voxel_size_n_levels_0(tmp_path: Path) -> None:
    out = tmp_path / "volume.ome.zarr"
    save_omezarr(
        _small_volume(),
        out,
        voxel_size=VOXEL_SIZE_MM,
        chunks=(2, 10, 10),
        n_levels=0,
    )
    _, scale = read_omezarr(out, 0)
    assert scale == list(VOXEL_SIZE_MM)


def test_save_omezarr_preserves_voxel_size_pyramid(tmp_path: Path) -> None:
    out = tmp_path / "pyramid.ome.zarr"
    save_omezarr(
        _small_volume(),
        out,
        voxel_size=VOXEL_SIZE_MM,
        chunks=(2, 10, 10),
        n_levels=1,
    )
    _, scale_l0 = read_omezarr(out, 0)
    _, scale_l1 = read_omezarr(out, 1)
    assert scale_l0 == list(VOXEL_SIZE_MM)
    assert scale_l1 == [v * 2 for v in VOXEL_SIZE_MM]


def test_tile_size_px_from_resolution(tmp_path: Path) -> None:
    out = tmp_path / "tile_sizing.ome.zarr"
    save_omezarr(
        _small_volume(),
        out,
        voxel_size=VOXEL_SIZE_MM,
        chunks=(2, 10, 10),
        n_levels=0,
    )
    _, res = read_omezarr(out, 0)
    tile_px = round(TILE_FOV_MM / float(res[1]))
    assert tile_px == 88


def test_writer_levels_carry_their_own_voxel_size(tmp_path: Path) -> None:
    """Levels added by hand can have any shape and voxel size, and read back as written."""
    from linumpy.io.zarr import OmeZarrWriter, read_omezarr_resolutions

    path = tmp_path / "levels.ome.zarr"
    writer = OmeZarrWriter(path, shape=(8, 16, 16), chunk_shape=(8, 8, 8), shards=(8, 16, 16))
    level = writer.add_level(shape=(3, 6, 6), chunk_shape=(3, 3, 3), shards=(3, 6, 6))
    base = np.arange(8 * 16 * 16, dtype=np.float32).reshape(8, 16, 16)
    coarse = np.arange(3 * 6 * 6, dtype=np.float32).reshape(3, 6, 6)
    writer[:] = base
    level[:] = coarse
    writer.finalize_levels([[0.002, 0.001, 0.001], [0.005, 0.005, 0.005]])

    assert read_omezarr_resolutions(path) == [[0.002, 0.001, 0.001], [0.005, 0.005, 0.005]]
    vol0, res0 = read_omezarr(path, level=0)
    vol1, res1 = read_omezarr(path, level=1)
    last, res_last = read_omezarr(path, level=-1)
    np.testing.assert_array_equal(vol0[:], base)
    np.testing.assert_array_equal(vol1[:], coarse)
    np.testing.assert_array_equal(last[:], coarse)
    assert list(res0) == [0.002, 0.001, 0.001]
    assert list(res1) == [0.005, 0.005, 0.005]
    assert list(res_last) == [0.005, 0.005, 0.005]
    assert vol1.chunks == (3, 3, 3)


def test_writer_refuses_to_mix_added_levels_with_the_factor_2_pyramid(tmp_path: Path) -> None:
    """finalize would write its own level 1 over the one added by hand."""
    from linumpy.io.zarr import OmeZarrWriter

    writer = OmeZarrWriter(tmp_path / "mixed.ome.zarr", shape=(8, 16, 16), chunk_shape=(8, 8, 8))
    writer.add_level(shape=(3, 6, 6), chunk_shape=(3, 3, 3))
    with pytest.raises(ValueError, match="finalize_levels"):
        writer.finalize([0.002, 0.001, 0.001], 0)
    with pytest.raises(ValueError, match="voxel sizes"):
        writer.finalize_levels([[0.002, 0.001, 0.001]])


def test_analysis_pyramid_keeps_level_0_when_it_is_the_first_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 10 um volume finalised with a 10 um first level is not resampled onto itself.

    The resize to the same shape gave back the same voxels, after reading and
    writing the whole volume once more. Level 0 has to hold what was written,
    and only the coarser levels are computed.
    """
    from linumpy.io.zarr import AnalysisOmeZarrWriter

    rng = np.random.default_rng(0)
    vol = rng.gamma(2.0, 1.0, size=(60, 150, 170)).astype(np.float32)
    path = tmp_path / "vol.ome.zarr"
    writer = AnalysisOmeZarrWriter(path, vol.shape, chunk_shape=(32, 64, 64), dtype=np.float32)
    writer[:] = vol

    import linumpy.io.pyramid as pyramid

    resampled_to: list[tuple[int, ...]] = []
    original = pyramid.downsample_antialiased

    def spy(source: object, target_shapes: list, **kwargs: object) -> list[np.ndarray]:
        resampled_to.extend(tuple(int(v) for v in shape) for shape in target_shapes)
        return original(source, target_shapes, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(pyramid, "downsample_antialiased", spy)
    writer.finalize([0.01, 0.01, 0.01], target_resolutions_um=[10, 25, 50, 100], make_isotropic=True, use_gpu=False)

    # Only the coarser levels are computed, in one call.
    assert resampled_to == [(24, 60, 68), (12, 30, 34), (6, 15, 17)]
    level0, res0 = read_omezarr(path, level=0)
    np.testing.assert_array_equal(level0[:], vol)
    assert level0.chunks == (32, 64, 64)
    assert list(res0) == [0.01, 0.01, 0.01]
    assert [read_omezarr(path, level=k)[0].shape for k in range(4)] == [
        (60, 150, 170),
        (24, 60, 68),
        (12, 30, 34),
        (6, 15, 17),
    ]


def test_analysis_pyramid_still_resamples_an_anisotropic_base(tmp_path: Path) -> None:
    """When the base is not at the first target resolution, level 0 is replaced as before."""
    from linumpy.io.zarr import AnalysisOmeZarrWriter

    rng = np.random.default_rng(1)
    vol = rng.random((40, 60, 60), dtype=np.float32)
    path = tmp_path / "aniso.ome.zarr"
    writer = AnalysisOmeZarrWriter(path, vol.shape, chunk_shape=(20, 30, 30), dtype=np.float32)
    writer[:] = vol
    writer.finalize([0.005, 0.01, 0.01], target_resolutions_um=[10, 25], make_isotropic=True)

    level0, res0 = read_omezarr(path, level=0)
    assert level0.shape == (20, 60, 60)
    assert list(res0) == pytest.approx([0.01, 0.01, 0.01])


def test_readers_agree_with_the_ome_zarr_reader_on_a_file_it_wrote(tmp_path: Path) -> None:
    """The level paths and voxel sizes are read with zarr alone; ome_zarr's Reader has to give the same.

    ome_zarr writes and reads OME-Zarr 0.5, so the file is written with its own writer.
    """
    import zarr
    from ome_zarr.io import parse_url
    from ome_zarr.reader import Multiscales, Reader
    from ome_zarr.writer import write_image

    from linumpy.io.zarr import generate_axes_dict, read_omezarr_origins, read_omezarr_resolutions, resolve_omezarr_level_path

    path = tmp_path / "volume.ome.zarr"
    data = da.from_array(np.arange(16 * 32 * 32, dtype=np.float32).reshape(16, 32, 32))
    factors = [dict.fromkeys("zyx", 2**i) for i in (1, 2)]
    write_image(
        data,
        zarr.open_group(str(path), mode="w"),
        scale_factors=factors,
        axes=generate_axes_dict(3),
        scale={"z": 0.2, "y": 0.01, "x": 0.02},
    )
    location = parse_url(path)
    assert location is not None
    node = next(iter(Reader(location)()))
    spec = next(spec for spec in node.specs if isinstance(spec, Multiscales))
    transforms = node.metadata["coordinateTransformations"]
    assert len(spec.datasets) == 3
    for level in (0, 1, 2, -1):
        expected_scale = next(tr["scale"] for tr in transforms[level] if tr["type"] == "scale")
        volume, scale = read_omezarr(path, level=level)
        assert list(scale) == list(expected_scale)
        assert resolve_omezarr_level_path(path, level) == path / spec.datasets[level]
        assert volume.shape == node.data[level].shape
    assert read_omezarr_resolutions(path) == [[float(v) for v in tr[0]["scale"]] for tr in transforms]
    # ome_zarr states the translation of a resized level beside its scale; the reader returns what the file states.
    stated = [next((tr["translation"] for tr in level if tr["type"] == "translation"), [0.0] * 3) for level in transforms]
    assert stated[1] == [0.1, 0.005, 0.01]
    assert read_omezarr_origins(path) == stated


def _write_with(writer: str, path: Path, volume: np.ndarray) -> None:
    """Write *volume* at 10 um with one of the three pyramid writers."""
    from linumpy.io.zarr import AnalysisOmeZarrWriter, OmeZarrWriter

    if writer == "save_omezarr":
        save_omezarr(da.from_array(volume), path, voxel_size=VOXEL_SIZE_MM, chunks=(16, 16, 16), n_levels=2)
    elif writer == "factor_2":
        factor_2 = OmeZarrWriter(path, volume.shape, chunk_shape=(16, 16, 16), dtype=np.float32)
        factor_2[:] = volume
        factor_2.finalize(list(VOXEL_SIZE_MM), n_levels=2)
    else:
        analysis = AnalysisOmeZarrWriter(path, volume.shape, chunk_shape=(16, 16, 16), dtype=np.float32)
        analysis[:] = volume
        analysis.finalize(list(VOXEL_SIZE_MM), target_resolutions_um=[10, 25, 50], make_isotropic=True, use_gpu=False)


def _blob(shape: tuple[int, int, int], centre: tuple[float, float, float], sigma: float) -> np.ndarray:
    """A smooth blob away from the faces of the volume."""
    grids = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in shape), indexing="ij")
    distance2 = sum((g - c) ** 2 for g, c in zip(grids, centre, strict=True))
    return np.exp(-distance2 / (2 * sigma**2)).astype(np.float32)


WRITERS = ["save_omezarr", "factor_2", "analysis"]


@pytest.mark.parametrize("writer", WRITERS)
def test_writers_describe_the_pyramid_in_ngff_06(tmp_path: Path, writer: str) -> None:
    """One coordinate system; level 0 maps into it by a scale, a coarser level by scale then translation."""
    import json

    path = tmp_path / "volume.ome.zarr"
    _write_with(writer, path, _blob((48, 64, 80), (20.0, 30.0, 45.0), 5.0))

    ome = json.loads((path / "zarr.json").read_text())["attributes"]["ome"]
    assert ome["version"] == "0.6"
    (multiscales,) = ome["multiscales"]
    assert "axes" not in multiscales
    assert "version" not in multiscales
    axes = [{"name": name, "type": "space", "unit": "millimeter"} for name in "zyx"]
    assert multiscales["coordinateSystems"] == [{"name": "intrinsic", "axes": axes}]
    datasets = multiscales["datasets"]
    # ome_zarr, which save_omezarr uses for the arrays, names its levels s0, s1, s2.
    expected_paths = ["s0", "s1", "s2"] if writer == "save_omezarr" else ["0", "1", "2"]
    assert [dataset["path"] for dataset in datasets] == expected_paths
    assert all((path / name / "zarr.json").is_file() for name in expected_paths)
    base = None
    for dataset in datasets:
        (transform,) = dataset["coordinateTransformations"]
        assert transform["input"] == {"path": dataset["path"]}
        assert transform["output"] == {"name": "intrinsic"}
        if base is None:
            assert transform["type"] == "scale"
            base = transform["scale"]
            assert base == list(VOXEL_SIZE_MM)
            continue
        assert transform["type"] == "sequence"
        scale, translation = transform["transformations"]
        assert (scale["type"], translation["type"]) == ("scale", "translation")
        # The specification, for binning: (voxel of the level - voxel of level 0) / 2.
        expected = [(v - v0) / 2 for v, v0 in zip(scale["scale"], base, strict=True)]
        np.testing.assert_allclose(translation["translation"], expected, rtol=0, atol=1e-12)
        assert "input" not in scale
        assert "output" not in translation


@pytest.mark.parametrize("writer", WRITERS)
def test_levels_line_up_in_the_coordinates_of_the_metadata(tmp_path: Path, writer: str) -> None:
    """The same blob has the same centre of mass at every level, to a tenth of a voxel of that level.

    With the voxel sizes alone the coarser levels lie a quarter of a voxel and more off.
    """
    from linumpy.io.zarr import read_omezarr_origins, read_omezarr_resolutions

    path = tmp_path / "volume.ome.zarr"
    _write_with(writer, path, _blob((48, 64, 80), (20.0, 30.0, 45.0), 5.0))

    resolutions = read_omezarr_resolutions(path)
    origins = read_omezarr_origins(path)
    centres = []
    for level, (resolution, origin) in enumerate(zip(resolutions, origins, strict=True)):
        volume = np.asarray(read_omezarr(path, level=level)[0][:], dtype=np.float64)
        total = volume.sum()
        index = [
            (volume.sum(axis=tuple(a for a in range(3) if a != axis)) * np.arange(volume.shape[axis])).sum() / total
            for axis in range(3)
        ]
        centres.append(np.asarray(index) * resolution + origin)
    assert len(centres) == 3
    for level in (1, 2):
        np.testing.assert_allclose(centres[level], centres[0], rtol=0, atol=0.1 * resolutions[level][0])
        # Without the translation the level is off by more than the tolerance.
        assert np.all(np.abs(centres[level] - np.asarray(origins[level]) - centres[0]) > 0.2 * resolutions[level][0])


def _handmade_pyramid(path: Path, form: str) -> None:
    """A two-level pyramid with the metadata written by hand in the form of one OME-Zarr version."""
    import zarr

    group = zarr.open_group(str(path), mode="w")
    group.create_array("s0", shape=(4, 8, 8), dtype="float32", chunks=(4, 8, 8))
    group.create_array("s1", shape=(2, 4, 4), dtype="float32", chunks=(2, 4, 4))
    axes = [{"name": name, "type": "space", "unit": "millimeter"} for name in "zyx"]
    fine = {"type": "scale", "scale": [0.2, 0.01, 0.01]}
    coarse = {"type": "scale", "scale": [0.4, 0.02, 0.02]}
    shift = {"type": "translation", "translation": [0.1, 0.005, 0.005]}
    if form == "0.5":
        datasets = [
            {"path": "s0", "coordinateTransformations": [fine]},
            {"path": "s1", "coordinateTransformations": [coarse, shift]},
        ]
        ome = {"version": "0.5", "multiscales": [{"axes": axes, "datasets": datasets}]}
    else:
        to_system = {"output": {"name": "physical"}}
        datasets = [
            {"path": "s0", "coordinateTransformations": [{**fine, "input": {"path": "s0"}, **to_system}]},
            {
                "path": "s1",
                "coordinateTransformations": [
                    {"type": "sequence", "input": {"path": "s1"}, **to_system, "transformations": [coarse, shift]}
                ],
            },
        ]
        ome = {
            "version": "0.6",
            "multiscales": [{"coordinateSystems": [{"name": "physical", "axes": axes}], "datasets": datasets}],
        }
    group.attrs["ome"] = ome


@pytest.mark.parametrize("form", ["0.5", "0.6"])
def test_readers_read_voxel_size_and_position_of_both_versions(tmp_path: Path, form: str) -> None:
    """0.5 lists scale and translation side by side, 0.6 in one sequence; the readers return the same for both."""
    from linumpy.io.zarr import read_omezarr_origins, read_omezarr_resolutions, resolve_omezarr_level_path

    path = tmp_path / "handmade.ome.zarr"
    _handmade_pyramid(path, form)

    volume, scale = read_omezarr(path, level=1)
    assert volume.shape == (2, 4, 4)
    assert list(scale) == [0.4, 0.02, 0.02]
    assert resolve_omezarr_level_path(path, 1) == path / "s1"
    assert read_omezarr_resolutions(path) == [[0.2, 0.01, 0.01], [0.4, 0.02, 0.02]]
    assert read_omezarr_origins(path) == [[0.0, 0.0, 0.0], [0.1, 0.005, 0.005]]


def test_a_level_added_to_a_finished_file_gets_its_translation(tmp_path: Path) -> None:
    """A level listed afterwards is described like one written with the file."""
    from linumpy.io.zarr import (
        OmeZarrWriter,
        create_omezarr_level,
        read_omezarr_origins,
        read_omezarr_resolutions,
        register_omezarr_level,
    )

    path = tmp_path / "grid.ome.zarr"
    writer = OmeZarrWriter(path, shape=(8, 16, 16), chunk_shape=(8, 8, 8))
    writer[:] = np.ones((8, 16, 16), dtype=np.float32)
    writer.finalize([0.002, 0.001, 0.001], 0)

    array, name = create_omezarr_level(path, (2, 4, 4), (2, 4, 4))
    array[:] = np.ones((2, 4, 4), dtype=np.float32)
    register_omezarr_level(path, name, [0.008, 0.004, 0.004])

    assert name == "1"
    assert read_omezarr_resolutions(path) == [[0.002, 0.001, 0.001], [0.008, 0.004, 0.004]]
    np.testing.assert_allclose(read_omezarr_origins(path), [[0.0, 0.0, 0.0], [0.003, 0.0015, 0.0015]], rtol=0, atol=1e-12)


def test_readers_accept_a_pyramid_described_at_the_top_level_and_refuse_a_plain_group(tmp_path: Path) -> None:
    """NGFF 0.4 keeps ``multiscales`` at the top of the attributes, not under ``ome``."""
    import zarr

    from linumpy.io.zarr import read_omezarr_resolutions

    path = tmp_path / "old.zarr"
    group = zarr.open_group(str(path), mode="w", zarr_format=2)
    group.create_array("0", shape=(4, 8, 8), dtype="float32", chunks=(4, 8, 8))
    group.create_array("1", shape=(2, 4, 4), dtype="float32", chunks=(2, 4, 4))
    scales = [[0.2, 0.01, 0.01], [0.4, 0.02, 0.02]]
    datasets = [{"path": str(i), "coordinateTransformations": [{"type": "scale", "scale": s}]} for i, s in enumerate(scales)]
    group.attrs["multiscales"] = [{"version": "0.4", "datasets": datasets}]
    volume, scale = read_omezarr(path, level=1)
    assert volume.shape == (2, 4, 4)
    assert list(scale) == scales[1]
    assert read_omezarr_resolutions(path) == scales

    plain = tmp_path / "plain.zarr"
    zarr.open_group(str(plain), mode="w")
    with pytest.raises(AssertionError, match="No Multiscales"):
        read_omezarr(plain)


def test_opening_a_volume_does_not_load_dask_or_ome_zarr(tmp_path: Path) -> None:
    """A script that only reads a volume starts without the libraries that only the writers need."""
    import subprocess
    import sys

    path = tmp_path / "volume.ome.zarr"
    save_omezarr(da.from_array(np.ones((4, 8, 8), dtype=np.float32)), path, (0.2, 0.01, 0.01), n_levels=0)
    code = (
        "import sys\n"
        "from linumpy.io.zarr import read_omezarr\n"
        f"volume, scale = read_omezarr({str(path)!r})\n"
        "assert volume.shape == (4, 8, 8)\n"
        "print(sorted(m for m in ('dask', 'ome_zarr', 'skimage', 'pandas', 'SimpleITK') if m in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]", result.stdout


def test_thread_settings_reach_dask_and_simpleitk_through_the_environment() -> None:
    """Both read their settings at import, so they are configured whenever a function first imports them."""
    import subprocess
    import sys

    code = (
        "import linumpy.config.threads\n"
        "import dask, dask.array\n"
        "import SimpleITK as sitk\n"
        "print(dask.config.get('scheduler'), dask.config.get('array.slicing.split_large_chunks'), "
        "sitk.ProcessObject.GetGlobalDefaultThreader())\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.split() == ["threads", "False", "Pool"], result.stdout


def _packed_pyramid(tmp_path: Path) -> tuple[Path, Path, np.ndarray]:
    """A small pyramid as a folder store and the archive packed from it."""
    from linumpy.io.zarr import AnalysisOmeZarrWriter, pack_zipstore

    folder = tmp_path / "volume.ome.zarr"
    volume = _blob((48, 64, 80), (20.0, 30.0, 45.0), 5.0)
    writer = AnalysisOmeZarrWriter(folder, volume.shape, chunk_shape=(16, 16, 16), dtype=np.float32)
    writer[:] = volume
    writer.finalize(list(VOXEL_SIZE_MM), target_resolutions_um=[10, 25, 50], make_isotropic=True, use_gpu=False)
    return folder, pack_zipstore(folder), volume


def test_packed_archive_is_a_zipstore_that_zarr_opens_at_its_root(tmp_path: Path) -> None:
    """No top folder, zarr.json first, every file once, nothing compressed; zarr reads the same voxels."""
    import zipfile

    import zarr
    import zarr.storage

    folder, archive, volume = _packed_pyramid(tmp_path)

    assert archive == tmp_path / "volume.ome.zarr.zip"
    assert folder.is_dir()
    with zipfile.ZipFile(archive) as packed:
        infos = packed.infolist()
        names = [info.filename for info in infos]
        assert names[0] == "zarr.json"
        assert len(set(names)) == len(names)
        assert not any(info.is_dir() for info in infos)
        assert all(info.compress_type == zipfile.ZIP_STORED for info in infos)
        assert packed.testzip() is None
        # The entries are the files of the folder store, byte for byte.
        files = {path.relative_to(folder).as_posix(): path for path in folder.rglob("*") if path.is_file()}
        assert set(names) == set(files)
        assert all(packed.read(name) == files[name].read_bytes() for name in names)
        # Metadata of the root and of the arrays comes before the first chunk.
        metadata = [name.endswith("zarr.json") for name in names]
        assert metadata == sorted(metadata, reverse=True)

    group = zarr.open_group(zarr.storage.ZipStore(archive, mode="r"), mode="r")
    assert sorted(group.array_keys()) == ["0", "1", "2"]
    level0 = zarr.open_array(store=zarr.storage.ZipStore(archive, mode="r"), path="0", mode="r")
    np.testing.assert_array_equal(np.asarray(level0[:]), volume)


def test_readers_read_a_packed_archive_like_its_folder(tmp_path: Path) -> None:
    from linumpy.io.zarr import read_omezarr_origins, read_omezarr_resolutions

    folder, archive, _ = _packed_pyramid(tmp_path)

    assert read_omezarr_resolutions(archive) == read_omezarr_resolutions(folder)
    assert read_omezarr_origins(archive) == read_omezarr_origins(folder)
    for level in range(3):
        from_archive, scale = read_omezarr(archive, level=level)
        from_folder, scale_folder = read_omezarr(folder, level=level)
        assert list(scale) == list(scale_folder)
        np.testing.assert_array_equal(np.asarray(from_archive[:]), np.asarray(from_folder[:]))


def test_packing_never_overwrites_and_leaves_nothing_behind_when_it_fails(tmp_path: Path) -> None:
    from linumpy.io.zarr import pack_zipstore

    folder, archive, _ = _packed_pyramid(tmp_path)
    before = archive.read_bytes()

    with pytest.raises(FileExistsError, match="not overwritten"):
        pack_zipstore(folder)
    assert archive.read_bytes() == before

    plain = tmp_path / "not_a_store"
    plain.mkdir()
    with pytest.raises(ValueError, match=r"no zarr\.json"):
        pack_zipstore(plain)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["not_a_store", "volume.ome.zarr", "volume.ome.zarr.zip"]


def test_packing_leaves_out_hidden_files_of_the_folder(tmp_path: Path) -> None:
    """A .DS_Store that a file browser put into the folder is not a key of the store."""
    import zipfile

    from linumpy.io.zarr import pack_zipstore

    folder, archive, _ = _packed_pyramid(tmp_path)
    (folder / ".DS_Store").write_bytes(b"x")
    (folder / "0" / ".DS_Store").write_bytes(b"x")
    again = pack_zipstore(folder, tmp_path / "again.ome.zarr.zip")
    with zipfile.ZipFile(again) as packed, zipfile.ZipFile(archive) as first:
        assert packed.namelist() == first.namelist()


def test_given_levels_are_stored_unchanged_with_the_translation_given_for_each(tmp_path: Path) -> None:
    """Levels on grids of their own: the translation is what the caller states, not (v - v0) / 2."""
    import json

    from linumpy.io.zarr import pack_zipstore, read_omezarr_origins, read_omezarr_resolutions, write_omezarr_levels

    rng = np.random.default_rng(0)
    levels = [rng.integers(0, 2**32 - 1, shape, dtype=np.uint32) for shape in ((40, 30, 20), (16, 12, 8), (8, 6, 4))]
    scales = [[0.01] * 3, [0.025] * 3, [0.05] * 3]
    translations = [[0.0, 0.0, 0.0], [0.015, 0.015, 0.0], [0.04, 0.04, 0.0]]
    folder = tmp_path / "labels.ome.zarr"

    write_omezarr_levels(
        folder,
        levels,
        scales,
        translations,
        chunks=(16, 16, 16),
        name="annotation",
        metadata={"levels": ["Allen 10", "Allen 25", "Allen 50"]},
        image_label={"colors": [{"label-value": 1, "rgba": [0, 0, 255, 255]}]},
        downscaling="rendered at each size",
    )

    ome = json.loads((folder / "zarr.json").read_text())["attributes"]["ome"]
    multiscales = ome["multiscales"][0]
    assert ome["version"] == "0.6"
    assert multiscales["type"] == "rendered at each size"
    assert ome["image-label"] == {"colors": [{"label-value": 1, "rgba": [0, 0, 255, 255]}]}
    assert multiscales["name"] == "annotation"
    assert multiscales["metadata"] == {"levels": ["Allen 10", "Allen 25", "Allen 50"]}
    assert [dataset["path"] for dataset in multiscales["datasets"]] == ["0", "1", "2"]
    assert multiscales["datasets"][0]["coordinateTransformations"][0]["type"] == "scale"
    assert multiscales["datasets"][2]["coordinateTransformations"][0]["transformations"][1] == {
        "type": "translation",
        "translation": [0.04, 0.04, 0.0],
    }

    archive = pack_zipstore(folder)
    assert read_omezarr_resolutions(archive) == scales
    assert read_omezarr_origins(archive) == translations
    for index, level in enumerate(levels):
        stored = read_omezarr(archive, level=index)[0]
        assert stored.dtype == np.uint32
        np.testing.assert_array_equal(np.asarray(stored[:]), level)


def test_given_levels_must_match_in_number_type_and_dimensions(tmp_path: Path) -> None:
    import json

    from linumpy.io.zarr import write_omezarr_levels

    fine, coarse = np.zeros((8, 8, 8), dtype=np.uint8), np.zeros((4, 4, 4), dtype=np.uint8)
    scales, zeros = [[0.01] * 3, [0.02] * 3], [[0.0] * 3, [0.005] * 3]

    with pytest.raises(ValueError, match="per level"):
        write_omezarr_levels(tmp_path / "a.ome.zarr", [fine, coarse], scales, zeros[:1])
    with pytest.raises(ValueError, match="one data type"):
        write_omezarr_levels(tmp_path / "a.ome.zarr", [fine, coarse.astype(np.float32)], scales, zeros)
    with pytest.raises(ValueError, match=r"\(c, z, y, x\)"):
        write_omezarr_levels(tmp_path / "a.ome.zarr", [fine, coarse[None]], scales, zeros)
    with pytest.raises(ValueError, match="three values"):
        write_omezarr_levels(tmp_path / "a.ome.zarr", [fine, coarse], [[1.0, 0.01, 0.01, 0.01], [0.02] * 3], zeros)
    assert not (tmp_path / "a.ome.zarr").exists()

    write_omezarr_levels(tmp_path / "a.ome.zarr", [fine, coarse], scales, zeros)
    stored = json.loads((tmp_path / "a.ome.zarr" / "zarr.json").read_text())["attributes"]["ome"]["multiscales"][0]
    assert "type" not in stored  # no description given, none stored
    with pytest.raises(FileExistsError):
        write_omezarr_levels(tmp_path / "a.ome.zarr", [fine, coarse], scales, zeros)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("channels", [0, 2])
def test_analysis_levels_are_at_the_stated_voxel_ratio_for_every_type_and_for_channels(
    tmp_path: Path, dtype: type, channels: int
) -> None:
    """A blob stays at its place in every level: the shape is not a whole number of chunks at 25 and 50 um."""
    from scipy.ndimage import center_of_mass

    from linumpy.io.zarr import AnalysisOmeZarrWriter, read_omezarr_origins, read_omezarr_resolutions

    centres = [(20.0, 33.0, 47.0), (30.0, 25.0, 60.0)][: max(channels, 1)]
    top = 200 if np.issubdtype(dtype, np.integer) else 1.0
    blobs = np.stack([(top * _blob((52, 70, 90), centre, 5.0)).astype(dtype) for centre in centres])
    volume = blobs if channels else blobs[0]
    folder = tmp_path / "volume.ome.zarr"
    writer = AnalysisOmeZarrWriter(folder, volume.shape, chunk_shape=(1, 16, 16, 16)[-volume.ndim :], dtype=dtype)
    writer[:] = volume
    writer.finalize(list(VOXEL_SIZE_MM), target_resolutions_um=[10, 25, 50], make_isotropic=True, use_gpu=False)

    scales, origins = read_omezarr_resolutions(folder), read_omezarr_origins(folder)
    assert scales[2] == [1.0, 0.05, 0.05, 0.05][-volume.ndim :]
    assert origins[2] == [0.0, 0.02, 0.02, 0.02][-volume.ndim :]
    for level in (1, 2):
        stored = read_omezarr(folder, level=level)[0]
        assert stored.dtype == dtype
        assert stored.shape[:-3] == volume.shape[:-3]
        data = np.asarray(stored[:], dtype=np.float64)
        for channel, centre in enumerate(centres):
            found = center_of_mass(data[channel] if channels else data)
            place_mm = [c * v + o for c, v, o in zip(found, scales[level][-3:], origins[level][-3:], strict=True)]
            expected_mm = [c * v for c, v in zip(centre, VOXEL_SIZE_MM, strict=True)]
            # Within a tenth of a coarse voxel; rounding to whole numbers costs an integer volume a little.
            assert np.abs(np.subtract(place_mm, expected_mm)).max() < 0.1 * scales[level][-1]
