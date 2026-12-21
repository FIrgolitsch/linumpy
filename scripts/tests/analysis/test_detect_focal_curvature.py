#!/usr/bin/env python3
import numpy as np
import pytest

from linumpy.io.test_data import get_data
from scripts.analysis.linum_detect_focal_curvature import (
    DEFAULT_SMOOTHNESS,
    _apply_subvoxel_shift,
    fit_curvature,
    interface_in_tiles,
    refine_on_overlaps,
    tiles_with_surface,
)

N_PLANES = 60


def _bowl(size: int = 48, tilt: float = 3.0, sag: float = 1.5) -> np.ndarray:
    """Tilted, bent interface in planes, with mean 0."""
    y, x = np.meshgrid(np.linspace(-0.5, 0.5, size), np.linspace(-0.5, 0.5, size), indexing="ij")
    shape = tilt * x + sag * (x**2 + y**2) * 2
    return shape - shape.mean()


def _tiles(shape: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Tiles of one shape at different depths, with the whole-plane rounding of the detector."""
    depth = rng.uniform(18, 28, size=n)[:, None, None]
    return np.ceil(depth + shape + rng.normal(0, 0.4, size=(n, *shape.shape)))


def test_fit_recovers_a_known_shape():
    shape = _bowl()
    found = fit_curvature(_tiles(shape, 60, np.random.default_rng(0)), N_PLANES, DEFAULT_SMOOTHNESS)
    assert np.sqrt(np.mean((found - shape) ** 2)) < 0.25


def test_fit_follows_a_tilt_up_to_the_tile_edges():
    shape = _bowl(tilt=6.0, sag=0.0)
    found = fit_curvature(_tiles(shape, 80, np.random.default_rng(4)), N_PLANES, DEFAULT_SMOOTHNESS)
    np.testing.assert_allclose(found[:, [0, 1, -2, -1]], shape[:, [0, 1, -2, -1]], atol=0.15)


def _tilted_tiles(size: int = 24, planes: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Two by three tiles whose faces all run from plane 20.3 to 30.3: the depth steps back at every border."""
    face = np.tile(np.linspace(20.3, 30.3, size), 3)[None, :].repeat(2 * size, axis=0)
    depth = np.arange(planes)[:, None, None] - face[None]
    return (0.1 + 1.0 / (1.0 + np.exp(-2.0 * depth))).astype(np.float32), face[:size, :size]


def test_interface_is_found_to_a_fraction_of_a_plane():
    volume, face = _tilted_tiles()
    found = interface_in_tiles(volume, face.shape, 1.0, 1.0, use_log=False, xp=np)
    np.testing.assert_allclose(found, np.broadcast_to(face, (6, *face.shape)), atol=0.1)


def test_interface_of_a_tile_does_not_depend_on_its_neighbours():
    volume, face = _tilted_tiles()
    size = face.shape[0]
    found = interface_in_tiles(volume, face.shape, 3.0, 1.0, use_log=False, xp=np)
    alone = interface_in_tiles(volume[:, :size, :size], face.shape, 3.0, 1.0, use_log=False, xp=np)
    np.testing.assert_allclose(found, np.broadcast_to(alone, found.shape), atol=1e-4)


def test_flat_interface_gets_no_correction():
    found = fit_curvature(_tiles(np.zeros((48, 48)), 60, np.random.default_rng(1)), N_PLANES, DEFAULT_SMOOTHNESS)
    assert np.abs(found).max() < 0.25


@pytest.mark.parametrize("shift", [-2.5, 0.0, 1.0, 2.5])
def test_shift_reads_each_a_line_at_its_depth_and_holds_the_ends(shift):
    depth = np.arange(10, dtype=np.float32)
    tile = np.broadcast_to(depth[:, None, None], (10, 2, 2)).copy()
    z = np.arange(10, dtype=np.int64)[:, None, None]
    found = _apply_subvoxel_shift(tile, np.full((2, 2), shift, dtype=np.float32), z, 10, np)
    np.testing.assert_allclose(found[:, 0, 0], np.clip(depth + shift, 0, 9), atol=1e-5)


def test_tiles_without_a_surface_are_left_out():
    rng = np.random.default_rng(2)
    surface = _tiles(_bowl(), 4, rng)
    water = rng.integers(0, N_PLANES, size=(4, 48, 48)).astype(float)
    constant = np.full((4, 48, 48), 20.0)
    above_window = np.clip(_tiles(_bowl(), 4, rng) - 24, 1, None)
    at_the_end = np.clip(_tiles(_bowl(), 4, rng) + 42, None, N_PLANES - 1)
    usable = tiles_with_surface(np.concatenate([surface, water, constant, above_window, at_the_end]), N_PLANES, margin=4)
    np.testing.assert_array_equal(usable, [True] * 4 + [False] * 16)


def _overlapping_tiles(optics: np.ndarray, n: int, step: int, rng: np.random.Generator) -> np.ndarray:
    """Tiles of one uneven tissue surface seen through ``optics``, with ``step`` pixels between their origins."""
    size = optics.shape[0]
    length = step * (n - 1) + size
    y, x = np.meshgrid(np.arange(length), np.arange(length), indexing="ij")
    tissue = 25 + 3.0 * np.sin(y / 23.0 + 1.0) * np.cos(x / 31.0) + 2.0 * np.sin(x / 17.0)
    cut = [[tissue[i * step :, j * step :][:size, :size] for j in range(n)] for i in range(n)]
    return np.array(cut) + optics + rng.normal(0, 0.1, size=(n, n, size, size))


@pytest.mark.parametrize("overlap", [0.2, 0.24])
def test_overlaps_correct_a_wrong_tilt_and_bend(overlap):
    """The true overlap is 0.2; a value that is a little off has to do as well."""
    size = 50
    optics = _bowl(size=size, tilt=4.0, sag=1.0)
    tiles = _overlapping_tiles(optics, 9, 40, np.random.default_rng(5))
    place = np.linspace(-0.5, 0.5, size)
    wrong = optics + 1.5 * place[:, None] - 0.8 * place[None, :] + 2.0 * place[:, None] ** 2 + 1.0 * place[None, :] ** 2

    refined = refine_on_overlaps(tiles, np.ones((9, 9), dtype=bool), wrong, overlap)

    def error(shape: np.ndarray) -> float:
        difference = shape - optics
        return float(np.sqrt(np.mean((difference - difference.mean()) ** 2)))

    assert error(wrong) > 0.45
    assert error(refined) < 0.06


def test_shape_is_kept_without_enough_overlaps():
    optics = _bowl(size=50)
    tiles = _overlapping_tiles(optics, 6, 40, np.random.default_rng(6))
    usable = np.zeros((6, 6), dtype=bool)
    usable[::2, ::2] = True
    np.testing.assert_array_equal(refine_on_overlaps(tiles, usable, optics, overlap=0.2), optics)


def test_shape_is_found_when_most_tiles_have_no_surface():
    """In a slab cut above the window most tiles say nothing; the few others hold the shape."""
    rng = np.random.default_rng(3)
    shape = _bowl()
    empty = np.clip(rng.normal(1.5, 0.5, size=(140, 48, 48)).round(), 1, None)
    tiles = np.concatenate([_tiles(shape, 40, rng), empty])
    usable = tiles_with_surface(tiles, N_PLANES, margin=4)
    found = fit_curvature(tiles[usable], N_PLANES, DEFAULT_SMOOTHNESS)
    assert np.sqrt(np.mean((found - shape) ** 2)) < 0.3


def test_help(script_runner):
    ret = script_runner.run(["linum-detect-focal-curvature", "--help"])
    assert ret.success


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
