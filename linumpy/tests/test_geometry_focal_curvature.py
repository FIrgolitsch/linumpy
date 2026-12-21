import numpy as np
import pytest

from linumpy.geometry.focal_curvature import (
    DEFAULT_SMOOTHNESS,
    fit_curvature,
    flatten_mosaic,
    interface_in_tiles,
    measure_shape,
    pool_shapes,
    refine_on_overlaps,
    shift_a_lines,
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
    found = shift_a_lines(tile, np.full((2, 2), shift, dtype=np.float32), z, 10, np)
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


def test_pool_leaves_out_the_slabs_that_differ():
    """Three slabs of twelve show another shape, all three the same one."""
    rng = np.random.default_rng(7)
    optics, other = _bowl(tilt=3.0), _bowl(tilt=4.2)
    shapes = [optics + rng.normal(0, 0.02, optics.shape) for _ in range(9)] + [other + 0.02 * k for k in range(3)]
    pooled = pool_shapes(shapes)
    np.testing.assert_array_equal(pooled.kept, [True] * 9 + [False] * 3)
    np.testing.assert_allclose(pooled.shape, optics, atol=0.05)
    assert pooled.distance[9:].min() > 0.2


def test_pool_keeps_slabs_that_differ_by_noise_only():
    rng = np.random.default_rng(8)
    pooled = pool_shapes([_bowl() + rng.normal(0, 0.05, (48, 48)) for _ in range(20)])
    assert pooled.kept.all()


def test_pool_of_one_slab_is_its_own_shape():
    pooled = pool_shapes([_bowl() + 3.0])
    np.testing.assert_allclose(pooled.shape, _bowl(), atol=1e-5)


def _mosaic(optics: np.ndarray, n: int = 5, planes: int = 50) -> tuple[np.ndarray, int]:
    """Tiles with their face at one depth, seen through ``optics``; two columns more than whole tiles."""
    size = optics.shape[0]
    face = np.tile(20.0 + optics, (n, n))
    depth = np.arange(planes)[:, None, None] - face[None]
    mosaic = 0.1 + 1.0 / (1.0 + np.exp(-2.0 * depth))
    return np.pad(mosaic, ((0, 0), (0, 0), (0, 2))).astype(np.float32), size


def test_measured_shape_flattens_the_mosaic():
    optics = _bowl(size=30, tilt=4.0, sag=1.0)
    mosaic, size = _mosaic(optics)
    # Tiles laid side by side share no tissue, so there is no overlap to compare.
    measured = measure_shape(mosaic, (size, size), overlap=0.0)
    assert (measured.n_used, measured.n_tiles) == (25, 25)
    np.testing.assert_allclose(measured.shape, optics, atol=0.15)
    flat = flatten_mosaic(mosaic.copy(), measured.shape)
    surface = interface_in_tiles(flat, (size, size), 1.0, 1.0, use_log=False, xp=np)
    assert np.ptp(surface) < 0.4
    np.testing.assert_array_equal(flat[:, :, -2:], mosaic[:, :, -2:])


def test_slab_without_a_surface_has_no_shape():
    measured = measure_shape(np.zeros((50, 90, 90), dtype=np.float32), (30, 30))
    assert measured.n_used == 0
    assert not measured.shape.any()
