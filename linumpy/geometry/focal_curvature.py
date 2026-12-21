"""Shape that the optics give to a flat surface inside a tile: measured, pooled over slabs, taken out.

The path length to the tissue changes across a tile, because the scan is tilted
and bent against the cut face. Every A-line is then shifted in depth by the same
amount in all tiles and all slabs of an acquisition.
"""

import logging
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from linum_basic.core import BaSiC

from linumpy.gpu import to_cpu

logger = logging.getLogger(__name__)

# Weight of the curvature fit, chosen on all slabs of five brains: see docs/PIPELINE_METHODS.md, 1b.
DEFAULT_SMOOTHNESS = 3.0
# Common depth, in planes, that every tile is brought to before the fit.
FIT_DEPTH = 20.0
# A tile shows a surface when its depths stay near their median (in planes) and are not one constant.
MAX_TILE_DEVIATION = 2.5
MIN_TILE_SPREAD = 0.2
MIN_TILES = 5
# Planes at either end of the window in which a surface does not count.
WINDOW_MARGIN = 4.0
# Comparison of two tiles in their overlap: pixels left out at the tile edges, and depth differences in planes.
EDGE_PIXELS = 2
MAX_OVERLAP_DEVIATION = 1.5
MAX_OVERLAP_OUTLIER = 5.0
MIN_PAIRS = 5
# A slab is left out of the pool when its shape lies this many robust standard deviations, and at least this
# far (rms, planes), from the median shape.
MAX_SHAPE_DEVIATIONS = 4.0
MIN_SHAPE_DISTANCE = 0.1


class SlabShape(NamedTuple):
    """Shape measured on one slab."""

    shape: np.ndarray
    n_used: int
    n_tiles: int


class PooledShape(NamedTuple):
    """Shape of an acquisition, with what each slab contributed."""

    shape: np.ndarray
    kept: np.ndarray
    distance: np.ndarray


def interface_in_tiles(
    vol_xp: Any, tile_shape: tuple[int, int], sigma_xy: float, sigma_z: float, *, use_log: bool, xp: Any
) -> np.ndarray:
    """Detect the interface of every tile, from that tile alone and to a fraction of a plane.

    The interface is where the brightness rises most steeply with depth. A tile
    is smoothed with its own edge pixels around it: across the border lies the
    next tile, whose face is at another depth there when the tiles are tilted.
    A parabola through the steepest plane and its two neighbours places the
    interface between the planes.

    Parameters
    ----------
    vol_xp : array, shape (Z, Y, X)
        Mosaic, on the device of ``xp``.
    tile_shape : tuple of int
        Size of a tile in Y and X. Rows and columns past the last whole tile are ignored.
    sigma_xy : float
        Width in pixels of the mean taken in the plane.
    sigma_z : float
        Smoothing in depth, in planes. A wide one moves the interface by an amount that
        changes across the tile, and adds curvature that is not there.
    use_log : bool
        Work on the logarithm of the brightness.
    xp : module
        ``numpy`` or ``cupy``.

    Returns
    -------
    numpy.ndarray, shape (N, H, W)
        Interface depth in planes, tiles in row order.
    """
    if xp is np:
        from scipy import ndimage as ndi
    else:
        from cupyx.scipy import ndimage as ndi

    tile_y, tile_x = tile_shape
    n_planes, n_y, n_x = vol_xp.shape[0], vol_xp.shape[1] // tile_y, vol_xp.shape[2] // tile_x
    size = max(1, round(sigma_xy))
    found = []
    for i in range(n_y):
        row = xp.abs(vol_xp[:, i * tile_y : (i + 1) * tile_y, : n_x * tile_x]).reshape(n_planes, tile_y, n_x, tile_x)
        row = row.astype(xp.float32).transpose(2, 0, 1, 3)
        if use_log:
            row = xp.where(row > 0, xp.log(xp.where(row > 0, row, 1.0)), row)
        row = ndi.uniform_filter(row, (1, 1, size, size), mode="nearest")
        rise = ndi.gaussian_filter1d(row, sigma_z, axis=1, order=1)
        steepest = rise.argmax(axis=1)
        middle = xp.clip(steepest, 1, n_planes - 2)
        before, at, after = (xp.take_along_axis(rise, (middle + k)[:, None], axis=1)[:, 0] for k in (-1, 0, 1))
        bend = before - 2.0 * at + after
        inside = (steepest == middle) & (bend < 0)
        found.append(to_cpu(steepest + xp.where(inside, 0.5 * (before - after) / xp.where(inside, bend, 1.0), 0.0)))
    return np.concatenate(found).astype(float)


def tiles_with_surface(interface_tiles: np.ndarray, n_planes: int, margin: float) -> np.ndarray:
    """Mark the tiles whose interface is a surface inside the imaged window.

    The detector returns a depth for every A-line, also where there is no
    interface: in water it is noise, and where the tissue starts above the
    window it sits on the first planes. Such tiles say nothing about the
    curvature, and in a slab where they are the majority they decide the fit.

    Parameters
    ----------
    interface_tiles : numpy.ndarray, shape (N, H, W)
        Interface depth of every tile, in planes.
    n_planes : int
        Depth of the volume in planes.
    margin : float
        Tiles with a median depth within this many planes of either end of the
        window are left out.

    Returns
    -------
    numpy.ndarray of bool, shape (N,)
        True for the tiles to fit.
    """
    median = np.median(interface_tiles, axis=(1, 2))
    deviation = np.median(np.abs(interface_tiles - median[:, None, None]), axis=(1, 2))
    inside = (median > margin) & (median < n_planes - margin)
    return inside & (deviation <= MAX_TILE_DEVIATION) & (interface_tiles.std(axis=(1, 2)) > MIN_TILE_SPREAD)


def fit_curvature(interface_tiles: np.ndarray, n_planes: int, smoothness: float, *, use_gpu: bool = False) -> np.ndarray:
    """Fit the interface shape that all tiles share.

    Parameters
    ----------
    interface_tiles : numpy.ndarray, shape (N, H, W)
        Interface depth of the tiles to fit, in planes.
    n_planes : int
        Depth of the volume in planes.
    smoothness : float
        Weight of the flat-field penalty; higher gives a smoother shape.
    use_gpu : bool
        Fit on the CUDA device when PyTorch finds one.

    Returns
    -------
    numpy.ndarray, shape (H, W)
        Shift of each A-line in planes, with mean 0.
    """
    device = None
    if use_gpu:
        import torch

        device = "cuda" if torch.cuda.is_available() else None
    # The fit multiplies one shape by a level per tile, while curvature adds the same shift at every
    # depth. With all tiles at one depth the two are the same; otherwise shallow tiles, where the
    # shift is a larger fraction of the depth, make the shape too strong.
    level = interface_tiles - np.median(interface_tiles, axis=(1, 2), keepdims=True)
    # The fit is a sum of cosines, which run flat at the edges of a tile and bend a tilted face back there.
    # The tilt is taken out first and added to the result.
    rows, columns = (np.linspace(-0.5, 0.5, size) for size in level.shape[1:])
    basis = np.column_stack([np.ones(level[0].size), np.repeat(rows, columns.size), np.tile(columns, rows.size)])
    slopes = np.linalg.lstsq(basis, np.median(level, axis=0).ravel(), rcond=None)[0]
    tilt = slopes[1] * rows[:, None] + slopes[2] * columns[None, :]
    stack = ((level - tilt + FIT_DEPTH) / n_planes).astype(np.float32)
    model = BaSiC(stack, backend="torch" if device else "numpy", device=device)
    model.prepare()
    # prepare() sets the weight from the data only while it is unset.
    model.l_s = smoothness
    return tilt + (model.run().get_flatfield() - 1.0) * FIT_DEPTH


def _overlap_error(
    tiles: np.ndarray, usable: np.ndarray, shape: np.ndarray, step: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Depth step that ``shape`` leaves between neighbouring tiles, against the place in the overlap along axis 0.

    Parameters
    ----------
    tiles : numpy.ndarray, shape (R, C, H, W)
        Interface depth of the tiles in planes; neighbours along the first axis overlap along the third.
    usable : numpy.ndarray of bool, shape (R, C)
        Tiles that show a surface.
    shape : numpy.ndarray, shape (H, W)
        Shape of the optics to test, in planes.
    step : int
        Distance between the origins of two neighbours, in pixels.

    Returns
    -------
    tuple of numpy.ndarray or None
        Rows of the first tile in the overlap, and the median step on each of them in planes.
        None when fewer than ``MIN_PAIRS`` pairs can be compared.
    """
    inside = slice(EDGE_PIXELS, -EDGE_PIXELS)
    rows = np.arange(step + EDGE_PIXELS, tiles.shape[2] - EDGE_PIXELS)
    if rows.size < 3:
        return None
    expected = (shape[rows] - shape[rows - step])[:, inside]
    found = []
    for i, j in zip(*np.nonzero(usable[:-1] & usable[1:]), strict=True):
        difference = (tiles[i, j][rows] - tiles[i + 1, j][rows - step])[:, inside] - expected
        level = np.median(difference)
        away = np.abs(difference - level)
        if np.median(away) < MAX_OVERLAP_DEVIATION:
            found.append(np.nanmean(np.where(away > MAX_OVERLAP_OUTLIER, np.nan, difference), axis=1))
    return (rows, np.nanmedian(found, axis=0)) if len(found) >= MIN_PAIRS else None


def refine_on_overlaps(tiles: np.ndarray, usable: np.ndarray, shape: np.ndarray, overlap: float) -> np.ndarray:
    """Take the tilt and the bend of the shape from the overlaps between tiles.

    The mean surface of the tiles is the shape of the optics plus the mean
    shape of the tissue, which is not flat. In an overlap two tiles see the
    same tissue, so what differs there comes from the optics alone: with tiles
    ``d`` pixels apart the depth differs by ``f(y) - f(y - d)``. Its mean gives
    the slope of ``f`` and its change across the overlap the bend.

    Parameters
    ----------
    tiles : numpy.ndarray, shape (R, C, H, W)
        Interface depth of every tile in planes, on the grid of the mosaic.
    usable : numpy.ndarray of bool, shape (R, C)
        Tiles that show a surface.
    shape : numpy.ndarray, shape (H, W)
        Shape fitted to the tiles, in planes.
    overlap : float
        Fraction of a tile shared with its neighbour. An approximate value is enough: tissue
        that does not match exactly has no preferred slope.

    Returns
    -------
    numpy.ndarray, shape (H, W)
        The shape with its tilt and bend along both axes corrected.
    """
    refined = shape.copy()
    for turned in (False, True):
        grid = tiles.transpose(1, 0, 3, 2) if turned else tiles
        size = grid.shape[2]
        step = round(size * (1.0 - overlap))
        measured = _overlap_error(grid, usable.T if turned else usable, shape.T if turned else shape, step)
        if measured is None:
            logger.warning("Too few overlaps to check the shape along the %s.", "columns" if turned else "rows")
            continue
        rows, error = measured
        place = np.arange(size) - (size - 1) / 2.0
        # For f = a y + b y^2 the step is a d + 2 b d (y - d / 2).
        change, mean = np.polyfit(rows - (size - 1) / 2.0 - step / 2.0, error, 1)
        profile = place * mean / step + place**2 * change / (2.0 * step)
        refined += profile[None, :] if turned else profile[:, None]
    return refined


def shift_a_lines(tile_xp: Any, corr_xp: Any, z_arange: Any, nz_full: int, xp: Any) -> Any:
    """Sub-voxel shift of each A-line along axis 0 with linear interpolation.

    Plane ``z`` of the result is read at depth ``z + corr``. Beyond either end of
    the window the outermost plane is repeated: a circular roll would put planes
    from the bottom of the slab above tissue that starts at the first plane.
    """
    corr_floor = xp.floor(corr_xp).astype(xp.int32)
    frac = (corr_xp - corr_floor).astype(xp.float32)
    z_idx0 = xp.clip(z_arange + corr_floor[None, :, :], 0, nz_full - 1)
    z_idx1 = xp.clip(z_arange + corr_floor[None, :, :] + 1, 0, nz_full - 1)
    v0 = xp.take_along_axis(tile_xp, z_idx0, axis=0).astype(xp.float32)
    v1 = xp.take_along_axis(tile_xp, z_idx1, axis=0).astype(xp.float32)
    return (1.0 - frac[None, :, :]) * v0 + frac[None, :, :] * v1


def measure_shape(
    vol_xp: Any,
    tile_shape: tuple[int, int],
    *,
    sigma_xy: float = 3.0,
    sigma_z: float = 1.0,
    smoothness: float = DEFAULT_SMOOTHNESS,
    overlap: float = 0.2,
    use_log: bool = False,
    use_gpu: bool = False,
    xp: Any = np,
) -> SlabShape:
    """Measure the shape of the optics on one slab.

    Parameters
    ----------
    vol_xp : array, shape (Z, Y, X)
        Mosaic, on the device of ``xp``.
    tile_shape : tuple of int
        Size of a tile in Y and X.
    sigma_xy, sigma_z : float
        Smoothing before the surface is looked for, in pixels and planes.
    smoothness : float
        Weight of the linum-basic fit.
    overlap : float
        Fraction of a tile shared with its neighbour.
    use_log : bool
        Work on the logarithm of the brightness.
    use_gpu : bool
        Fit on the GPU.
    xp : module
        ``numpy`` or ``cupy``.

    Returns
    -------
    SlabShape
        Shift of each A-line in planes, with mean 0 (all zero when fewer than ``MIN_TILES`` tiles show
        a surface), the number of tiles it was made from and the number of tiles in the mosaic.
    """
    grid = (vol_xp.shape[1] // tile_shape[0], vol_xp.shape[2] // tile_shape[1])
    tiles = interface_in_tiles(vol_xp, tile_shape, sigma_xy, sigma_z, use_log=use_log, xp=xp)
    usable = tiles_with_surface(tiles, vol_xp.shape[0], margin=WINDOW_MARGIN)
    if usable.sum() < MIN_TILES:
        return SlabShape(np.zeros(tile_shape, dtype=np.float32), 0, len(usable))
    shape = fit_curvature(tiles[usable], vol_xp.shape[0], smoothness, use_gpu=use_gpu)
    shape = refine_on_overlaps(tiles.reshape(*grid, *tile_shape), usable.reshape(grid), shape, overlap)
    return SlabShape((shape - shape.mean()).astype(np.float32), int(usable.sum()), len(usable))


def pool_shapes(shapes: Sequence[np.ndarray]) -> PooledShape:
    """Bring the shapes of the slabs of one acquisition to one.

    The optics are the same for every slab. Where the tissue starts above the
    imaging window the detected surface is not the tissue surface, and the
    shape measured on it differs from that of the other slabs by up to a plane
    across a tile. Such slabs are left out; they get the shape of the others.

    Parameters
    ----------
    shapes : sequence of numpy.ndarray, each (H, W)
        Shape measured on each slab, in planes.

    Returns
    -------
    PooledShape
        Median shape of the slabs that were kept, which slabs those are, and the rms distance of
        every slab from it in planes.
    """
    stack = np.stack([np.asarray(shape, dtype=float) - np.mean(shape) for shape in shapes])
    kept = np.ones(len(stack), dtype=bool)
    for _ in range(10):
        median = np.median(stack[kept], axis=0)
        distance = np.sqrt(((stack - median) ** 2).mean(axis=(1, 2)))
        limit = max(MAX_SHAPE_DEVIATIONS * 1.4826 * float(np.median(distance[kept])), MIN_SHAPE_DISTANCE)
        now = distance <= limit
        if np.array_equal(now, kept):
            break
        kept = now
    pooled = np.median(stack[kept], axis=0)
    return PooledShape((pooled - pooled.mean()).astype(np.float32), kept, distance)


def flatten_mosaic(vol_xp: Any, shape: np.ndarray, xp: Any = np) -> Any:
    """Take the shape out of every tile of a mosaic, in place.

    Parameters
    ----------
    vol_xp : array, shape (Z, Y, X)
        Mosaic, on the device of ``xp``. Rows and columns past the last whole tile stay as they are.
    shape : numpy.ndarray, shape (H, W)
        Shift of each A-line of a tile in planes.
    xp : module
        ``numpy`` or ``cupy``.

    Returns
    -------
    array
        ``vol_xp``.
    """
    n_planes, tile_y, tile_x = vol_xp.shape[0], *shape.shape
    n_x = vol_xp.shape[2] // tile_x
    planes = xp.arange(n_planes, dtype=xp.int32)[:, None, None]
    # The shape is the same for every tile. One row of tiles at a time bounds the memory of the shift.
    row_shape = xp.asarray(np.tile(shape, (1, n_x)), dtype=xp.float32)
    for row in range(0, vol_xp.shape[1] // tile_y * tile_y, tile_y):
        part = slice(row, row + tile_y), slice(0, n_x * tile_x)
        vol_xp[:, *part] = shift_a_lines(vol_xp[:, *part], row_shape, planes, n_planes, xp).astype(vol_xp.dtype, copy=False)
    return vol_xp
