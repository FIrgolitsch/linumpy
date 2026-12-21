#!/usr/bin/env python3

"""Detect and fix the focal curvature in a 3D mosaic grid.

The script estimates a per-tile water-tissue interface, fits a smooth
flat-field with linum-basic to recover the systematic focal-plane curvature from
the tiles that show a surface, then applies a sub-voxel shift along Z to each
A-line. The shift is vectorised via ``take_along_axis`` with linear interpolation between the
neighbouring depth indices, so a fractional correction map is preserved
instead of being truncated to integer voxels.
"""

# Configure thread limits before numpy/scipy imports
import linumpy.config.threads  # noqa: F401

import argparse
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import torch
from linum_basic.core import BaSiC

from linumpy.geometry.interface import find_tissue_interface
from linumpy.gpu import GPU_AVAILABLE, print_gpu_info, to_cpu
from linumpy.io.zarr import read_omezarr, save_omezarr

# Weight of the curvature fit, chosen on all slabs of five brains: see docs/PIPELINE_METHODS.md, 1b.
DEFAULT_SMOOTHNESS = 3.0
# Common depth, in planes, that every tile is brought to before the fit.
FIT_DEPTH = 20.0
# A tile shows a surface when its depths stay near their median (in planes) and are not one constant.
MAX_TILE_DEVIATION = 2.5
MIN_TILE_SPREAD = 0.2
MIN_TILES = 5


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("input_zarr", type=Path, help="Path to file (.ome.zarr) containing the 3D mosaic grid.")
    p.add_argument("output_zarr", type=Path, help="Corrected 3D mosaic grid file path (.ome.zarr).")
    p.add_argument("--n_levels", type=int, default=5, help="Number of levels in pyramid representation.")
    p.add_argument(
        "--sigma_xy",
        type=float,
        default=3.0,
        help="Gaussian smoothing sigma in X and Y before interface detection [%(default)s]",
    )
    p.add_argument(
        "--sigma_z", type=float, default=2.0, help="Gaussian smoothing sigma in Z before interface detection [%(default)s]"
    )
    p.add_argument(
        "--smoothness",
        type=float,
        default=DEFAULT_SMOOTHNESS,
        help="Smoothness weight of the curvature fit (linum-basic ``l_s``). Higher = smoother [%(default)s].",
    )
    p.add_argument("--use_log", action="store_true", help="Apply log transform before gradient detection")
    p.add_argument(
        "--use_gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use GPU acceleration for the per-tile focal-plane shift if available [%(default)s].",
    )
    p.add_argument("--verbose", action="store_true", help="Print GPU information.")
    return p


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
    device = "cuda" if use_gpu and torch.cuda.is_available() else None
    # The fit multiplies one shape by a level per tile, while curvature adds the same shift at every
    # depth. With all tiles at one depth the two are the same; otherwise shallow tiles, where the
    # shift is a larger fraction of the depth, make the shape too strong.
    offset = np.median(interface_tiles, axis=(1, 2), keepdims=True)
    stack = ((interface_tiles - offset + FIT_DEPTH) / n_planes).astype(np.float32)
    model = BaSiC(stack, backend="torch" if device else "numpy", device=device)
    model.prepare()
    # prepare() sets the weight from the data only while it is unset.
    model.l_s = smoothness
    return (model.run().get_flatfield() - 1.0) * FIT_DEPTH


def _apply_subvoxel_shift(tile_xp: Any, corr_xp: Any, z_arange: Any, nz_full: int, xp: Any) -> Any:
    """Sub-voxel shift of each A-line along axis 0 with linear interpolation.

    Plane ``z`` of the result is read at depth ``z + corr``. Beyond either end of
    the window the outermost plane is repeated: a circular roll would put planes
    from the bottom of the slab above tissue that starts at the first plane.
    """
    corr_floor = xp.floor(corr_xp).astype(xp.int64)
    frac = (corr_xp - corr_floor).astype(xp.float32)
    z_idx0 = xp.clip(z_arange + corr_floor[None, :, :], 0, nz_full - 1)
    z_idx1 = xp.clip(z_arange + corr_floor[None, :, :] + 1, 0, nz_full - 1)
    v0 = xp.take_along_axis(tile_xp, z_idx0, axis=0).astype(xp.float32)
    v1 = xp.take_along_axis(tile_xp, z_idx1, axis=0).astype(xp.float32)
    return (1.0 - frac[None, :, :]) * v0 + frac[None, :, :] * v1


def main() -> None:
    """Run the focal curvature detection script."""
    parser = _build_arg_parser()
    args = parser.parse_args()

    use_gpu = args.use_gpu and GPU_AVAILABLE

    if args.verbose:
        print_gpu_info()
        print(f"Using GPU: {use_gpu}")
        if args.use_gpu and not GPU_AVAILABLE:
            print("GPU requested but not available, falling back to CPU")

    # Load ome-zarr data once and reuse the in-memory copy for both the
    # interface detection and the per-tile shift.
    vol, res = read_omezarr(args.input_zarr, level=0)
    dtype = vol.dtype
    tile_shape = vol.chunks
    vol_data = np.asarray(vol)  # (Z, Y, X)
    nz_full, ny_full, nx_full = vol_data.shape

    # find_tissue_interface expects axes (Y, X, Z).
    data_yxz = np.moveaxis(vol_data, 0, -1)
    z0 = find_tissue_interface(
        np.abs(data_yxz),
        s_xy=args.sigma_xy,
        s_z=args.sigma_z,
        use_log=args.use_log,
        use_gpu=args.use_gpu,
    )
    del data_yxz

    # Extract per-tile interface depth maps for the fit.
    n_tiles_y = ny_full // tile_shape[1]
    n_tiles_x = nx_full // tile_shape[2]
    tiles = []
    for i in range(n_tiles_y):
        for j in range(n_tiles_x):
            rmin = i * tile_shape[1]
            rmax = (i + 1) * tile_shape[1]
            cmin = j * tile_shape[2]
            cmax = (j + 1) * tile_shape[2]
            tiles.append(z0[rmin:rmax, cmin:cmax].astype(float))
    interface_tiles = np.asarray(tiles)

    usable = tiles_with_surface(interface_tiles, nz_full, margin=2 * args.sigma_z)
    print(f"Curvature fit on {int(usable.sum())} of {len(usable)} tiles that show a surface.")
    if usable.sum() >= MIN_TILES:
        # Fractional correction; kept as float for the sub-voxel shift.
        corr = fit_curvature(interface_tiles[usable], nz_full, args.smoothness, use_gpu=use_gpu)
    else:
        print("WARNING: too few tiles show a surface; the mosaic is written without a curvature correction.")
        corr = np.zeros(tile_shape[1:], dtype=np.float32)

    if use_gpu:
        import cupy as cp

        xp: Any = cp
    else:
        xp = np

    z_arange = xp.arange(nz_full, dtype=xp.int64)[:, None, None]
    corr_xp = xp.asarray(corr, dtype=xp.float32)

    # Per-tile loop bounds peak memory; the correction map is shared across
    # tile positions and broadcast against each in-memory tile.
    vol_corr = np.empty_like(vol_data)
    for i in range(n_tiles_y):
        for j in range(n_tiles_x):
            rmin = i * tile_shape[1]
            rmax = (i + 1) * tile_shape[1]
            cmin = j * tile_shape[2]
            cmax = (j + 1) * tile_shape[2]
            tile_np = vol_data[:, rmin:rmax, cmin:cmax]
            tile_xp = xp.asarray(tile_np) if use_gpu else tile_np
            tile_shifted = _apply_subvoxel_shift(tile_xp, corr_xp, z_arange, nz_full, xp)
            tile_shifted = to_cpu(tile_shifted) if use_gpu else tile_shifted
            vol_corr[:, rmin:rmax, cmin:cmax] = tile_shifted.astype(dtype, copy=False)

    # Write directly without an intermediate temp zarr store.
    dask_arr = da.from_array(vol_corr, chunks=tile_shape)
    save_omezarr(dask_arr, args.output_zarr, voxel_size=res, chunks=tile_shape, n_levels=args.n_levels)


if __name__ == "__main__":
    main()
