#!/usr/bin/env python3

"""Detect and fix the focal curvature in a 3D mosaic grid.

Every A-line of a tile is shifted in depth by the shape that the optics give to a
flat surface. The shape is measured on this mosaic, or read from a file made with
``linum-pool-focal-curvature``: the optics are the same for all slabs of an
acquisition, and a slab whose tissue starts above the imaging window shows no
surface to measure it on.
"""

# Configure thread limits before numpy/scipy imports
import linumpy.config.threads  # noqa: F401

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from linumpy.geometry.focal_curvature import DEFAULT_SMOOTHNESS, flatten_mosaic, measure_shape
from linumpy.gpu import GPU_AVAILABLE, print_gpu_info, to_cpu
from linumpy.io.zarr import read_omezarr, save_omezarr


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("input_zarr", type=Path, help="Path to file (.ome.zarr) containing the 3D mosaic grid.")
    p.add_argument("output_zarr", type=Path, help="Corrected 3D mosaic grid file path (.ome.zarr).")
    p.add_argument("--shape", type=Path, help="Shape of the acquisition (.npz). Nothing is measured on this mosaic then.")
    p.add_argument("--n_levels", type=int, default=5, help="Number of levels in pyramid representation.")
    p.add_argument(
        "--sigma_xy",
        type=float,
        default=3.0,
        help="Gaussian smoothing sigma in X and Y before interface detection [%(default)s]",
    )
    p.add_argument(
        "--sigma_z", type=float, default=1.0, help="Gaussian smoothing sigma in Z before interface detection [%(default)s]"
    )
    p.add_argument(
        "--smoothness",
        type=float,
        default=DEFAULT_SMOOTHNESS,
        help="Smoothness weight of the curvature fit (linum-basic ``l_s``). Higher = smoother [%(default)s].",
    )
    p.add_argument(
        "--overlap_fraction",
        type=float,
        default=0.2,
        help="Fraction of a tile shared with its neighbour. The tilt and the bend of the curvature are\n"
        "taken from the depth steps in the overlaps [%(default)s].",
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

    vol, res = read_omezarr(args.input_zarr, level=0)
    tile_shape = vol.chunks
    vol_data = np.asarray(vol)  # (Z, Y, X)

    if use_gpu:
        import cupy as cp

        xp: Any = cp
    else:
        xp = np
    # One transfer to the device serves the interface detection and the shift.
    vol_xp = xp.asarray(vol_data)

    if args.shape is not None:
        with np.load(args.shape) as stored:
            shape = stored["shape"]
        if shape.shape != tuple(tile_shape[1:]):
            parser.error(f"the shape in {args.shape} is for tiles of {shape.shape}, the mosaic has {tuple(tile_shape[1:])}")
    else:
        shape, n_used, n_tiles = measure_shape(
            vol_xp,
            (tile_shape[1], tile_shape[2]),
            sigma_xy=args.sigma_xy,
            sigma_z=args.sigma_z,
            smoothness=args.smoothness,
            overlap=args.overlap_fraction,
            use_log=args.use_log,
            use_gpu=use_gpu,
            xp=xp,
        )
        print(f"Curvature fit on {n_used} of {n_tiles} tiles that show a surface.")
        if n_used == 0:
            print("WARNING: too few tiles show a surface; the mosaic is written without a curvature correction.")
    vol_xp = flatten_mosaic(vol_xp, shape, xp)

    save_omezarr(to_cpu(vol_xp), args.output_zarr, voxel_size=res, chunks=tile_shape, n_levels=args.n_levels)


if __name__ == "__main__":
    main()
