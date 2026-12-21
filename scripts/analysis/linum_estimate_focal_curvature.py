#!/usr/bin/env python3

"""Measure the focal curvature on one 3D mosaic grid, without correcting it.

The shapes of all slabs of an acquisition are brought to one with
``linum-pool-focal-curvature``.
"""

# Configure thread limits before numpy/scipy imports
import linumpy.config.threads  # noqa: F401

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from linumpy.geometry.focal_curvature import DEFAULT_SMOOTHNESS, measure_shape
from linumpy.gpu import GPU_AVAILABLE
from linumpy.io.zarr import read_omezarr


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("input_zarr", type=Path, help="3D mosaic grid (.ome.zarr).")
    p.add_argument("output_shape", type=Path, help="Shape of the slab (.npz).")
    p.add_argument("--sigma_xy", type=float, default=3.0, help="Smoothing in the plane before detection, px [%(default)s]")
    p.add_argument("--sigma_z", type=float, default=1.0, help="Smoothing in depth before detection, planes [%(default)s]")
    p.add_argument(
        "--smoothness", type=float, default=DEFAULT_SMOOTHNESS, help="Smoothness weight of the linum-basic fit [%(default)s]"
    )
    p.add_argument(
        "--overlap_fraction", type=float, default=0.2, help="Fraction of a tile shared with its neighbour [%(default)s]"
    )
    p.add_argument("--use_log", action="store_true", help="Work on the logarithm of the brightness")
    p.add_argument(
        "--use_gpu", action=argparse.BooleanOptionalAction, default=True, help="Use the GPU if available [%(default)s]"
    )
    return p


def main() -> None:
    """Run function."""
    args = _build_arg_parser().parse_args()
    use_gpu = args.use_gpu and GPU_AVAILABLE
    if use_gpu:
        import cupy as cp

        xp: Any = cp
    else:
        xp = np
    vol, _res = read_omezarr(args.input_zarr, level=0)
    shape, n_used, n_tiles = measure_shape(
        xp.asarray(np.asarray(vol)),
        (vol.chunks[1], vol.chunks[2]),
        sigma_xy=args.sigma_xy,
        sigma_z=args.sigma_z,
        smoothness=args.smoothness,
        overlap=args.overlap_fraction,
        use_log=args.use_log,
        use_gpu=use_gpu,
        xp=xp,
    )
    print(f"Curvature fit on {n_used} of {n_tiles} tiles that show a surface.")
    np.savez(args.output_shape, shape=shape, n_used=n_used, n_tiles=n_tiles)


if __name__ == "__main__":
    main()
