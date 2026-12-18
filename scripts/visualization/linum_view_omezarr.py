#!/usr/bin/env python3

"""View an ome-zarr file with napari."""

# Configure thread limits before numpy/scipy imports
import linumpy.config.threads  # noqa: F401

import argparse
from pathlib import Path

import dask.array as da
import napari

from linumpy.io.zarr import read_omezarr_resolutions, resolve_omezarr_level_path


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("input_zarr", type=Path, help="Full path to the OME_ZARR file.")

    return p


def main() -> None:
    """Run the OME-Zarr viewer script."""
    # Parse arguments
    p = _build_arg_parser()
    args = p.parse_args()

    # Read the levels with linumpy's own reader, which reads OME-Zarr 0.4 to 0.6.
    resolutions = read_omezarr_resolutions(args.input_zarr)
    dask_data = [da.from_zarr(str(resolve_omezarr_level_path(args.input_zarr, level))) for level in range(len(resolutions))]
    res = resolutions[0]
    imin = max(dask_data[-1].min().compute(), 0)
    imax = dask_data[-1].max().compute()

    # Prepare the viewer
    viewer = napari.Viewer()
    viewer.canvas.overlays.scale_bar.visible = True
    viewer.canvas.overlays.scale_bar.unit = "mm"
    viewer.add_image(dask_data, contrast_limits=(imin, imax), colormap="magma", scale=res)

    # Run the viewer
    napari.run()


if __name__ == "__main__":
    main()
