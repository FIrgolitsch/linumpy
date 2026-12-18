#!/usr/bin/env python3
"""Write ready-made pyramid levels, one NIfTI file per level, as one OME-Zarr 0.6 store.

Nothing is resampled. Every level is stored as it is in its file, with the
voxel size of its affine. The translation of a level is where the centre of
its first voxel lies against that of level 0, also from the affines, so levels
that were rendered on grids of their own (the Allen CCF sizes, for instance)
keep their true place. Give the files finest first.

A 3D file (x, y, z) becomes a (z, y, x) level; a 4D file (x, y, z, volume)
becomes (c, z, y, x). The affine of every file must be a positive diagonal:
axes right, anterior, superior and no rotation.

Examples
--------
    linum-nifti-levels-to-omezarr average.ome.zarr average_10um.nii.gz average_25um.nii.gz
    linum-nifti-levels-to-omezarr labels.ome.zarr l_10um.nii.gz l_25um.nii.gz --image_label label.json --zipstore
"""

# Configure thread limits before numpy/scipy imports
import linumpy.config.threads  # noqa: F401

import argparse
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from linumpy.io.zarr import pack_zipstore, write_omezarr_levels

TO_MILLIMETER = {"mm": 1.0, "unknown": 1.0, "micron": 1e-3, "meter": 1e3}


class NiftiLevel:
    """One NIfTI volume seen as (z, y, x) or (c, z, y, x), read one block along its first axis at a time."""

    def __init__(self, path: Path) -> None:
        # The file stays open, so that blocks read in rising order are one pass over a compressed file.
        image: Any = nib.load(path, keep_file_open=True)
        if len(image.shape) not in (3, 4):
            raise ValueError(f"{path}: expected a 3D or 4D volume, got shape {image.shape}.")
        slope, intercept = image.header.get_slope_inter()
        if slope not in (None, 1.0) or intercept not in (None, 0.0):
            raise ValueError(f"{path}: the header rescales the stored values (slope {slope}, intercept {intercept}).")
        affine = np.asarray(image.affine, dtype=float)
        step = np.diag(affine)[:3]
        if np.any(affine[:3, :3] != np.diag(step)) or np.any(step <= 0):
            raise ValueError(f"{path}: the affine is not a positive diagonal (axes right, anterior, superior).")
        unit = image.header.get_xyzt_units()[0]
        if unit not in TO_MILLIMETER:
            raise ValueError(f"{path}: unit of length {unit!r} is not one of {sorted(TO_MILLIMETER)}.")
        self._data = image.dataobj
        self.shape = tuple(int(n) for n in image.shape[::-1])
        self.dtype = image.get_data_dtype()
        # (z, y, x) in mm, rounded to the nanometre: an affine holds 32-bit values.
        self.scale = [round(float(v) * TO_MILLIMETER[unit], 6) for v in step[::-1]]
        self.origin = [round(float(v) * TO_MILLIMETER[unit], 6) for v in affine[:3, 3][::-1]]

    def __getitem__(self, block: slice) -> np.ndarray:
        """Return the block of z planes (3D) or of volumes (4D), axes reversed to (..., z, y, x)."""
        return np.asarray(self._data[..., block]).T


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("output", type=Path, help="Path of the OME-Zarr folder to write (.ome.zarr)")
    p.add_argument("levels", type=Path, nargs="+", help="One NIfTI file per level, finest first")
    p.add_argument("--name", default="/", help="Name of the image in the metadata [%(default)s]")
    p.add_argument("--metadata", type=Path, help="JSON file with a free description to store with the pyramid")
    p.add_argument("--image_label", type=Path, help="JSON file with the image-label entry of a label volume")
    p.add_argument(
        "--type",
        dest="downscaling",
        help="How the coarse levels were made, stored as the type of the pyramid\n"
        "(for instance: gaussian). Not stored when not given.",
    )
    p.add_argument("--chunk_size", type=int, default=128, help="Chunk size in voxels [%(default)s]")
    p.add_argument(
        "--zipstore",
        type=Path,
        nargs="?",
        const=True,
        help="Also pack the folder into a Zarr ZipStore archive\n[without a path: the folder's name with .zip added]",
    )
    p.add_argument("-f", "--overwrite", action="store_true", help="Replace an existing output folder")
    return p


def _json(path: Path | None) -> dict | None:
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    """Run function."""
    p = _build_arg_parser()
    args = p.parse_args()
    try:
        levels = [NiftiLevel(path) for path in args.levels]
        first = levels[0].origin
        metadata = {
            "method": "levels stored as given, one NIfTI file per level (linum-nifti-levels-to-omezarr)",
            "files": [path.name for path in args.levels],
            "nifti_origin_of_level_0_mm_zyx": first,
            **(_json(args.metadata) or {}),
        }
        write_omezarr_levels(
            args.output,
            levels,
            [level.scale for level in levels],
            [[round(o - o0, 6) for o, o0 in zip(level.origin, first, strict=True)] for level in levels],
            chunks=(args.chunk_size,) * 3,
            name=args.name,
            metadata=metadata,
            image_label=_json(args.image_label),
            downscaling=args.downscaling,
            overwrite=args.overwrite,
        )
        print(f"Wrote {len(levels)} levels to {args.output}")
        if args.zipstore:
            archive = pack_zipstore(args.output, None if args.zipstore is True else args.zipstore)
            print(f"Packed {args.output} into {archive}")
    except (FileExistsError, ValueError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
