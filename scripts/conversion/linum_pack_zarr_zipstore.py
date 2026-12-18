#!/usr/bin/env python3
"""Pack an OME-Zarr folder into one Zarr ZipStore archive.

The archive holds the files of the folder under their keys in the store,
stored without compression, with zarr.json of the root as its first entry and
no top folder. zarr opens it without unpacking:

    zarr.open_group(zarr.storage.ZipStore("volume.ome.zarr.zip", mode="r"), mode="r")

The folder is left as it is, and an existing archive is not overwritten.

Examples
--------
    linum-pack-zarr-zipstore volume.ome.zarr
    linum-pack-zarr-zipstore volume.ome.zarr release/B1.ome.zarr.zip
"""

# Configure thread limits before numpy/scipy imports
import linumpy.config.threads  # noqa: F401

import argparse
from pathlib import Path

from linumpy.io.zarr import pack_zipstore


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("input", type=Path, help="Path of the OME-Zarr folder (.ome.zarr)")
    p.add_argument("output", type=Path, nargs="?", help="Path of the archive [default: the folder's name with .zip added]")
    return p


def main() -> None:
    """Run function."""
    p = _build_arg_parser()
    args = p.parse_args()
    try:
        archive = pack_zipstore(args.input, args.output)
    except (FileExistsError, ValueError) as error:
        p.error(str(error))
    print(f"Packed {args.input} into {archive}")


if __name__ == "__main__":
    main()
