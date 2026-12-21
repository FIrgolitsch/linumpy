#!/usr/bin/env python3

"""Bring the focal curvature measured on the slabs of one acquisition to one shape.

The optics are the same for every slab, so the shape is the median over the
slabs. Slabs whose shape lies far from it are left out: there the tissue starts
above the imaging window and the detected surface is not the tissue surface.
"""

# Configure thread limits before numpy/scipy imports
import linumpy.config.threads  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np

from linumpy.geometry.focal_curvature import pool_shapes


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("output_shape", type=Path, help="Shape of the acquisition (.npz).")
    p.add_argument("shapes", type=Path, nargs="+", help="Shapes of the slabs, from linum-estimate-focal-curvature (.npz).")
    p.add_argument("--report", type=Path, help="Write what each slab contributed to this file (.json).")
    return p


def main() -> None:
    """Run function."""
    p = _build_arg_parser()
    args = p.parse_args()
    measured, empty = {}, []
    for path in sorted(args.shapes):
        with np.load(path) as stored:
            if int(stored["n_used"]) > 0:
                measured[path.stem] = stored["shape"]
            else:
                empty.append(path.stem)
    if not measured:
        p.error("no slab has a measured shape")
    pooled = pool_shapes(list(measured.values()))
    np.savez(args.output_shape, shape=pooled.shape)
    left_out = [name for name, kept in zip(measured, pooled.kept, strict=True) if not kept]
    print(f"Shape from {int(pooled.kept.sum())} of {len(measured) + len(empty)} slabs.")
    print(f"Left out, far from the others: {', '.join(left_out) or 'none'}.")
    if args.report is not None:
        slabs = {
            name: {"kept": bool(kept), "distance_planes": round(float(distance), 4)}
            for name, kept, distance in zip(measured, pooled.kept, pooled.distance, strict=True)
        }
        slabs |= {name: {"kept": False, "distance_planes": None} for name in empty}
        args.report.write_text(json.dumps({"n_kept": int(pooled.kept.sum()), "slabs": dict(sorted(slabs.items()))}, indent=2))


if __name__ == "__main__":
    main()
