#!/usr/bin/env python3
"""Using xy shifts file, bring all mosaics in `in_mosaics_dir` to a common space.

Each volume is resampled to a common shape and its content is translated following the
transforms in xy shifts. All transformed mosaics are saved to `out_directory`.

Optionally accepts a slice configuration file to filter which slices to process.
When slices are skipped, their shifts are accumulated to maintain proper alignment.
"""

# Configure thread limits before numpy/scipy imports
import linumpy.config.threads  # noqa: F401
from linumpy.config.threads import configure_all_libraries

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from linumpy.cli.args import add_overwrite_arg, assert_output_exists
from linumpy.io import slice_config as slice_config_io
from linumpy.io.zarr import read_omezarr
from linumpy.metrics import collect_common_space_metrics
from linumpy.stack_alignment.common_space import PLAN_FILENAME, shift_mosaic_to_common_space, write_common_space_plan
from linumpy.stack_alignment.io import build_cumulative_shifts
from linumpy.stack_alignment.origin import TileLattice


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("in_mosaics_dir", help="Directory containing mosaics to bring to common space.")
    p.add_argument("in_shifts", help="Spreadsheet containing xy shifts (.csv).")
    p.add_argument("out_directory", help="Output directory containing the aligned mosaics.")
    p.add_argument(
        "--slice_config",
        default=None,
        help="Optional slice configuration file (.csv). Its use column filters the slices.\n"
        "A row with shift_override_from, shift_override_x_mm and shift_override_y_mm fixes\n"
        "the shift from that slice to the slice of the row: the transition takes these\n"
        "values and counts as reliable, so --refine_unreliable does not estimate it again.",
    )

    p.add_argument(
        "--excluded_slice_mode",
        choices=["keep", "local_median", "median", "zero"],
        default="keep",
        help="How to handle shifts that involve excluded slices:\n"
        "  keep: use original shifts (default)\n"
        "  local_median: replace with local median of neighbors\n"
        "  median: replace with global median of non-excluded shifts\n"
        "  zero: replace with zero",
    )
    p.add_argument(
        "--excluded_slice_window", type=int, default=2, help="Neighbor window for excluded-slice replacement [%(default)s]"
    )

    # Drift centering
    p.add_argument(
        "--no_center_drift",
        action="store_true",
        help="Do not center drift around middle slice.\n"
        "By default, drift is centered to prevent slices from moving out of volume.",
    )

    p.add_argument(
        "--refine_unreliable",
        action="store_true",
        help="For transitions flagged as unreliable (reliable=0 in the shifts CSV),\n"
        "replace the metadata-derived shift with a 2-D phase cross-correlation\n"
        "estimate computed from the stitched mosaics.  Requires scikit-image.",
    )
    p.add_argument(
        "--refine_max_discrepancy_px",
        type=float,
        default=0,
        help="When --refine_unreliable is active, reject the image-based estimate and\n"
        "keep the original motor estimate if the two differ by more than this\n"
        "many pixels (L2 norm). 0 = accept all image-based estimates (default).\n"
        "Recommended: 50. Guards against phase-correlation failures on large-\n"
        "offset or low-overlap transitions where the image estimate is wrong.",
    )
    p.add_argument(
        "--refine_min_correlation",
        type=float,
        default=0.0,
        help="Minimum normalized cross-correlation (0-1) from phase cross-correlation\n"
        "to accept an image-based refinement. 0 = accept all (default).\n"
        "Recommended: 0.15-0.3. Rejects refinements where the phase correlation\n"
        "quality is too low, indicating an unreliable shift estimate.",
    )

    p.add_argument(
        "--tile_lattice",
        default=None,
        help="Displacement model the slabs were stitched with (the JSON written by\n"
        "linum-estimate-global-transform --diagnostics_json). The stage shifts are\n"
        "then converted to pixels with that model instead of the nominal pixel\n"
        "size: the same stage and scanner move the slab origin between slices\n"
        "as move the tiles within a slab.",
    )
    p.add_argument(
        "--plan_only",
        action="store_true",
        help="Write where each mosaic sits in the common frame to\n"
        f"<out_directory>/{PLAN_FILENAME} and do not shift any mosaic.\n"
        "Apply the rows with linum-apply-common-space-shift, one mosaic at a time.",
    )

    add_overwrite_arg(p)
    return p


def load_slice_config(config_path: Path) -> set[int]:
    """Return the integer slice IDs marked ``use=true`` in ``config_path``."""
    return {int(sid) for sid in slice_config_io.filter_slices_to_use(config_path)}


def _replace_with_local_median(df: Any, idx: int, window: Any, skip_mask: Any = None) -> Any:
    """Run function."""
    pos = df.index.get_loc(idx)
    neighbor_vals_x = []
    neighbor_vals_y = []
    neighbor_vals_px_x = []
    neighbor_vals_px_y = []

    for offset in range(-window, window + 1):
        if offset == 0:
            continue
        neighbor_pos = pos + offset
        if 0 <= neighbor_pos < len(df):
            neighbor_idx = df.index[neighbor_pos]
            if skip_mask is not None and skip_mask.get(neighbor_idx, False):
                continue
            neighbor_vals_x.append(df.loc[neighbor_idx, "x_shift_mm"])
            neighbor_vals_y.append(df.loc[neighbor_idx, "y_shift_mm"])
            if "x_shift" in df.columns:
                neighbor_vals_px_x.append(df.loc[neighbor_idx, "x_shift"])
                neighbor_vals_px_y.append(df.loc[neighbor_idx, "y_shift"])

    if not neighbor_vals_x:
        return None

    result = {"x_shift_mm": float(np.median(neighbor_vals_x)), "y_shift_mm": float(np.median(neighbor_vals_y))}
    if neighbor_vals_px_x:
        result["x_shift"] = float(np.median(neighbor_vals_px_x))
        result["y_shift"] = float(np.median(neighbor_vals_px_y))
    return result


def handle_excluded_slice_shifts(shifts_df: Any, excluded_slice_ids: Any, mode: str = "keep", window: int = 2) -> Any:
    """Run function operation."""
    if not excluded_slice_ids or mode == "keep":
        return shifts_df

    df = shifts_df.copy()
    excluded_set = {int(s) for s in excluded_slice_ids}
    mask = df["fixed_id"].astype(int).isin(excluded_set) | df["moving_id"].astype(int).isin(excluded_set)
    n_pairs = int(mask.sum())
    if n_pairs == 0:
        print("No shifts involve excluded slices")
        return df

    print(f"Handling {n_pairs} shifts involving excluded slices (mode: {mode})")

    if mode == "zero":
        df.loc[mask, ["x_shift_mm", "y_shift_mm"]] = 0.0
        if "x_shift" in df.columns:
            df.loc[mask, ["x_shift", "y_shift"]] = 0.0
        return df

    non_masked = df[~mask]
    if non_masked.empty:
        print("Warning: all shifts involve excluded slices; falling back to zeros")
        df.loc[mask, ["x_shift_mm", "y_shift_mm"]] = 0.0
        if "x_shift" in df.columns:
            df.loc[mask, ["x_shift", "y_shift"]] = 0.0
        return df

    if mode == "median":
        med_x = float(non_masked["x_shift_mm"].median())
        med_y = float(non_masked["y_shift_mm"].median())
        df.loc[mask, "x_shift_mm"] = med_x
        df.loc[mask, "y_shift_mm"] = med_y
        if "x_shift" in df.columns:
            df.loc[mask, "x_shift"] = float(non_masked["x_shift"].median())
            df.loc[mask, "y_shift"] = float(non_masked["y_shift"].median())
        return df

    # local_median
    skip_mask = dict.fromkeys(df[mask].index, True)
    for idx in df[mask].index:
        replacement = _replace_with_local_median(df, idx, window, skip_mask=skip_mask)
        if replacement is None:
            df.loc[idx, "x_shift_mm"] = float(non_masked["x_shift_mm"].median())
            df.loc[idx, "y_shift_mm"] = float(non_masked["y_shift_mm"].median())
            if "x_shift" in df.columns:
                df.loc[idx, "x_shift"] = float(non_masked["x_shift"].median())
                df.loc[idx, "y_shift"] = float(non_masked["y_shift"].median())
            continue
        df.loc[idx, "x_shift_mm"] = replacement["x_shift_mm"]
        df.loc[idx, "y_shift_mm"] = replacement["y_shift_mm"]
        if "x_shift" in replacement:
            df.loc[idx, "x_shift"] = replacement["x_shift"]
            df.loc[idx, "y_shift"] = replacement["y_shift"]

    return df


def apply_shift_overrides(shifts_df: Any, overrides_df: Any) -> int:
    """Set the shift of the transitions listed in ``overrides_df``, in place.

    Overridden transitions are marked reliable. The pixel columns, when
    present, are rescaled with the pixel-per-mm ratio of the file itself.

    Returns
    -------
    int
        Number of transitions that were overridden.
    """
    wanted = {
        (int(row["fixed_id"]), int(row["moving_id"])): (float(row["x_shift_mm"]), float(row["y_shift_mm"]))
        for _, row in overrides_df.iterrows()
    }
    px_per_mm = None
    if "x_shift" in shifts_df.columns:
        nonzero = shifts_df["x_shift_mm"].abs() > 1e-9
        if nonzero.any():
            px_per_mm = float((shifts_df.loc[nonzero, "x_shift"] / shifts_df.loc[nonzero, "x_shift_mm"]).median())
    n_applied = 0
    for idx in shifts_df.index:
        key = (int(shifts_df.loc[idx, "fixed_id"]), int(shifts_df.loc[idx, "moving_id"]))
        if key not in wanted:
            continue
        x_mm, y_mm = wanted[key]
        shifts_df.loc[idx, "x_shift_mm"] = x_mm
        shifts_df.loc[idx, "y_shift_mm"] = y_mm
        if px_per_mm is not None:
            shifts_df.loc[idx, "x_shift"] = x_mm * px_per_mm
            shifts_df.loc[idx, "y_shift"] = y_mm * px_per_mm
        if "reliable" in shifts_df.columns:
            shifts_df.loc[idx, "reliable"] = 1
        n_applied += 1
    return n_applied


def compute_common_shape(mosaic_files: Any, slice_ids: Any, cumsum_shifts: Any) -> tuple[int, int, float, float]:
    """
    Compute the common shape needed to fit all aligned mosaics.

    Parameters
    ----------
    mosaic_files : dict
        Mapping from slice_id to mosaic file path
    slice_ids : list
        List of slice IDs to process
    cumsum_shifts : dict
        Mapping from slice_id to (cumulative_dx, cumulative_dy)

    Returns
    -------
    tuple
        (nx, ny, x0, y0) - shape and origin offsets
    """
    xmin, xmax, ymin, ymax = [], [], [], []

    for slice_id in slice_ids:
        img, _ = read_omezarr(mosaic_files[slice_id])
        dx, dy = cumsum_shifts[slice_id]

        # dx, dy represent WHERE the slice should be positioned
        # For numpy array (Z, H, W): shape[-2] is height (Y), shape[-1] is width (X)
        width = img.shape[-1]
        height = img.shape[-2]

        # So the slice's bounding box:
        #   X: from dx to dx + width
        #   Y: from dy to dy + height
        xmin.append(dx)
        xmax.append(dx + width)
        ymin.append(dy)
        ymax.append(dy + height)

    x0 = min(xmin)
    y0 = min(ymin)
    nx = int(np.ceil(max(xmax) - x0))
    ny = int(np.ceil(max(ymax) - y0))

    return nx, ny, x0, y0


def _estimate_shift_by_registration(fixed_path: Path, moving_path: Path) -> Any:
    """Estimate the XY shift between two 3D mosaics via 2-D phase cross-correlation.

    Computes a max-projection over the central 20 % of Z-slices for each
    mosaic, zero-pads both projections to the same shape, then calls
    ``skimage.registration.phase_cross_correlation``.

    Parameters
    ----------
    fixed_path, moving_path : path-like
        Paths to the two ``.ome.zarr`` mosaics.

    Returns
    -------
    dx_mm, dy_mm : float
        Estimated XY shift in mm (same sign convention as the shifts CSV:
        positive X means the moving mosaic is to the left of the fixed one).
    dx_px, dy_px : float
        Same shift in pixels.
    """
    from skimage.registration import phase_cross_correlation

    fixed_vol, res = read_omezarr(fixed_path)
    moving_vol, _ = read_omezarr(moving_path)

    def _proj(arr: Any) -> Any:
        # Only the central planes are read from disk.
        nz = arr.shape[0]
        z0 = max(0, nz // 2 - max(1, nz // 10))
        z1 = min(nz, nz // 2 + max(1, nz // 10))
        return np.asarray(arr[z0:z1]).max(axis=0).astype(np.float32)

    fixed_proj = _proj(fixed_vol)
    moving_proj = _proj(moving_vol)

    # Pad both to the same (max) shape so that phase_cross_correlation requirements are met
    h = max(fixed_proj.shape[0], moving_proj.shape[0])
    w = max(fixed_proj.shape[1], moving_proj.shape[1])

    def _pad(arr: Any, th: Any, tw: Any) -> Any:
        """Run function."""
        ph = th - arr.shape[0]
        pw = tw - arr.shape[1]
        return np.pad(arr, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))

    fixed_padded = _pad(fixed_proj, h, w)
    moving_padded = _pad(moving_proj, h, w)

    shift, _error, _ = phase_cross_correlation(fixed_padded, moving_padded, upsample_factor=10)

    # Compute NCC on the overlap region after applying the estimated shift.
    dy_int, dx_int = round(float(shift[0])), round(float(shift[1]))
    fy0, fy1 = max(0, dy_int), min(h, h + dy_int)
    fx0, fx1 = max(0, dx_int), min(w, w + dx_int)
    my0, my1 = max(0, -dy_int), min(h, h - dy_int)
    mx0, mx1 = max(0, -dx_int), min(w, w - dx_int)
    f_crop = fixed_padded[fy0:fy1, fx0:fx1]
    m_crop = moving_padded[my0:my1, mx0:mx1]
    ncc = float(np.corrcoef(f_crop.flat, m_crop.flat)[0, 1]) if f_crop.size > 0 else 0.0

    # phase_cross_correlation returns (row_shift, col_shift) = (dy, dx) in pixels.
    # A positive dy means the moving image is shifted downward (larger row index = larger Y).
    # A positive dx means the moving image is shifted rightward (larger col = larger X).
    # The CSV convention is shift = fixed_pos - moving_pos, so:
    #   if moving is to the right by dx_px → x_shift_mm is negative.
    # The phase_cross_correlation shift[1] already has the right sign for our convention:
    # it reports how much to translate moving to align to fixed.
    dy_px, dx_px = float(shift[0]), float(shift[1])

    res_x_mm = res[-1] if res[-1] < 1.0 else res[-1] / 1000.0
    res_y_mm = res[-2] if res[-2] < 1.0 else res[-2] / 1000.0

    dx_mm = dx_px * res_x_mm
    dy_mm = dy_px * res_y_mm

    return dx_mm, dy_mm, dx_px, dy_px, ncc


def main() -> None:
    """Run function operation."""
    configure_all_libraries()
    parser = _build_arg_parser()
    args = parser.parse_args()

    assert_output_exists(args.out_directory, parser, args)

    # Create output directory
    Path(args.out_directory).mkdir(parents=True)

    # Get all .ome.zarr files in in_mosaics_dir and build mapping
    in_mosaics_dir = Path(args.in_mosaics_dir)
    mosaics_list = sorted(in_mosaics_dir.glob("*.ome.zarr"))

    # Extract slice IDs from filenames and build slice_id -> file mapping
    pattern = r".*z(\d+).*"
    mosaic_files = {}
    for f in mosaics_list:
        match = re.match(pattern, f.name)
        if match:
            slice_id = int(match.group(1))
            mosaic_files[slice_id] = f

    if not mosaic_files:
        parser.error(f"No mosaic files found in {in_mosaics_dir}")

    # Determine which slices to process
    available_slice_ids = sorted(mosaic_files.keys())

    if args.slice_config:
        # Load slice config and filter
        config_path = Path(args.slice_config)
        if not config_path.exists():
            parser.error(f"Slice config file not found: {config_path}")

        slices_to_use = load_slice_config(config_path)
        selected_slice_ids = [s for s in available_slice_ids if s in slices_to_use]

        if not selected_slice_ids:
            parser.error("No slices selected after applying slice config filter")

        excluded = set(available_slice_ids) - set(selected_slice_ids)
        if excluded:
            print(f"Excluding slices from config: {sorted(excluded)}")
    else:
        selected_slice_ids = available_slice_ids
        excluded = set()

    print(f"Processing {len(selected_slice_ids)} slices: {selected_slice_ids}")

    # Load shifts file
    shifts_df = pd.read_csv(args.in_shifts)

    if excluded:
        shifts_df = handle_excluded_slice_shifts(
            shifts_df, excluded_slice_ids=excluded, mode=args.excluded_slice_mode, window=args.excluded_slice_window
        )

    # Shifts fixed by hand in slice_config come first: they are not estimated again.
    if args.slice_config and Path(args.slice_config).exists():
        overrides = slice_config_io.shift_overrides(Path(args.slice_config))
        if overrides:
            n_overridden = apply_shift_overrides(shifts_df, pd.DataFrame(overrides))
            print(f"Using {n_overridden} of {len(overrides)} shift overrides from {args.slice_config}")
            if n_overridden < len(overrides):
                listed = {(int(o["fixed_id"]), int(o["moving_id"])) for o in overrides}
                present = set(zip(shifts_df["fixed_id"].astype(int), shifts_df["moving_id"].astype(int), strict=True))
                parser.error(f"Shift overrides name transitions that are not in the shifts file: {sorted(listed - present)}")

    # Refine unreliable transitions with image-based registration if requested
    n_unreliable_total = 0
    n_refined_image_based = 0
    n_refined_rejected = 0
    refine_discrepancies_px: list[float] = []
    if args.refine_unreliable and "reliable" in shifts_df.columns:
        unreliable_mask = shifts_df["reliable"].astype(int) == 0
        n_unreliable = int(unreliable_mask.sum())
        n_unreliable_total = n_unreliable
        if n_unreliable > 0:
            print(f"Refining {n_unreliable} unreliable transitions via image registration...")
            for idx in shifts_df[unreliable_mask].index:
                fixed_id = int(shifts_df.loc[idx, "fixed_id"])
                moving_id = int(shifts_df.loc[idx, "moving_id"])
                if fixed_id not in mosaic_files or moving_id not in mosaic_files:
                    print(f"  Skipping z{fixed_id:02d}→z{moving_id:02d}: mosaic file(s) not found")
                    n_refined_rejected += 1
                    continue
                try:
                    dx_mm, dy_mm, dx_px, dy_px, ncc = _estimate_shift_by_registration(
                        mosaic_files[fixed_id], mosaic_files[moving_id]
                    )
                    # Check correlation quality -- reject low-quality phase correlations
                    orig_dx_mm = shifts_df.loc[idx, "x_shift_mm"]
                    orig_dy_mm = shifts_df.loc[idx, "y_shift_mm"]
                    if args.refine_min_correlation > 0 and ncc < args.refine_min_correlation:
                        print(
                            f"  z{fixed_id:02d}→z{moving_id:02d}: image estimate discarded "
                            f"(ncc={ncc:.3f} < {args.refine_min_correlation:.3f}); "
                            f"keeping motor estimate ({orig_dx_mm:.3f}, {orig_dy_mm:.3f}) mm"
                        )
                        n_refined_rejected += 1
                        continue
                    # Check discrepancy between image estimate and original motor estimate
                    if args.refine_max_discrepancy_px > 0 and "x_shift" in shifts_df.columns:
                        orig_dx_px = float(shifts_df.loc[idx, "x_shift"])
                        orig_dy_px = float(shifts_df.loc[idx, "y_shift"])
                        discrepancy_px = np.sqrt((dx_px - orig_dx_px) ** 2 + (dy_px - orig_dy_px) ** 2)
                        refine_discrepancies_px.append(float(discrepancy_px))
                        if discrepancy_px > args.refine_max_discrepancy_px:
                            print(
                                f"  z{fixed_id:02d}→z{moving_id:02d}: image estimate discarded "
                                f"(discrepancy={discrepancy_px:.1f} px > "
                                f"{args.refine_max_discrepancy_px:.0f} px threshold, ncc={ncc:.3f}); "
                                f"keeping motor estimate ({orig_dx_mm:.3f}, {orig_dy_mm:.3f}) mm"
                            )
                            n_refined_rejected += 1
                            continue
                    elif "x_shift" in shifts_df.columns:
                        orig_dx_px = float(shifts_df.loc[idx, "x_shift"])
                        orig_dy_px = float(shifts_df.loc[idx, "y_shift"])
                        refine_discrepancies_px.append(float(np.sqrt((dx_px - orig_dx_px) ** 2 + (dy_px - orig_dy_px) ** 2)))
                    print(
                        f"  z{fixed_id:02d}→z{moving_id:02d}: metadata=({orig_dx_mm:.3f}, "
                        f"{orig_dy_mm:.3f}) mm → "
                        f"registered=({dx_mm:.3f}, {dy_mm:.3f}) mm [ncc={ncc:.3f}]"
                    )
                    shifts_df.loc[idx, "x_shift_mm"] = dx_mm
                    shifts_df.loc[idx, "y_shift_mm"] = dy_mm
                    if "x_shift" in shifts_df.columns:
                        shifts_df.loc[idx, "x_shift"] = dx_px
                        shifts_df.loc[idx, "y_shift"] = dy_px
                    n_refined_image_based += 1
                except Exception as exc:
                    print(
                        f"  Warning: registration failed for z{fixed_id:02d}→z{moving_id:02d} ({exc}); keeping metadata shift"
                    )
                    n_refined_rejected += 1
        else:
            print("No unreliable transitions found in shifts file; --refine_unreliable has no effect")
    elif args.refine_unreliable:
        print(
            "Warning: --refine_unreliable requested but shifts CSV has no 'reliable' column; "
            "re-run linum_estimate_xy_shift_from_metadata.py to generate it"
        )

    # Report original cumulative drift
    orig_cumsum_x = shifts_df["x_shift_mm"].cumsum()
    orig_cumsum_y = shifts_df["y_shift_mm"].cumsum()
    print(f"Original total drift (all slices): ({orig_cumsum_x.iloc[-1]:.3f}, {orig_cumsum_y.iloc[-1]:.3f}) mm")

    # Validate that shifts file contains required slices
    shifts_slice_ids = set()
    for _, row in shifts_df.iterrows():
        shifts_slice_ids.add(int(row["fixed_id"]))
        shifts_slice_ids.add(int(row["moving_id"]))

    missing_in_shifts = set(selected_slice_ids) - shifts_slice_ids
    if missing_in_shifts:
        print(f"Warning: Slices {sorted(missing_in_shifts)} not found in shifts file, will use 0 shift")

    # Get resolution from first mosaic
    first_slice_id = selected_slice_ids[0]
    _, res = read_omezarr(mosaic_files[first_slice_id])

    # Build cumulative shifts for selected slices
    center_drift = not args.no_center_drift
    lattice = TileLattice.load(args.tile_lattice, res) if args.tile_lattice else None
    cumsum_shifts = build_cumulative_shifts(
        shifts_df,
        selected_slice_ids,
        res,
        center_drift=center_drift,
        to_pixels=lattice.displacement_px if lattice is not None else None,
    )
    n_grid_unknown = 0
    if lattice is not None:
        # The shifts follow the first tile of each slab. The slab image starts
        # where the stitcher put its canvas, which depends on the tile grid.
        for slice_id in selected_slice_ids:
            img, _ = read_omezarr(mosaic_files[slice_id])
            grid = lattice.grid_shape(img.shape)
            if grid is None:
                n_grid_unknown += 1
                print(
                    f"  Warning: slice {slice_id:02d} of shape {img.shape[-2:]} does not fit the tile lattice; "
                    "no canvas offset applied"
                )
                continue
            first_row, first_col = lattice.first_tile_px(*grid)
            dx, dy = cumsum_shifts[slice_id]
            cumsum_shifts[slice_id] = (dx - first_col, dy - first_row)
        print(
            f"Tile lattice {np.round(lattice.transform, 3).tolist()} px per tile step of "
            f"{lattice.step_mm[0]:.3f} x {lattice.step_mm[1]:.3f} mm; {n_grid_unknown} slab(s) without a matching grid"
        )

    # Compute common shape
    nx, ny, x0, y0 = compute_common_shape(mosaic_files, selected_slice_ids, cumsum_shifts)

    print(f"Common space: shape=(width={nx}, height={ny}), origin offset=({x0:.1f}, {y0:.1f}) px")

    if args.plan_only:
        plan_path = Path(args.out_directory) / PLAN_FILENAME
        write_common_space_plan(plan_path, mosaic_files, selected_slice_ids, cumsum_shifts, (x0, y0), (ny, nx))
        print(f"Common space plan written to {plan_path}")
    else:
        for slice_id in selected_slice_ids:
            mosaic_file = mosaic_files[slice_id]
            dx, dy = cumsum_shifts[slice_id]
            # x0, y0 are the minimum coordinates (possibly negative after
            # centering), so the position in the common frame is dx - x0.
            dx_shifted = dx - x0
            dy_shifted = dy - y0
            outfile = Path(args.out_directory) / Path(mosaic_file).name
            shift_mosaic_to_common_space(mosaic_file, outfile, dx_shifted, dy_shifted, (ny, nx))
            print(
                f"  Processed slice {slice_id:02d}: cumulative_shift=({dx:.1f}, {dy:.1f}) px, "
                f"applied_shift=({dx_shifted:.1f}, {dy_shifted:.1f}) px"
            )

    collect_common_space_metrics(
        output_dir=Path(args.out_directory),
        n_selected_slices=len(selected_slice_ids),
        n_excluded_slices=len(excluded),
        n_unreliable=n_unreliable_total,
        n_refined_image_based=n_refined_image_based,
        n_refined_rejected=n_refined_rejected,
        refine_discrepancies_px=refine_discrepancies_px,
        tile_lattice=lattice.transform.tolist() if lattice is not None else None,
        n_grid_unknown=n_grid_unknown if lattice is not None else None,
    )


if __name__ == "__main__":
    main()
