#!/usr/bin/env python3
"""
Stack 3D slices using motor positions for XY alignment and simplified Z-matching.

This script implements motor-position-based 3D reconstruction:
1. XY ALIGNMENT: Uses shifts_xy.csv (motor positions) - precise and consistent
2. Z-MATCHING: Finds optimal overlap depth using correlation - simplified

This replaces the complex pairwise registration approach when motor positions
are reliable. The XY shifts from the microscope stage are more precise than
image-based registration for positioning.

The Z-matching finds where consecutive slices should overlap by correlating
the bottom of one slice with the top of the next.
"""

import linumpy.config.threads  # noqa: F401
from linumpy.config.threads import available_memory_bytes, configure_all_libraries, thread_budget

import argparse
import itertools
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from linumpy.cli.args import add_overwrite_arg, assert_output_exists
from linumpy.intensity.slab_harmonize import slab_depth_trends, slab_reference_gains
from linumpy.io import slice_config as slice_config_io
from linumpy.io.zarr import AnalysisOmeZarrWriter, read_omezarr
from linumpy.metrics import collect_stack_metrics
from linumpy.mosaic.stacking import (
    apply_joint_profile_gain,
    apply_local_depth_gain,
    apply_overlap_z_gain,
    apply_rigid_euler_padded,
    apply_seam_notch,
    apply_transform_to_volume,
    apply_xy_shift,
    below_own_surface,
    blend_cut_face,
    blend_overlap_z,
    crop_moving_volume,
    drop_lost_end,
    drop_overlifted,
    enforce_z_consistency,
    estimate_overlap_z_gain_fit,
    estimate_z_blend_xy_shift,
    expected_z_overlap,
    fill_joint_gaps,
    find_z_overlap,
    find_z_step_structure,
    flatten_slab_depth,
    flatten_slice_z_profile,
    inplane_output_point,
    joint_level_field,
    joint_profile_gain,
    level_joint,
    overlap_z_gain_curve,
    paste_tissue,
    registration_z_overlap,
    resolve_z_match_backend,
    restore_dropped,
    rigid_euler_pad,
    scale_slice_to_median,
    shift_alines,
    slab_depth_levels,
    slice_tissue_median,
    surface_confidence,
    tissue_surface_plane,
    write_slab_z_starts,
    zero_above_surface,
)
from linumpy.stack_alignment.io import load_shifts_csv
from linumpy.stack_alignment.motor_stack import (
    accumulate_pairwise_translations,
    clear_euler_translation,
    common_space_xy_policy,
    compute_output_shape,
    load_registration_transforms,
    outline_step_corrections,
    zero_if_over,
)
from linumpy.stack_alignment.units import center_shifts, convert_shifts_to_pixels
from linumpy.utils.progress import Counter, report
from linumpy.utils.stage_timing import add, span

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("in_slices_dir", help="Directory containing slice volumes (.ome.zarr)")
    p.add_argument("in_shifts", help="CSV file with XY shifts (shifts_xy.csv)")
    p.add_argument("out_stack", help="Output stacked volume (.ome.zarr)")

    # Registration refinements (optional)
    p.add_argument(
        "--transforms_dir",
        type=str,
        default=None,
        help="Directory containing pairwise registration outputs.\nIf provided, applies rotation/translation refinements.",
    )
    p.add_argument(
        "--rotation_only",
        action="store_true",
        help="Apply only rotation from registration transforms, ignore translation.\n"
        "Use this to prevent XY drift when motor positions are trusted.",
    )
    p.add_argument(
        "--max_rotation_deg",
        type=float,
        default=1.0,
        help="Maximum rotation to apply per slice (degrees). Larger rotations\n"
        "are clamped to prevent registration errors from causing drift. [%(default)s]",
    )
    p.add_argument(
        "--accumulate_translations",
        action="store_true",
        help="Accumulate pairwise translations cumulatively across slices.\n"
        "Each slice gets the sum of all preceding pairwise translations.\n"
        "This propagates corrections through the stack, fixing cumulative\n"
        "drift and motor position errors. Rotation stays per-slice.",
    )
    p.add_argument(
        "--max_pairwise_translation",
        type=float,
        default=0,
        help="Maximum reliable pairwise translation magnitude (pixels).\n"
        "Translations at or above this value are assumed to be registration\n"
        "failures (hitting the optimizer boundary) and excluded from\n"
        "accumulation. Set to registration_max_translation. 0 = disabled.\n"
        "[%(default)s]",
    )
    p.add_argument(
        "--max_slice_step_px",
        type=float,
        default=0,
        help="Drop a pairwise slab translation, including a manual, when its\n"
        "magnitude exceeds this (pixels). The Euler translation is cleared\n"
        "with it so the slice is not still shifted at resample time. 0 =\n"
        "disabled. This does not change the Z blend. [%(default)s]",
    )
    p.add_argument(
        "--max_outline_step_px",
        type=float,
        default=0,
        help="Cap the tissue-outline step between neighbouring slices (pixels).\n"
        "0 = disabled. Leave this off: it shrinks the brain. [%(default)s]",
    )
    p.add_argument(
        "--confidence_weight_translations",
        action="store_true",
        help="Weight each pairwise translation by its confidence score before\n"
        "accumulating. High-confidence translations contribute fully;\n"
        "low-confidence ones are attenuated proportionally.",
    )
    p.add_argument(
        "--max_cumulative_drift_px",
        type=float,
        default=0,
        help="Maximum allowed cumulative translation drift from motor baseline\n"
        "(pixels). If total accumulated drift exceeds this, it is clamped.\n"
        "0 = disabled (unlimited drift). [%(default)s]",
    )
    p.add_argument(
        "--smooth_window",
        type=int,
        default=0,
        help="Smooth per-slice rotations with a moving average of this\n"
        "window size (in slices). Reduces jitter from isolated rotation\n"
        "outliers. 0 = disabled. [%(default)s]",
    )
    p.add_argument(
        "--translation_smooth_sigma",
        type=float,
        default=0,
        help="Gaussian smoothing sigma (in slices) for accumulated pairwise\n"
        "translations. Smooths only the pairwise-accumulated component,\n"
        "preserving motor baseline positions. Applied before drift cap.\n"
        "Typical values: 5-8 slices. 0 = disabled. [%(default)s]",
    )
    p.add_argument(
        "--skip_error_transforms",
        action="store_true",
        help='Skip registration transforms flagged as overall_status="error"\n'
        "in pairwise_registration_metrics.json.  Error-status registrations\n"
        "are typically spurious (e.g. registered against an interpolated\n"
        "slice) and applying them introduces large rotation/translation\n"
        "artifacts at those slice boundaries.",
    )
    p.add_argument(
        "--skip_warning_transforms",
        action="store_true",
        help='Also skip transforms with overall_status="warning".\n'
        "Warning-status registrations hit the optimizer boundary (e.g. large\n"
        "translation clamped at max_translation_px), making their fixed_z/\n"
        "moving_z Z-offsets unreliable. Discarding them falls back to the\n"
        "default moving_z_first_index, preventing Z gaps caused by bad\n"
        "Z-overlap estimates from failed registrations.",
    )
    p.add_argument(
        "--no_xy_shift",
        action="store_true",
        help="Skip XY shifting from motor positions.\n"
        "Use when slices are already in common space (e.g., from bring_to_common_space).",
    )
    # Z-matching parameters
    p.add_argument("--slicing_interval_mm", type=float, default=0.200, help="Physical slice thickness in mm [%(default)s]")
    p.add_argument("--search_range_mm", type=float, default=0.100, help="Search range for Z-matching in mm [%(default)s]")
    p.add_argument(
        "--use_expected_overlap", action="store_true", help="Use expected overlap from slicing_interval instead of correlation"
    )
    p.add_argument(
        "--z_from_registration",
        action="store_true",
        help="Find the Z overlap by correlation, as pairwise registration does.\n"
        "Manual alignments still supply XY and rotation. Their saved Z\n"
        "overlap is not used. Omit this flag to use that saved Z.",
    )
    p.add_argument(
        "--ignore_manual_z",
        action="store_true",
        help="Do not use the Z saved in the manual alignments. Manual XY and\n"
        "rotation still apply; Z comes from --use_expected_overlap or the\n"
        "pairwise registration.",
    )
    p.add_argument(
        "--z_step_from_structure",
        action="store_true",
        help="With --use_expected_overlap, measure the depth of each joint by matching the\n"
        "outlines of structures between the two slabs and use it when the match is\n"
        "clear; keep the slicing interval otherwise. The top of a slab is not\n"
        "always one interval below the top of the slab above: the surface found by\n"
        "the interface crop moves from slab to slab, and cuts differ. A slab that\n"
        "starts above the interval gives its planes from the interval on.",
    )
    p.add_argument(
        "--z_step_search_vox",
        type=int,
        default=16,
        help="Half-width of the search of --z_step_from_structure around the slicing\ninterval, in planes. [%(default)s]",
    )
    p.add_argument(
        "--joint_level_planes",
        type=int,
        default=0,
        help="Bring the two slabs at each joint to a common brightness, measured where\n"
        "they overlap and show the same tissue: in 4-pixel cells at joints whose\n"
        "depth was measured and that are aligned within 3 pixels, over 8-pixel\n"
        "cells smoothed over 4 cells elsewhere. Each slab takes half of the\n"
        "difference; the gain is full at the joint and falls to one over this\n"
        "many planes into each slab. Needs --blend_cut_face_planes. 0 = off.\n"
        "[%(default)s]",
    )
    p.add_argument(
        "--joint_profile_lift",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="With --slab_depth_trend and --joint_level_planes: bring the slab above to the\n"
        "incoming slab over its whole depth instead of over its last planes. The\n"
        "difference at the joint is spread along the profile of the slab above itself,\n"
        "so a slab that fades from its first plane is lifted from its first plane. All\n"
        "joints are then measured in 4-pixel cells. The difference is measured before the\n"
        "lost end of the slab above is dropped. [%(default)s]",
    )
    p.add_argument(
        "--joint_profile_max_lift",
        type=float,
        default=16.0,
        help="Largest gain of --joint_profile_lift. No plane is lifted more than 1.5 times\n"
        "above the top level of its own slab: a lift repairs a fade. [%(default)s]",
    )
    p.add_argument(
        "--joint_profile_drop_lift",
        type=float,
        default=2.0,
        help="With --joint_profile_lift: a voxel of the slab above that is lifted by more\n"
        "than this, within --fill_joint_gap_planes above the surface of the incoming\n"
        "slab, is taken out and closed like a lost end. It holds little more than\n"
        "noise. A dropped voxel that nothing replaces keeps a lift of at most this.\n"
        "1 or less = keep them. [%(default)s]",
    )
    p.add_argument(
        "--surface_handover_planes",
        type=int,
        default=0,
        help="Hand each A-line over where the incoming slab comes out of its own surface:\n"
        "within this many planes of its top, the incoming slab enters the blend only\n"
        "from where it reaches the brightness of the slab above. The cut face is not\n"
        "flat, and the dim planes above the real surface draw a dark line at the\n"
        "joint. Needs --blend_cut_face_planes. 0 = off. [%(default)s]",
    )
    p.add_argument(
        "--surface_lost_level",
        type=float,
        default=0.5,
        help="For the slices flagged signal_lost=true in --slice_config: slabs that lose\n"
        "their signal below their first planes. In the overlap the slab above is kept\n"
        "wherever such a slab lies below this fraction of its brightness (fully at half\n"
        "of it), so the slab does not paste a black band over tissue the slab above\n"
        "shows. The flag is per slab on purpose: at an ordinary joint this would keep\n"
        "the slab above where the two merely disagree.\n"
        "Needs --surface_handover_planes. [%(default)s]",
    )
    p.add_argument(
        "--mask_above_surface_planes",
        type=int,
        default=0,
        help="Zero the voxels above each A-line's tissue surface within this many planes\n"
        "of the top of every incoming slab, so water above an uneven cut is not pasted\n"
        "over the slab above. 0 disables. [%(default)s]",
    )
    p.add_argument(
        "--fill_joint_gap_planes",
        type=int,
        default=0,
        help="Fill the empty runs of at most this many planes that a joint leaves along Z\n"
        "where there is tissue directly above and below, by interpolating between\n"
        "the two. Near the tissue outline the cut face is lower than the crop and\n"
        "the deep end of the slab above is empty, which notches the outline at\n"
        "every joint. 0 disables. [%(default)s]",
    )
    p.add_argument(
        "--z_overlap_min_corr",
        type=float,
        default=0.5,
        help="When using correlation-based Z-overlap (not --use_expected_overlap),\n"
        "fall back to expected overlap if the best correlation is below this\n"
        "threshold. Prevents failed tissue contact from causing wrong\n"
        "Z-positioning. 0 = always trust correlation result. [%(default)s]",
    )
    p.add_argument(
        "--moving_z_first_index",
        type=int,
        default=0,
        help="Discarded leading Z planes on each moving slab before overlap/Hann.\n"
        "Not the pairwise --moving_z_index (2-D Euler template plane).\n"
        "After crop_interface this must be 0 so the cut face is stacked.\n"
        "[%(default)s]",
    )

    # Blending
    p.add_argument(
        "--blend",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Blend overlapping regions using a cosine (Hann) ramp. When off,\n"
        "the incoming slice overwrites the overlap (no ghost mix).",
    )
    p.add_argument(
        "--blend_depth", type=int, default=None, help="Number of z-slices to blend. Auto-derived from overlap when None."
    )
    p.add_argument(
        "--blend_cut_face_planes",
        type=int,
        default=0,
        help="Cross-fade only this many planes at the incoming cut face, then\n"
        "let the incoming slab fill the rest of the overlap. The default Hann\n"
        "spans the whole overlap and keeps the previous slab down to its last\n"
        "plane; with slabs much deeper than the slicing interval that is mostly\n"
        "dim, deep data. 0 = whole-overlap Hann. [%(default)s]",
    )
    p.add_argument(
        "--blend_refinement_px",
        type=float,
        default=0,
        help="Keep-if-better XY residual on the cut-face overlap AIP\n"
        "(last planes of previous vs first of incoming, translation-only).\n"
        "Applied to the whole incoming slice when tissue NCC rises.\n"
        "Shift is clamped to this bound (pixels). 0 disables. [%(default)s]",
    )
    p.add_argument(
        "--blend_refinement_ncc_min_improve",
        type=float,
        default=1e-4,
        help="Minimum tissue-NCC gain required to accept a Z-blend XY shift.\n"
        "Rejected shifts keep the pairwise/manual overlay. [%(default)s]",
    )
    p.add_argument(
        "--blend_refinement_ncc_min_absolute",
        type=float,
        default=0.2,
        help="Reject a cut-face XY shift unless tissue NCC after the shift\n"
        "is at least this. Stops a few-pixel jog on a bad match. [%(default)s]",
    )
    p.add_argument(
        "--blend_z_refine_vox",
        type=int,
        default=0,
        help="Z-blend position search: scan N voxels below the expected overlap\n"
        "boundary (when --use_expected_overlap) for the best-correlated tissue\n"
        "plane and set the blend there. Z-spacing stays fixed at slicing_interval;\n"
        "only the blend zone moves. Useful when tissue overlap is smaller than\n"
        "the imaging depth implies (e.g. deeper cuts). 0 = disabled. [%(default)s]",
    )
    p.add_argument(
        "--overlap_z_gain",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Boost the previous slice so its Z-end overlap matches the next\n"
        "slice's top (1-D log-ratio fit on both-tissue voxels). Replaces the\n"
        "scalar median scale that dims the incoming slice. Overlap is only the\n"
        "Z extremities, not the full slab.",
    )
    p.add_argument(
        "--overlap_z_gain_threshold",
        type=float,
        default=0.01,
        help="Tissue threshold for both-slice overlap voxels when fitting\noverlap z-gain. [%(default)s]",
    )
    p.add_argument(
        "--overlap_z_gain_min_overlap",
        type=int,
        default=8,
        help="Skip overlap z-gain when the Z-end overlap is thinner than this\n"
        "(voxels). Catches interpolated/short terminal slabs. [%(default)s]",
    )
    p.add_argument(
        "--overlap_z_gain_clamp_lo",
        type=float,
        default=0.5,
        help="Lower clamp on overlap z-gain (same floor as the scalar median scale). [%(default)s]",
    )
    p.add_argument(
        "--overlap_z_gain_clamp_hi",
        type=float,
        default=2.0,
        help="Upper clamp on overlap z-gain (same cap as the scalar median scale). [%(default)s]",
    )
    p.add_argument(
        "--assemble_in_memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Assemble the stack in memory and write it once at the end, instead of\n"
        "updating it on disk slab by slab. Faster, and the same result.\n"
        "Default: in memory when the volume takes at most a quarter of the free memory.",
    )
    p.add_argument(
        "--local_depth_gain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove the depth trend inside each slice with a gain that is smooth in XY:\n"
        "the median depth profile of a slice and its neighbours, in 8-pixel cells.\n"
        "Does not move tissue and filters nothing along Z. [%(default)s]",
    )
    p.add_argument(
        "--local_depth_gain_slabs",
        type=int,
        default=3,
        help="Slices on each side that enter the median depth profile. [%(default)s]",
    )
    p.add_argument(
        "--slab_depth_trend",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Bring every slab to one level over its depth before it is joined to the stack:\n"
        "one gain per slab, measured on the tissue that neighbouring slabs share, and the\n"
        "median depth profile of a slab and its neighbours below the surface, in 8-pixel\n"
        "cells, over the whole depth of the slab (--local_depth_gain_slabs on each side).\n"
        "At a joint the slab above is then raised to the incoming slab, which is left as\n"
        "it is (--joint_level_planes). Replaces --local_depth_gain. [%(default)s]",
    )
    p.add_argument(
        "--slab_depth_trend_max_gain",
        type=float,
        default=4.0,
        help="Largest gain that removes the depth trend of a slab. Deeper than where more\n"
        "would be needed the signal of the slab counts as lost: where the slab below has\n"
        "tissue it takes over, and up to --fill_joint_gap_planes above its surface are\n"
        "closed like any gap at a joint. [%(default)s]",
    )
    p.add_argument(
        "--notch_slice_seams",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fourier-notch the brightness that repeats once per slice, in every voxel column.\n"
        "It also removes anatomy at that period and softens thin structures.\n"
        "Replaced by --local_depth_gain. [%(default)s]",
    )
    p.add_argument(
        "--flatten_z_profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Scale each slice along Z so its tissue median is flat.\n"
        "Off: the local depth gain removes the stripe without moving tissue. [%(default)s]",
    )
    p.add_argument(
        "--blend_tissue_threshold",
        type=float,
        default=0.01,
        help="Intensity at or below this is agarose/background in Z-blend.\n"
        "Tissue is not Hann-averaged with below-threshold voxels. [%(default)s]",
    )

    # Output options
    p.add_argument(
        "--pyramid_resolutions",
        type=float,
        nargs="+",
        default=[10, 25, 50, 100],
        help="Target resolutions for pyramid levels in microns",
    )
    p.add_argument("--make_isotropic", action="store_true", default=True, help="Resample to isotropic voxels")
    p.add_argument("--no_isotropic", dest="make_isotropic", action="store_false")

    # Debug
    p.add_argument("--max_slices", type=int, default=None, help="Maximum slices to process (for testing)")
    p.add_argument("--output_z_matches", type=str, default=None, help="Output CSV with Z-matching results")
    p.add_argument(
        "--output_stacking_decisions",
        type=str,
        default=None,
        help="Output CSV with per-slice stacking decisions (transform's\n"
        "status, confidence, action taken, overlap source, etc.)",
    )

    p.add_argument(
        "--confidence_high",
        type=float,
        default=0.6,
        help="Registration confidence above which the full transform is applied.\n"
        "Between confidence_low and confidence_high, rotation-only is forced\n"
        "regardless of --rotation_only. Based on registration_confidence in\n"
        "pairwise_registration_metrics.json. [%(default)s]",
    )
    p.add_argument(
        "--confidence_low",
        type=float,
        default=0.3,
        help="Registration confidence below which the transform is skipped entirely.\n"
        "Prevents bad registrations from introducing XY drift. [%(default)s]",
    )
    p.add_argument(
        "--blend_z_refine_min_confidence",
        type=float,
        default=0.5,
        help="Minimum registration confidence for blend_z_refine to run.\n"
        "Slices below this threshold skip the Z-blend position search and\n"
        "use the expected overlap directly. Higher than confidence_low to\n"
        "prevent marginal slices from snapping to wrong overlap. [%(default)s]",
    )
    p.add_argument(
        "--slice_config",
        type=str,
        default=None,
        help="Optional slice_config.csv. Slices with use=false OR auto_excluded=true\n"
        "have their transforms force-skipped (motor-only positioning). Replaces\n"
        "the legacy --force_skip_slices CSV. A value in depth_step_override sets\n"
        "the depth step into that slice by hand. A slice with same_face_as_next=true\n"
        "shows the block face of the slice after it (a second scan, no cut), so\n"
        "the step to that slice is not counted as a slicing interval. [%(default)s]",
    )
    p.add_argument(
        "--slice_config_out",
        default=None,
        help="Write --slice_config again with what the stack decided for each slice:\n"
        "depth_step_planes (planes from the cut face of the slab above to the cut face\n"
        "of this slab), depth_step_source (measured, or the slicing interval and why)\n"
        "and depth_planes_left_out (first planes of the slab that are not used).",
    )
    p.add_argument(
        "--load_min_zcorr",
        type=float,
        default=0.0,
        help="Metric-based transform gating: minimum z_correlation to load a\n"
        "transform. When > 0 (together with --load_max_rotation), the per-\n"
        "metric thresholds replace the status-based --skip_error/warning\n"
        "flags. Recovers transforms marked error purely due to large\n"
        "translation. 0 = disabled (use status-based gating). [%(default)s]",
    )
    p.add_argument(
        "--load_max_rotation",
        type=float,
        default=0.0,
        help="Metric-based transform gating: maximum rotation (degrees) to load\n"
        "a transform. Paired with --load_min_zcorr. 0 = disabled. [%(default)s]",
    )
    p.add_argument(
        "--translation_min_zcorr",
        type=float,
        default=0.2,
        help="Minimum z_correlation to use a slice's translation for accumulation.\n"
        "This is separate from --load_min_zcorr: a transform may be gated out\n"
        "(e.g. bad rotation) but its translation can still be valid for\n"
        "cumulative positioning. Set lower than load_min_zcorr to recover\n"
        "translations from partially-failed registrations. 0 = use all\n"
        "translations regardless of quality. [%(default)s]",
    )

    p.add_argument(
        "--manual_transforms_dir",
        type=str,
        default=None,
        help="Directory containing manually corrected transforms (from the\n"
        "manual alignment tool). These override automated transforms for\n"
        "matching slice IDs. Each subdirectory should contain a transform.tfm\n"
        "and pairwise_registration_metrics.json with source='manual'.\n"
        "Default: none (use only automated transforms).",
    )

    p.add_argument(
        "--use_gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use GPU acceleration for the Z-overlap NCC sweep when available [%(default)s].",
    )

    add_overwrite_arg(p)
    return p


def _outline_world_xy(
    path: Path,
    canvas: tuple[float, float],
    pad: tuple[int, int],
    tfm_tuple: tuple | None,
    is_manual: bool,
) -> tuple[float, float] | None:
    """Tissue centroid in canvas coordinates, after the Euler the stack will apply."""
    coarse, _res_c = read_omezarr(path, level=2)
    arr = np.asarray(coarse[:])
    if arr.ndim != 3 or arr.shape[0] == 0:
        return None
    aip = arr.mean(axis=0)
    tissue = aip > 0.05
    if int(np.sum(tissue)) < 30:
        return None
    rows, cols = np.nonzero(tissue)
    full, _res_0 = read_omezarr(path, level=0)
    scale_x = float(full.shape[2]) / float(arr.shape[2])
    scale_y = float(full.shape[1]) / float(arr.shape[1])
    cx = float(cols.mean()) * scale_x
    cy = float(rows.mean()) * scale_y
    if tfm_tuple is not None and tfm_tuple[0] is not None:
        ox, oy = inplane_output_point(cx, cy, tfm_tuple[0], apply_translation=is_manual)
    else:
        ox, oy = cx, cy
    dx, dy = canvas
    pad_x, pad_y = pad
    return dx + pad_x + ox, dy + pad_y + oy


def main() -> None:
    """Run function."""
    configure_all_libraries()
    p = _build_arg_parser()
    args = p.parse_args()

    slices_dir = Path(args.in_slices_dir)
    output_path = Path(args.out_stack)

    assert_output_exists(output_path, p, args)

    # Find slice files
    slice_files_list = sorted(slices_dir.glob("*.ome.zarr"))
    if not slice_files_list:
        p.error(f"No .ome.zarr files found in {slices_dir}")

    # Extract slice IDs
    pattern = re.compile(r"slice_z(\d+)")
    slice_files = {}
    for f in slice_files_list:
        match = pattern.search(f.name)
        if match:
            slice_id = int(match.group(1))
            slice_files[slice_id] = f

    if not slice_files:
        p.error(f"No files matched slice pattern in {slices_dir}")

    available_ids = sorted(slice_files.keys())
    if args.max_slices:
        available_ids = available_ids[: args.max_slices]
        slice_files = {k: slice_files[k] for k in available_ids}

    logger.info("Found %s slices: %s to %s", len(slice_files), available_ids[0], available_ids[-1])

    # Load shifts
    logger.info("Loading shifts from %s", args.in_shifts)
    cumsum_mm, _all_shift_ids = load_shifts_csv(args.in_shifts)

    # Get resolution from first slice
    # NOTE: read_omezarr returns resolution in MILLIMETERS (OME-NGFF standard)
    first_id = available_ids[0]
    first_vol, first_res = read_omezarr(slice_files[first_id], level=0)
    with span("stack_reads", device="cpu"):
        first_vol = np.array(first_vol[:])

    # Resolution in mm (from OME-NGFF metadata)
    res_z_mm = first_res[0] if len(first_res) >= 1 else 0.010  # default 10 µm
    res_y_mm = first_res[1] if len(first_res) >= 2 else first_res[0]
    res_x_mm = first_res[2] if len(first_res) >= 3 else first_res[0]

    logger.info("Resolution: Z=%.2f µm, Y=%.2f µm, X=%.2f µm", res_z_mm * 1000, res_y_mm * 1000, res_x_mm * 1000)

    # Handle XY shifts
    if args.no_xy_shift:
        # Slices are already in common space, no XY shifting needed
        logger.info("Skipping XY shifts (--no_xy_shift specified, slices already in common space)")
        cumsum_px = dict.fromkeys(available_ids, (0.0, 0.0))
        out_ny, out_nx = first_vol.shape[1], first_vol.shape[2]
        x0, y0 = 0, 0
    else:
        # Fill in missing per-slice shifts with (0, 0) before mm->px conversion
        cumsum_mm_filled = {}
        for slice_id in available_ids:
            if slice_id in cumsum_mm:
                cumsum_mm_filled[slice_id] = cumsum_mm[slice_id]
            else:
                logger.warning("No shift for slice %s, using (0, 0)", slice_id)
                cumsum_mm_filled[slice_id] = (0.0, 0.0)

        # Convert shifts (in mm) to pixels using resolution in microns
        cumsum_px = convert_shifts_to_pixels(cumsum_mm_filled, (res_x_mm * 1000.0, res_y_mm * 1000.0))

        # Center shifts
        cumsum_px = center_shifts(cumsum_px, available_ids)

        # Compute output XY shape
        out_ny, out_nx, x0, y0 = compute_output_shape(slice_files, cumsum_px, first_vol.shape)

        # Adjust shifts by origin
        cumsum_px = {k: (dx - x0, dy - y0) for k, (dx, dy) in cumsum_px.items()}

    logger.info("Output XY shape: %s x %s", out_ny, out_nx)

    # Load registration transforms if provided
    registration_transforms = {}
    all_pairwise_translations = {}
    transform_sources: dict[int, str | None] = {}
    if args.transforms_dir:
        transforms_dir = Path(args.transforms_dir)
        if transforms_dir.exists():
            logger.info("Loading registration transforms from %s", transforms_dir)
            registration_transforms, all_pairwise_translations, transform_sources = load_registration_transforms(
                transforms_dir,
                available_ids,
                skip_error_status=args.skip_error_transforms,
                skip_warning_status=args.skip_warning_transforms,
                load_min_zcorr=args.load_min_zcorr,
                load_max_rotation=args.load_max_rotation,
            )
            n_expected = len(available_ids) - 1  # First slice has no transform
            n_loaded = sum(1 for v in registration_transforms.values() if v is not None)
            n_missing = n_expected - n_loaded
            logger.info("Loaded %s/%s transforms for refinement", n_loaded, n_expected)
            if n_missing > 0:
                logger.warning("Missing transforms for %s slices (will use motor-only positioning)", n_missing)

            if args.slice_config:
                slice_config_path = Path(args.slice_config)
                if slice_config_path.exists():
                    force_skip_ids = {int(sid) for sid in slice_config_io.force_skip_slices(slice_config_path)}
                    n_forced = 0
                    for sid in force_skip_ids:
                        if sid in registration_transforms and registration_transforms[sid] is not None:
                            registration_transforms[sid] = None
                            n_forced += 1
                        all_pairwise_translations.pop(sid, None)
                    if force_skip_ids:
                        logger.info(
                            "Force-skipped %s transforms from slice_config (%s slice(s) use=false or auto_excluded=true)",
                            n_forced,
                            len(force_skip_ids),
                        )
        else:
            logger.warning("Transforms directory not found: %s", transforms_dir)

    # Merge manual transforms (override automated ones for matching slice IDs)
    manual_override_ids: set[int] = set()
    if args.manual_transforms_dir:
        manual_dir = Path(args.manual_transforms_dir)
        if manual_dir.exists():
            logger.info("Loading manual transforms from %s", manual_dir)
            manual_transforms, manual_pairwise_translations, manual_sources = load_registration_transforms(
                manual_dir,
                available_ids,
                skip_error_status=False,
                skip_warning_status=False,
                load_min_zcorr=0.0,
                load_max_rotation=0.0,
            )
            n_manual = 0
            for sid, tfm in manual_transforms.items():
                if tfm is None:
                    continue
                # Refined outputs already carry source manual / manual_refined.
                # Do not replace those with the raw manual. Fill gaps (z51)
                # and override automated pairs.
                if transform_sources.get(sid) in ("manual", "manual_refined"):
                    continue
                registration_transforms[sid] = tfm
                transform_sources[sid] = manual_sources.get(sid) or "manual"
                manual_override_ids.add(sid)
                n_manual += 1
                logger.info("  Manual override: slice z%d", sid)
            for sid, manual_translation in manual_pairwise_translations.items():
                if sid in manual_override_ids:
                    all_pairwise_translations[sid] = manual_translation
            if n_manual > 0:
                logger.info("Applied %s manual transform overrides", n_manual)
        else:
            logger.warning("Manual transforms directory not found: %s", manual_dir)

    manual_slice_ids = {sid for sid, src in transform_sources.items() if src in ("manual", "manual_refined")}

    # A step this large is a translation gap (z42→z43 is ~160 px). It is not
    # applied to the slab. Smaller steps stay; the Z blend does not use this.
    if args.max_slice_step_px > 0:
        n_dropped = 0
        for sid, (tx, ty, zcorr) in list(all_pairwise_translations.items()):
            kept_tx, kept_ty = zero_if_over(tx, ty, args.max_slice_step_px)
            if (kept_tx, kept_ty) == (float(tx), float(ty)):
                continue
            logger.warning(
                "Slice %s: not applying slab translation tx=%.1f ty=%.1f (mag %.1f > %.1f px)",
                sid,
                tx,
                ty,
                float(np.hypot(tx, ty)),
                args.max_slice_step_px,
            )
            all_pairwise_translations[sid] = (kept_tx, kept_ty, zcorr)
            tfm_tuple = registration_transforms.get(sid)
            if tfm_tuple is not None:
                clear_euler_translation(tfm_tuple[0])
            n_dropped += 1
        if n_dropped:
            logger.info("Dropped %s slab translations over %.1f px", n_dropped, args.max_slice_step_px)

    # Accumulate translations cumulatively if requested
    # Translations are moved from the transforms into cumsum_px so that:
    # 1. The output canvas is sized to accommodate the cumulative shifts
    # 2. Transforms only apply rotation (no content lost at slice edges)
    accumulate_xy, apply_pairwise_rigid, default_rotation_only = common_space_xy_policy(
        args.no_xy_shift, args.accumulate_translations, args.rotation_only
    )
    if accumulate_xy and (registration_transforms or all_pairwise_translations):
        # Save motor baseline for targeted smoothing later
        motor_baseline = {sid: cumsum_px[sid] for sid in cumsum_px}

        accumulated_offsets = accumulate_pairwise_translations(
            available_ids,
            registration_transforms,
            all_pairwise_translations,
            confidence_weight_translations=args.confidence_weight_translations,
            max_pairwise_translation=args.max_pairwise_translation,
            translation_smooth_sigma=args.translation_smooth_sigma,
            max_cumulative_drift_px=args.max_cumulative_drift_px,
            translation_min_zcorr=args.translation_min_zcorr,
            keep_gap_slice_ids=manual_slice_ids,
        )

        # Apply accumulated (and optionally smoothed/capped) offsets to cumsum_px.
        # Sign is negated because SimpleITK tx=+N shifts content LEFT but
        # cumsum_px dx=+N places content RIGHT.
        for sid in sorted(accumulated_offsets.keys()):
            ox, oy = accumulated_offsets[sid]
            base_dx, base_dy = motor_baseline[sid]
            cumsum_px[sid] = (base_dx - ox, base_dy - oy)

        # A manual Euler is resampled whole (center, angle, translation).
        # Take this slice's own translation back off the canvas so it is not
        # applied twice; the canvas keeps the running sum through the
        # previous slice, which is what lands this slice on that neighbour.
        if args.translation_smooth_sigma <= 0:
            for sid in manual_slice_ids:
                if sid not in all_pairwise_translations or sid not in cumsum_px:
                    continue
                own_tx, own_ty, _zcorr = all_pairwise_translations[sid]
                dx, dy = cumsum_px[sid]
                cumsum_px[sid] = (dx + own_tx, dy + own_ty)

        # Center accumulated offsets around the middle slice to prevent
        # asymmetric drift expanding the canvas in one direction.
        middle_id = available_ids[len(available_ids) // 2]
        center_dx, center_dy = cumsum_px[middle_id]
        cumsum_px = center_shifts(cumsum_px, available_ids)
        logger.info(
            "Centered accumulated translations around slice %s (offset: dx=%.1f, dy=%.1f)",
            middle_id,
            center_dx,
            center_dy,
        )

        # Recompute output XY shape to fit the shifted slices
        out_ny, out_nx, x0, y0 = compute_output_shape(slice_files, cumsum_px, first_vol.shape)
        cumsum_px = {k: (dx - x0, dy - y0) for k, (dx, dy) in cumsum_px.items()}
        logger.info("Adjusted output XY shape for accumulated translations: %s x %s", out_ny, out_nx)

    # Smooth per-slice rotations to reduce jitter from isolated correction outliers.
    # Rotations are applied independently per slice, so alternating ±1-2° corrections
    # (or a single large outlier like z27 at -2.1° surrounded by ~0° slices) create
    # visible notching at tissue boundaries throughout the whole volume.
    # This runs regardless of accumulate_translations.
    smoothed_rotations = {}
    if args.smooth_window > 0 and registration_transforms:
        ids_with_tfm = [
            sid
            for sid in available_ids
            if sid in registration_transforms and registration_transforms[sid] is not None and sid not in manual_slice_ids
        ]
        if ids_with_tfm:
            angle_ids = sorted(ids_with_tfm)
            raw_angles = []
            for sid in angle_ids:
                tfm_tuple = registration_transforms[sid]
                tfm, _, _, _ = tfm_tuple
                params = list(tfm.GetParameters())
                a = params[2] if len(params) > 2 else 0.0
                # Clamp before smoothing (same cap as apply_2d_transform)
                if args.max_rotation_deg > 0:
                    max_rad = np.radians(args.max_rotation_deg)
                    a = float(np.clip(a, -max_rad, max_rad))
                raw_angles.append(a)
            raw_angles = np.array(raw_angles)
            # Clamp window to data length: np.convolve mode='same' returns
            # max(M, N) elements, so a kernel larger than the data produces
            # smooth_angles longer than raw_angles and the subtraction fails.
            w = min(args.smooth_window, len(raw_angles))
            if w < 2:
                smooth_angles = raw_angles.copy()
            else:
                kernel = np.ones(w) / w
                smooth_angles = np.convolve(raw_angles, kernel, mode="same")
                half_w = w // 2
                smooth_angles[:half_w] = raw_angles[:half_w]
                smooth_angles[-half_w:] = raw_angles[-half_w:]
            max_rot_corr = float(np.max(np.abs(smooth_angles - raw_angles)))
            logger.info("Smoothed rotations with window=%s (max correction: %.3f°)", w, np.degrees(max_rot_corr))
            for j, sid in enumerate(angle_ids):
                smoothed_rotations[sid] = float(smooth_angles[j])

    # First pass: find Z overlaps (use registration z-offsets if available)
    logger.info("Finding Z-overlaps between consecutive slices...")
    z_matches = []
    total_z = first_vol.shape[0]

    # Cache volume shapes to avoid re-reading during smoothing
    volume_shapes = {first_id: first_vol.shape}

    z_match_calls = 0

    # Slices that show the same block face as the slice after them: the step
    # between the two numbers is not a slicing interval.
    same_face_ids: set[str] = set()
    if args.slice_config and Path(args.slice_config).exists():
        same_face_ids = slice_config_io.same_face_slices(Path(args.slice_config))
        if same_face_ids:
            logger.info("slice_config: no cut between these slices and the next one: %s", sorted(same_face_ids))

    # Joints whose depth step is set by hand (depth_step_override), by the slice below the joint.
    depth_step_overrides: dict[int, int] = {}
    if args.slice_config and Path(args.slice_config).exists():
        depth_step_overrides = {
            int(sid): step for sid, step in slice_config_io.depth_step_overrides(Path(args.slice_config)).items()
        }
        if depth_step_overrides:
            logger.info("slice_config: depth step set by hand (slice: planes): %s", depth_step_overrides)

    measured_z_steps: dict = {}
    # What was decided for the depth of each slab, for --slice_config_out.
    depth_trace: dict = {}
    # What the depth match found at each joint, measured or not, for the stacking decisions table.
    z_step_details: dict = {}
    # Joints whose two slabs are known to show the same tissue pixel for pixel:
    # the depth was measured and the match found them within a few pixels in XY.
    aligned_joints: set = set()

    def _load_slab(slice_id: int) -> np.ndarray:
        vol, _ = read_omezarr(slice_files[slice_id], level=0)
        with span("stack_reads", device="cpu"):
            vol = np.array(vol[:])
        return vol

    # A pair of neighbouring slabs is matched on its own, so pairs run side by
    # side. Only the expected-overlap path does: the correlation search can
    # run on the GPU and stays one pair at a time.
    match_workers = thread_budget(4) if (args.use_expected_overlap and not args.z_from_registration) else 1
    structure_workers = min(8, max(1, thread_budget() // match_workers))

    def _match_pair(prev_id: int, prev_vol: np.ndarray, slice_id: int, vol: np.ndarray) -> dict:
        """Z overlap of one pair of neighbouring slabs."""
        # Counted only on the paths that run one pair at a time.
        nonlocal z_match_calls
        # Check if we have registration-derived Z-indices
        fixed_z = None
        moving_z = None
        # Tracks whether the correlation-based Z-overlap was overridden by the
        # min_corr fallback (only relevant in the correlation branch below).
        correlation_fallback_used = False
        if slice_id in registration_transforms and registration_transforms[slice_id] is not None:
            _, fixed_z, moving_z, _ = registration_transforms[slice_id]

        if args.z_from_registration:
            # XY stays on the manual Euler. Z is the correlation search,
            # not the overlap chosen in the manual tool and not the
            # slicing-interval guess. Do not crop the incoming cut face.
            res_z_um = res_z_mm * 1000
            with span("stack_z_match", device=resolve_z_match_backend(args.use_gpu), function="find_z_overlap"):
                overlap, corr = find_z_overlap(
                    prev_vol, vol, args.slicing_interval_mm, args.search_range_mm, res_z_um, use_gpu=args.use_gpu
                )
            z_match_calls += 1
            moving_z = 0
            if args.z_overlap_min_corr > 0 and corr < args.z_overlap_min_corr:
                interval_voxels = int(args.slicing_interval_mm / res_z_mm)
                id_step = slice_config_io.cuts_between(prev_id, slice_id, same_face_ids)
                fallback_overlap = expected_z_overlap(prev_vol.shape[0], 0, interval_voxels, id_step)
                logger.warning(
                    "Slice %s: registration Z correlation %.3f < %.2f, using expected overlap %s (was %s)",
                    slice_id,
                    corr,
                    args.z_overlap_min_corr,
                    fallback_overlap,
                    overlap,
                )
                overlap = fallback_overlap
                correlation_fallback_used = True
            blend_overlap = max(0, overlap)
            logger.info("Slice %s: registration Z overlap=%s voxels (corr=%.3f)", slice_id, overlap, corr)
        elif slice_id in manual_slice_ids and fixed_z is not None and not args.ignore_manual_z:
            # --z_from_registration is off, so the Z saved in the manual tool is used.
            prev_nz = prev_vol.shape[0]
            overlap = max(0, prev_nz - int(fixed_z))
            blend_overlap = overlap
            corr = 1.0
            logger.info(
                "Slice %s: manual Z overlap=%s voxels (fixed_z=%s, moving_z=%s)",
                slice_id,
                overlap,
                fixed_z,
                moving_z,
            )
        elif args.use_expected_overlap:
            # Expected overlap from known slicing interval and volume depth.
            # ALWAYS use the stacking crop (moving_z_first_index), NOT the
            # pairwise template stored in offsets.txt (moving_z_index). That
            # index only selects a 2-D Euler plane; using it as a crop throws
            # away the incoming cut face and shortens Hann by the same amount.
            moving_z = args.moving_z_first_index
            interval_voxels = int(args.slicing_interval_mm / res_z_mm)
            id_step = slice_config_io.cuts_between(prev_id, slice_id, same_face_ids)
            overlap = expected_z_overlap(prev_vol.shape[0], moving_z or 0, interval_voxels, id_step)
            corr = 0.0
            forced_step = depth_step_overrides.get(slice_id)
            if forced_step is not None:
                # Set by hand: no match, no interval count, and no plane of the
                # incoming slab left out.
                overlap = expected_z_overlap(prev_vol.shape[0], moving_z or 0, forced_step, 1)
                depth_trace[slice_id] = (forced_step, "slice config (depth_step_override)")
                logger.info(
                    "Slice %s: Z step %s planes set in the slice config (from slice %s; %s interval%s would be %s)",
                    slice_id,
                    forced_step,
                    prev_id,
                    id_step,
                    "s" if id_step > 1 else "",
                    interval_voxels * id_step,
                )
            elif args.z_step_from_structure and id_step == 1:
                step, step_info = find_z_step_structure(
                    prev_vol,
                    vol,
                    interval_voxels,
                    search_vox=args.z_step_search_vox,
                    tissue_threshold=args.blend_tissue_threshold,
                    workers=structure_workers,
                )
                z_step_details[slice_id] = {
                    "z_step": step if step is not None else interval_voxels,
                    "z_step_reason": step_info["reason"],
                    "z_step_slope": round(float(step_info["slope"]), 3) if np.isfinite(step_info["slope"]) else "",
                    "z_step_residual": round(float(step_info["residual"]), 3) if np.isfinite(step_info["residual"]) else "",
                    "z_step_score": round(float(np.median(step_info["scores"])), 4) if step_info["scores"] else "",
                    "z_step_shift_px": round(float(np.hypot(*step_info["shift"])), 2),
                }
                if step is not None:
                    # A slab that starts above the interval has planes the slab
                    # above already covers down to the interval: its surface was
                    # found too high, or the cut was thin. They are left out, so
                    # the hand-over stays at the interval and every slab gives
                    # the same depth range to the stack.
                    above_interval = max(0, interval_voxels - step)
                    moving_z = (moving_z or 0) + above_interval
                    overlap = expected_z_overlap(prev_vol.shape[0], moving_z, step, 1)
                    logger.info(
                        "Slice %s: measured Z step %s planes (interval %s, line %.1f + %.2f p, residual %.2f, score %.2f)%s",
                        slice_id,
                        step,
                        interval_voxels,
                        step_info["step"],
                        step_info["slope"],
                        step_info["residual"],
                        float(np.median(step_info["scores"])),
                        f", first {above_interval} planes left out" if above_interval else "",
                    )
                    corr = float(np.median(step_info["scores"]))
                    measured_z_steps[slice_id] = step
                    partial = len(step_info["planes_used"]) < len(step_info["planes"])
                    if partial:
                        logger.info(
                            "Slice %s: the planes did not lie on one line; step taken from planes %s, of steps %s",
                            slice_id,
                            step_info["planes_used"],
                            step_info["steps"],
                        )
                    depth_trace[slice_id] = (
                        step,
                        f"measured (planes {' '.join(str(plane) for plane in step_info['planes_used'])})"
                        if partial
                        else "measured",
                    )
                    if max(abs(step_info["shift"][0]), abs(step_info["shift"][1])) <= 3.0:
                        aligned_joints.add(slice_id)
                else:
                    logger.info(
                        "Slice %s: Z step not measured (%s), interval %s kept, steps %s",
                        slice_id,
                        step_info["reason"],
                        interval_voxels,
                        step_info["steps"],
                    )
                    depth_trace[slice_id] = (interval_voxels, f"interval ({step_info['reason']})")
            elif id_step > 1:
                missing = id_step - 1
                depth_trace[slice_id] = (
                    interval_voxels * id_step,
                    f"interval ({missing} slice{'s' if missing > 1 else ''} missing above)",
                )
            else:
                depth_trace[slice_id] = (interval_voxels, "interval")
            if id_step > 1 and forced_step is None:
                logger.info(
                    "Slice %s→%s: missing-slice gap (id_step=%s), expected overlap=%s vx (negative = empty Z, not glued)",
                    prev_id,
                    slice_id,
                    id_step,
                    overlap,
                )
            logger.debug(
                "Slice %s: expected overlap=%s voxels (vol_depth=%s, moving_z=%s [fixed], interval=%s, id_step=%s)",
                slice_id,
                overlap,
                vol.shape[0],
                moving_z,
                interval_voxels,
                id_step,
            )
            # Optionally search below expected_overlap for the best-correlated tissue
            # boundary to blend at, while keeping z-spacing fixed at slicing_interval.
            # This handles cases where the actual tissue overlap is smaller than the
            # imaging depth implies (i.e. the cut removed more tissue than expected).
            # Skip refinement for low-confidence slices -- spurious correlation matches
            # at degraded tissue boundaries cause Z-jumps.
            blend_overlap = max(0, overlap)
            slice_confidence = None
            if slice_id in registration_transforms:
                if registration_transforms[slice_id] is not None:
                    slice_confidence = registration_transforms[slice_id][3]
                else:
                    # Transform was skipped (error/warning) -- treat as zero confidence
                    slice_confidence = 0.0
            refine_ok = slice_confidence is None or slice_confidence >= args.blend_z_refine_min_confidence
            if args.blend_z_refine_vox > 0 and overlap > 0 and refine_ok:
                search_vox = args.blend_z_refine_vox
                min_ov = max(1, overlap - search_vox)
                max_ov = overlap  # cap at expected to preserve slicing_interval z-spacing
                crop_z = moving_z or 0
                h, w = prev_vol.shape[1], prev_vol.shape[2]
                margin = min(h, w) // 4
                y_sl = slice(margin, h - margin)
                x_sl = slice(margin, w - margin)
                best_ref_corr = -np.inf
                for ov in range(min_ov, max_ov + 1):
                    f_reg = prev_vol[-ov:, y_sl, x_sl]
                    m_reg = vol[crop_z : crop_z + ov, y_sl, x_sl]
                    if m_reg.shape[0] < ov:
                        break
                    f_n = (f_reg - f_reg.mean()) / (f_reg.std() + 1e-8)
                    m_n = (m_reg - m_reg.mean()) / (m_reg.std() + 1e-8)
                    c = float(np.mean(f_n * m_n))
                    if c > best_ref_corr:
                        best_ref_corr = c
                        blend_overlap = ov
                logger.debug(
                    "Slice %s: blend_z_refine: expected_overlap=%s, blend_overlap=%s (corr=%.3f)",
                    slice_id,
                    overlap,
                    blend_overlap,
                    best_ref_corr,
                )
            elif not refine_ok:
                logger.info(
                    "Slice %s: skipping blend_z_refine (confidence %.3f < %s)",
                    slice_id,
                    slice_confidence,
                    args.blend_z_refine_min_confidence,
                )
        elif fixed_z is not None:
            # Z from pairwise registration (best_z in the previous slab).
            # moving_z in offsets.txt is the 2-D template plane, not a crop.
            # Fold it into the overlap so that plane still meets fixed[best_z]
            # and the incoming cut face is kept.
            prev_nz = prev_vol.shape[0]
            template_z = int(moving_z or 0)
            overlap = registration_z_overlap(prev_nz, vol.shape[0], int(fixed_z), template_z)
            moving_z = args.moving_z_first_index
            blend_overlap = overlap
            corr = 1.0  # Assume good correlation since registration found it
            logger.info(
                "Slice %s: registration Z overlap=%s voxels (fixed_z=%s, template_z=%s)",
                slice_id,
                overlap,
                fixed_z,
                template_z,
            )
        else:
            # find_z_overlap expects resolution in µm for its internal calculation
            res_z_um = res_z_mm * 1000
            with span("stack_z_match", device=resolve_z_match_backend(args.use_gpu), function="find_z_overlap"):
                overlap, corr = find_z_overlap(
                    prev_vol, vol, args.slicing_interval_mm, args.search_range_mm, res_z_um, use_gpu=args.use_gpu
                )
            z_match_calls += 1
            # Fall back to expected overlap when correlation is too low to trust.
            # Preserve the measured correlation in the CSV so a sensible
            # min_corr threshold can be derived from real numbers; signal the
            # fallback via the dedicated `correlation_fallback_used` flag and
            # the `correlation_fallback` overlap_source instead of zeroing
            # corr (which would be indistinguishable from a zero-NCC match).
            if args.z_overlap_min_corr > 0 and corr < args.z_overlap_min_corr:
                interval_voxels = int(args.slicing_interval_mm / res_z_mm)
                crop_z = args.moving_z_first_index or 0
                fallback_overlap = max(0, vol.shape[0] - crop_z - interval_voxels)
                logger.warning(
                    "Slice %s: Z-overlap correlation %.3f < z_overlap_min_corr=%.2f,"
                    " falling back to expected overlap %s (was: %s)",
                    slice_id,
                    corr,
                    args.z_overlap_min_corr,
                    fallback_overlap,
                    overlap,
                )
                overlap = fallback_overlap
                correlation_fallback_used = True
            blend_overlap = overlap
            moving_z = args.moving_z_first_index  # Use default

        gain_a = ""
        gain_b = ""
        gain_xy = ""
        if args.overlap_z_gain and overlap > 0:
            prev_interp = "interpolated" in Path(slice_files[prev_id]).name.lower()
            moving_interp = "interpolated" in Path(slice_files[slice_id]).name.lower()
            if overlap < args.overlap_z_gain_min_overlap:
                logger.info(
                    "Slice %s→%s: overlap z-gain skipped (overlap %s < min %s)",
                    prev_id,
                    slice_id,
                    overlap,
                    args.overlap_z_gain_min_overlap,
                )
            elif prev_interp or moving_interp:
                logger.info(
                    "Slice %s→%s: overlap z-gain skipped (interpolated slice)",
                    prev_id,
                    slice_id,
                )
            else:
                fit = estimate_overlap_z_gain_fit(
                    prev_vol,
                    vol,
                    overlap,
                    moving_z_start=moving_z or 0,
                    tissue_threshold=args.overlap_z_gain_threshold,
                )
                if fit is not None:
                    gain_a, gain_b, gain_xy, n_planes = fit
                    logger.info(
                        "Slice %s→%s: overlap z-gain a=%.3f b=%.4f/vx  xy_frac=%.2f  planes=%s",
                        prev_id,
                        slice_id,
                        gain_a,
                        gain_b,
                        gain_xy,
                        n_planes,
                    )
                else:
                    logger.info(
                        "Slice %s→%s: overlap z-gain skipped (not enough both-tissue overlap)",
                        prev_id,
                        slice_id,
                    )

        match = {
            "fixed_id": prev_id,
            "moving_id": slice_id,
            "overlap_voxels": overlap,
            "blend_overlap_voxels": blend_overlap,
            "moving_z_start": moving_z,  # Z-index in moving volume where to start
            "correlation": corr,
            "correlation_fallback_used": correlation_fallback_used,
            "overlap_z_gain_a": gain_a,
            "overlap_z_gain_b": gain_b,
            "overlap_z_gain_xy_frac": gain_xy,
        }
        return match

    pair_ids = list(pairwise(available_ids))
    prev_vol = first_vol
    progress = tqdm(total=len(pair_ids), desc="Z-matching")
    matched = Counter("stack", "pairs matched in Z", len(pair_ids))
    with ThreadPoolExecutor(max_workers=match_workers) as match_pool:
        # One batch holds match_workers + 1 slabs in memory.
        for batch_start in range(0, len(pair_ids), match_workers):
            batch = pair_ids[batch_start : batch_start + match_workers]
            vols = list(match_pool.map(_load_slab, [slice_id for _prev_id, slice_id in batch]))
            jobs = [
                (prev_id, fixed_vol, slice_id, vol)
                for (prev_id, slice_id), fixed_vol, vol in zip(batch, [prev_vol, *vols[:-1]], vols, strict=True)
            ]
            results = list(match_pool.map(lambda job: _match_pair(*job), jobs))
            for (_prev_id, slice_id), vol, match in zip(batch, vols, results, strict=True):
                volume_shapes[slice_id] = vol.shape  # Cache shape
                z_matches.append(match)
                # Each slab adds (depth - moving_z - overlap) planes to the stack.
                total_z += max(0, vol.shape[0] - (match["moving_z_start"] or 0) - match["overlap_voxels"])
            prev_vol = vols[-1]
            del vols, jobs, results
            progress.update(len(batch))
            matched.update(len(batch))
    progress.close()

    # No find_z_overlap call ran (for example --use_expected_overlap without
    # --z_from_registration), so --use_gpu changed nothing in this stage.
    # Report that as a zero-second skip instead of leaving the flag to be read.
    if z_match_calls == 0:
        add("stack_z_match", 0.0, device="cpu", function="skipped")

    # Save Z-matches if requested
    if args.output_z_matches:
        pd.DataFrame(z_matches).to_csv(args.output_z_matches, index=False)
        logger.info("Z-matches saved to %s", args.output_z_matches)

    # Enforce Z-consistency: replace outlier overlaps using neighbor interpolation.
    # High-confidence registrations (confidence >= confidence_high) are protected.
    # Not with --use_expected_overlap. There the overlap is the depth of the
    # slab above minus the step, and the slabs differ in depth by up to twenty
    # planes, so an overlap far from the median says nothing about the step.
    # Replacing it by the neighbours' overlap moved slabs by up to eleven
    # planes (sub-19 z15, z17, z25; sub-21 z39, z47).
    confidence_per_slice = {sid: tfm_tuple[3] for sid, tfm_tuple in registration_transforms.items() if tfm_tuple is not None}
    z_corrections: list = []
    if not args.use_expected_overlap:
        overlaps_arr = np.asarray([m["overlap_voxels"] for m in z_matches], dtype=float)
        logger.info(
            "Z-overlap consistency check: median=%.1f, std=%.1f voxels",
            np.median(overlaps_arr),
            np.std(overlaps_arr),
        )
        z_matches, z_corrections = enforce_z_consistency(
            z_matches,
            confidence_per_slice=confidence_per_slice,
            outlier_threshold_frac=0.30,
            confidence_protect_threshold=args.confidence_high,
        )
    if z_corrections:
        for c in z_corrections:
            logger.warning(
                "Slice %s: corrected outlier %s %s -> %s",
                c["moving_id"],
                c["field"],
                c["old_value"],
                c["new_value"],
            )
        # Recompute total_z after corrections
        total_z = volume_shapes[first_id][0]
        for match in z_matches:
            sid = match["moving_id"]
            mz = match.get("moving_z_start", 0) or 0
            ov = match["overlap_voxels"]
            vol_nz = volume_shapes[sid][0]
            total_z += max(0, vol_nz - mz - ov)
        logger.info("Recomputed total Z after consistency enforcement: %s", total_z)

    # Log Z-match summary
    overlaps = [m["overlap_voxels"] for m in z_matches]
    logger.info("Z-overlap: mean=%.1f, std=%.1f voxels", np.mean(overlaps), np.std(overlaps))

    # Manual Eulers are padded. Shift each canvas origin by that pad and
    # grow the output so the translated tissue is not clipped.
    manual_pads: dict[int, tuple[int, int]] = {}
    for sid in manual_slice_ids:
        tfm_tuple = registration_transforms.get(sid)
        if tfm_tuple is None or sid not in cumsum_px:
            continue
        pad_x, pad_y, _angle, _tx, _ty = rigid_euler_pad(tfm_tuple[0], int(first_vol.shape[1]), int(first_vol.shape[2]))
        manual_pads[sid] = (pad_x, pad_y)
        dx, dy = cumsum_px[sid]
        cumsum_px[sid] = (dx - pad_x, dy - pad_y)
    if manual_pads:
        min_x = min(dx for dx, _dy in cumsum_px.values())
        min_y = min(dy for _dx, dy in cumsum_px.values())
        shift_x = min(0.0, min_x)
        shift_y = min(0.0, min_y)
        cumsum_px = {sid: (dx - shift_x, dy - shift_y) for sid, (dx, dy) in cumsum_px.items()}
        max_x = 0.0
        max_y = 0.0
        for sid, (dx, dy) in cumsum_px.items():
            pad_x, pad_y = manual_pads.get(sid, (0, 0))
            max_x = max(max_x, dx + first_vol.shape[2] + 2 * pad_x)
            max_y = max(max_y, dy + first_vol.shape[1] + 2 * pad_y)
        out_nx = int(np.ceil(max_x))
        out_ny = int(np.ceil(max_y))
        logger.info("Expanded canvas for manual Euler padding: %s x %s", out_ny, out_nx)

    # The z41→z42 and z43→z44 outline steps are ~70 px after the manuals.
    # z42→z43 is already ~25 px; capping each raw step leaves that pair alone.
    if args.max_outline_step_px > 0:
        outline_ids = list(available_ids)
        outline_centroids = [
            _outline_world_xy(
                slice_files[sid],
                cumsum_px[sid],
                manual_pads.get(sid, (0, 0)),
                registration_transforms.get(sid),
                sid in manual_slice_ids,
            )
            for sid in outline_ids
        ]
        outline_corrections = outline_step_corrections(outline_centroids, args.max_outline_step_px)
        n_outline = 0
        for sid, (corr_x, corr_y), centroid, previous in zip(
            outline_ids,
            outline_corrections,
            outline_centroids,
            [None, *outline_centroids[:-1]],
            strict=True,
        ):
            if abs(corr_x) < 0.5 and abs(corr_y) < 0.5:
                continue
            dx, dy = cumsum_px[sid]
            cumsum_px[sid] = (dx + corr_x, dy + corr_y)
            raw = float("nan")
            if centroid is not None and previous is not None:
                raw = float(np.hypot(centroid[0] - previous[0], centroid[1] - previous[1]))
            logger.info(
                "Slice %s: outline canvas dx %+.1f dy %+.1f (raw step %.0f px, cap %.0f)",
                sid,
                corr_x,
                corr_y,
                raw,
                args.max_outline_step_px,
            )
            n_outline += 1
        if n_outline:
            min_x = min(dx for dx, _dy in cumsum_px.values())
            min_y = min(dy for _dx, dy in cumsum_px.values())
            shift_x = min(0.0, min_x)
            shift_y = min(0.0, min_y)
            cumsum_px = {sid: (dx - shift_x, dy - shift_y) for sid, (dx, dy) in cumsum_px.items()}
            max_x = 0.0
            max_y = 0.0
            for sid, (dx, dy) in cumsum_px.items():
                pad_x, pad_y = manual_pads.get(sid, (0, 0))
                max_x = max(max_x, dx + first_vol.shape[2] + 2 * pad_x)
                max_y = max(max_y, dy + first_vol.shape[1] + 2 * pad_y)
            out_nx = int(np.ceil(max_x))
            out_ny = int(np.ceil(max_y))
            logger.info("Outline cap moved %s slices; canvas %s x %s", n_outline, out_ny, out_nx)

    # Second pass: assemble volume
    logger.info("Assembling volume: %s x %s x %s", total_z, out_ny, out_nx)
    output_shape = (total_z, out_ny, out_nx)

    output = AnalysisOmeZarrWriter(output_path, output_shape, chunk_shape=(100, 100, 100), dtype=np.float32)
    # The stack is assembled in memory when it fits: slabs overlap, so on disk
    # every chunk is read and rewritten several times, by one thread, and the
    # depth gain reads the volume twice more. In memory the volume is written
    # once at the end, its chunks encoded on threads.
    volume_bytes = 4 * int(np.prod(output_shape))
    in_memory = args.assemble_in_memory
    if in_memory is None:
        in_memory = volume_bytes <= 0.25 * available_memory_bytes()
    volume: np.ndarray | None = None
    if in_memory:
        logger.info("Assembling in memory (%.1f GB)", volume_bytes / 2**30)
        volume = np.zeros(output_shape, dtype=np.float32)
        assembly = volume
    else:
        # By default zarr compares a chunk with the fill value on each write,
        # to leave empty chunks out, and that took as long as the write
        # itself. The depth gain writes every chunk once more through
        # ``output.zarray``, which drops the chunks that are still empty;
        # without that pass the check stays on.
        logger.info("Assembling on disk (%.1f GB do not fit in a quarter of the free memory)", volume_bytes / 2**30)
        assembly = output.zarray.with_config({"write_empty_chunks": True}) if args.local_depth_gain else output.zarray

    overlap_as_fixed = {m["fixed_id"]: m["overlap_voxels"] for m in z_matches}
    overlap_z_fits: dict[int, tuple[float, float]] = {}
    if args.overlap_z_gain:
        for m in z_matches:
            a_val, b_val = m.get("overlap_z_gain_a"), m.get("overlap_z_gain_b")
            if a_val not in ("", None) and b_val not in ("", None):
                overlap_z_fits[m["fixed_id"]] = (float(a_val), float(b_val))

    def _apply_overlap_z_gain_to_slice(vol: np.ndarray, slice_id: int) -> np.ndarray:
        if slice_id not in overlap_z_fits:
            return vol
        a, b = overlap_z_fits[slice_id]
        ov = overlap_as_fixed.get(slice_id, 0)
        g = overlap_z_gain_curve(
            vol.shape[0],
            ov,
            a,
            b,
            clamp=(args.overlap_z_gain_clamp_lo, args.overlap_z_gain_clamp_hi),
        )
        logger.info(
            "Slice %s: applying overlap z-gain (median=%.3f, overlap=%s vx)",
            slice_id,
            float(np.median(g)),
            ov,
        )
        return apply_overlap_z_gain(vol, g)

    # Slabs kept from the top of their depth window (face_above_window): the
    # surface lies at a different plane on every A-line, and the joint is made there.
    whole_window_slices: set[int] = set()
    if args.slice_config and Path(args.slice_config).exists():
        whole_window_slices = {int(slice_id) for slice_id in slice_config_io.face_above_window_slices(Path(args.slice_config))}
        if whole_window_slices:
            logger.info("slice_config flags %s as kept from the window top (face_above_window)", sorted(whole_window_slices))

    def _read_slab(slice_id: int, moving_z_start: int = 0) -> np.ndarray:
        """Read a slab, leave out its discarded planes and zero the water above its surface."""
        vol, _ = read_omezarr(slice_files[slice_id], level=0)
        with span("stack_reads", device="cpu"):
            vol = np.array(vol[:]).astype(np.float32)

        # Optional discarded-plane crop. Pairwise moving_z_index is not this.
        if moving_z_start > 0:
            vol = crop_moving_volume(vol, moving_z_start)
            logger.debug("Slice %s: skipped first %s z-slices", slice_id, moving_z_start)

        # The first slab has no slab above to protect. Its water is masked all
        # the same when the depth trends are measured: they count from the surface.
        if args.mask_above_surface_planes > 0 and (slice_id != first_id or args.slab_depth_trend):
            # A slab kept from the top of its window was not cropped at its
            # surface: the water above it can reach any depth.
            mask_planes = vol.shape[0] if slice_id in whole_window_slices else args.mask_above_surface_planes
            vol, n_water = zero_above_surface(vol, max_planes=mask_planes, tissue_threshold=args.blend_tissue_threshold)
            if n_water:
                logger.debug("Slice %s: zeroed %s voxels above the tissue surface", slice_id, n_water)
        return vol

    lost_slices: set[int] = set()
    if args.slice_config and Path(args.slice_config).exists():
        lost_slices = {int(slice_id) for slice_id in slice_config_io.signal_lost_slices(Path(args.slice_config))}
        if lost_slices:
            logger.info("slice_config flags %s as losing their signal (signal_lost)", sorted(lost_slices))

    # The depth trend of every slab, measured on the slabs before they are
    # joined: each slab is read once more for it.
    depth_trends: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    trend_reference = (4, 12)
    n_lost_voxels = 0
    n_lost_kept = 0
    if args.slab_depth_trend and z_matches:
        report("stack", "measuring the depth trend of the slabs")
        order = [(first_id, 0), *[(m["moving_id"], m.get("moving_z_start", 0) or 0) for m in z_matches]]

        def _slab_levels(entry: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
            return slab_depth_levels(_read_slab(*entry), args.blend_tissue_threshold)

        with ThreadPoolExecutor(max_workers=thread_budget(8)) as executor:
            measured = list(executor.map(_slab_levels, order))
        interval_planes = max(8, round(args.slicing_interval_mm / res_z_mm))
        trend_reference = (4, max(8, interval_planes // 2 + 2))
        trends, lost_from, own_curves = slab_depth_trends(
            [level for level, _ in measured],
            [weight for _, weight in measured],
            half_window=args.local_depth_gain_slabs,
            reference=trend_reference,
            max_gain=args.slab_depth_trend_max_gain,
        )
        # One gain per slab, on the same measurement: a slab that is brighter as
        # a whole would otherwise enter the joint as a local difference.
        joined = [
            slice_config_io.cuts_between(above_id, below_id, same_face_ids) == 1
            for (above_id, _), (below_id, _) in itertools.pairwise(order)
        ]
        slab_gains, gain_steps = slab_reference_gains(
            [level for level, _ in measured],
            [weight for _, weight in measured],
            reference=trend_reference,
            joined=joined,
        )
        depth_trends = {
            slice_id: (trend + np.float32(gain), lost)
            for (slice_id, _), trend, lost, gain in zip(order, trends, lost_from, slab_gains, strict=True)
        }
        if np.isfinite(gain_steps).any():
            logger.info(
                "Slab gains before the joints: factor %.2f to %.2f over %s slabs, step sd %.3f (log), %s of %s steps measured",
                float(np.exp(-slab_gains.max())),
                float(np.exp(-slab_gains.min())),
                len(slab_gains),
                float(np.nanstd(gain_steps)),
                int(np.isfinite(gain_steps).sum()),
                len(gain_steps),
            )
            logger.info(
                "Factor per slab: %s",
                " ".join(f"z{slice_id}:{np.exp(-gain):.2f}" for (slice_id, _), gain in zip(order, slab_gains, strict=True)),
            )
            logger.info(
                "Step to the next slab (log): %s",
                " ".join(
                    f"z{slice_id}:{step:+.2f}" if np.isfinite(step) else f"z{slice_id}:none"
                    for (slice_id, _), step in zip(order, gain_steps, strict=False)
                ),
            )
        own_slabs = []
        for (slice_id, _), curve in zip(order, own_curves, strict=True):
            if curve.any():
                worst = int(np.argmax(np.abs(curve)))
                own_slabs.append(f"z{slice_id} ({100 * (np.exp(curve[worst]) - 1):+.0f} % at plane {worst})")
        if own_slabs:
            logger.info(
                "Slabs that do not follow the depth trend of their neighbours, brought to their own curve: %s",
                ", ".join(own_slabs),
            )
        used = np.concatenate([trend[:interval_planes][trend[:interval_planes] != 0] for trend in trends])
        early = [
            float((lost < interval_planes)[weight > 0.9].mean())
            for lost, (_, weight) in zip(lost_from, measured, strict=True)
            if (weight > 0.9).any()
        ] or [0.0]
        logger.info(
            "Depth trend of %s slabs below their surface, over the first %s planes: rms %.1f %%; "
            "signal lost before plane %s on %.1f %% of the tissue (largest slab %.1f %%)",
            len(trends),
            interval_planes,
            100.0 * float(np.sqrt(np.mean(used**2))) if used.size else 0.0,
            interval_planes,
            100.0 * float(np.mean(early)),
            100.0 * float(np.max(early)),
        )
        del measured, trends, lost_from

    def _flatten_slab(vol: np.ndarray, slice_id: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Remove the depth trend of a slab. Also returns the planes at its end without signal, per A-line."""
        if slice_id not in depth_trends:
            return vol, None
        trend, lost = depth_trends[slice_id]
        return flatten_slab_depth(vol, trend, lost, tissue_threshold=args.blend_tissue_threshold)

    def _with_lost_end(vol: np.ndarray, lost_planes: np.ndarray | None) -> np.ndarray:
        """Carry the lost end of a slab as one more plane, so that it is placed and resampled with the slab."""
        if lost_planes is None:
            return vol
        return np.concatenate([vol, lost_planes[None]], axis=0)

    # Stack plane from which the slab placed last has lost its signal, per A-line of the stack.
    lost_below: np.ndarray | None = None
    lost_fill = max(0, int(args.fill_joint_gap_planes))

    # Place first slice
    first_dx, first_dy = cumsum_px[first_id]
    first_vol_f32 = _read_slab(first_id, 0) if depth_trends else first_vol.astype(np.float32)
    first_vol_f32, first_lost = _flatten_slab(first_vol_f32, first_id)
    first_vol_f32 = _apply_overlap_z_gain_to_slice(first_vol_f32, first_id)
    slice_median_target = None
    if args.flatten_z_profile:
        profile_threshold = max(args.blend_tissue_threshold, 0.05)
        first_vol_f32 = flatten_slice_z_profile(first_vol_f32, tissue_threshold=profile_threshold)
        slice_median_target = slice_tissue_median(first_vol_f32, profile_threshold)
    shifted_first, first_coords = apply_xy_shift(
        _with_lost_end(first_vol_f32, first_lost), first_dx, first_dy, (out_ny, out_nx)
    )

    if shifted_first is not None:
        y0, y1, x0, x1 = first_coords
        if first_lost is not None:
            lost_below = np.full((out_ny, out_nx), np.inf, dtype=np.float32)
            lost_below[y0:y1, x0:x1] = np.where(shifted_first[-1] > 0, first_vol.shape[0] - shifted_first[-1], np.inf)
            shifted_first = shifted_first[:-1]
        assembly[: first_vol.shape[0], y0:y1, x0:x1] = shifted_first
        logger.info("  First slice: shift=(%.1f, %.1f) px, xy=[%s:%s, %s:%s]", first_dx, first_dy, y0, y1, x0, x1)

    z_cursor = first_vol.shape[0]
    # Z index where each stacked slab starts. Recorded in the output so later
    # steps can cut sections where the slabs really are, not in equal chunks.
    slab_z_starts: list[int] = [0]
    n_joint_gap_voxels = 0

    def _prepare_slab(match: dict) -> np.ndarray:
        """Read a slab and bring it to the state in which it is placed: masked, levelled, rotated."""
        slice_id = match["moving_id"]
        vol = _read_slab(slice_id, match.get("moving_z_start", 0) or 0)
        # Both slabs of a joint at one level over their whole depth: the
        # hand-over compares them, and the slab above shows through where
        # the incoming cut face lies low.
        vol, lost_planes = _flatten_slab(vol, slice_id)

        # After crop, z=0 is the interface with the previous slab — keep gain=1
        # there and boost toward the next slice's top in the Z-end overlap.
        vol = _apply_overlap_z_gain_to_slice(vol, slice_id)
        if args.flatten_z_profile:
            profile_threshold = max(args.blend_tissue_threshold, 0.05)
            vol = flatten_slice_z_profile(vol, tissue_threshold=profile_threshold)
            if slice_median_target is not None:
                vol, slice_gain = scale_slice_to_median(
                    vol,
                    slice_median_target,
                    tissue_threshold=profile_threshold,
                )
                if abs(slice_gain - 1.0) >= 0.02:
                    logger.info("Slice %s: slice median gain %.3f", slice_id, slice_gain)

        vol = _with_lost_end(vol, lost_planes)

        # Apply registration transform (rotation/small translation refinement) if available
        if apply_pairwise_rigid and slice_id in registration_transforms and registration_transforms[slice_id] is not None:
            transform, _, _, confidence = registration_transforms[slice_id]
            is_manual = slice_id in manual_slice_ids
            if is_manual:
                with span("per_plane_resample", device="cpu", function="apply_rigid_euler_padded"):
                    vol, _pad_x, _pad_y = apply_rigid_euler_padded(vol, transform)
                logger.debug("Applied manual Euler to slice %s", slice_id)
            elif args.confidence_low is not None and confidence < args.confidence_low:
                logger.warning(
                    "Slice %s: skipping transform (confidence=%.2f < confidence_low=%.2f)",
                    slice_id,
                    confidence,
                    args.confidence_low,
                )
                add("per_plane_resample", 0.0, device="cpu", function="skipped")
            else:
                if args.confidence_high is not None and confidence < args.confidence_high:
                    use_rotation_only = True
                    logger.debug(
                        "Slice %s: forcing rotation-only (confidence=%.2f < confidence_high=%.2f)",
                        slice_id,
                        confidence,
                        args.confidence_high,
                    )
                else:
                    use_rotation_only = default_rotation_only
                override_rot = smoothed_rotations.get(slice_id)
                with span("per_plane_resample", device="cpu", function="apply_transform_to_volume"):
                    vol = apply_transform_to_volume(
                        vol,
                        transform,
                        rotation_only=use_rotation_only,
                        max_rotation_deg=args.max_rotation_deg,
                        override_rotation=override_rot,
                    )
                if use_rotation_only:
                    logger.debug("Applied rotation-only transform to slice %s (max_rot=%s°)", slice_id, args.max_rotation_deg)
                else:
                    logger.debug("Applied registration transform to slice %s", slice_id)
        else:
            add("per_plane_resample", 0.0, device="cpu", function="skipped")
        return vol

    # Preparing a slab does not depend on the stack, so the next slab is
    # prepared on a second thread while the current one is blended in.
    prepare_pool = ThreadPoolExecutor(max_workers=1)
    pending = prepare_pool.submit(_prepare_slab, z_matches[0]) if z_matches else None

    stacked = Counter("stack", "slabs stacked", len(z_matches))
    joint_level_rms: list[float] = []
    n_profile_joints = 0
    n_fine_joints = 0
    n_overlifted = 0
    n_surface_voxels = 0
    n_surface_joints = 0
    if lost_slices and args.surface_handover_planes <= 0:
        logger.warning("signal_lost in slice_config has no effect without --surface_handover_planes")

    # Stack remaining slices
    for i, match in enumerate(tqdm(z_matches, desc="Stacking")):
        stacked.update()
        slice_id = match["moving_id"]
        overlap = match["overlap_voxels"]
        # blend_overlap may be < overlap when z-blend refinement found a tighter tissue match
        blend_overlap = min(match.get("blend_overlap_voxels", overlap), overlap)

        assert pending is not None
        vol = pending.result()
        pending = prepare_pool.submit(_prepare_slab, z_matches[i + 1]) if i + 1 < len(z_matches) else None

        # Apply XY shift (from motor positions)
        dx, dy = cumsum_px[slice_id]
        shifted, dst_coords = apply_xy_shift(vol, dx, dy, (out_ny, out_nx))

        if shifted is None:
            logger.warning("Slice %s is outside output bounds, skipping", slice_id)
            continue

        dst_y0, dst_y1, dst_x0, dst_x1 = dst_coords

        # The lost end of the slab came along as its last plane.
        lost_end = None
        if slice_id in depth_trends:
            lost_end = np.asarray(shifted[-1], dtype=np.float32)
            shifted = shifted[:-1]
        slab_planes = shifted.shape[0]

        # Determine Z range for this slice
        z_start = z_cursor - overlap
        z_end = z_start + shifted.shape[0]
        slab_top = z_start
        if z_start < 0:
            shifted = shifted[-z_start:]
            z_start = 0

        # Ensure we don't exceed output bounds
        if z_end > output_shape[0]:
            z_end = output_shape[0]
            shifted = shifted[: z_end - z_start]

        if shifted.shape[0] == 0 or z_start >= z_end:
            logger.warning("Slice %s: empty Z range after clip, skipping", slice_id)
            continue

        # The end of the slab above that holds no signal, where this slab has tissue to replace it.
        dropped = None
        if lost_below is not None and args.blend and z_start <= z_cursor and args.blend_cut_face_planes > 0:
            drop_z0 = max(0, z_start - lost_fill)
            drop_z1 = min(z_cursor, z_end)
            if drop_z1 > drop_z0:
                has_tissue = shifted > args.blend_tissue_threshold
                incoming_surface = np.where(has_tissue.any(axis=0), z_start + np.argmax(has_tissue, axis=0), np.inf)
                block = np.array(assembly[drop_z0:drop_z1, dst_y0:dst_y1, dst_x0:dst_x1], dtype=np.float32)
                drop = drop_lost_end(
                    block,
                    drop_z0,
                    lost_below[dst_y0:dst_y1, dst_x0:dst_x1],
                    incoming_surface.astype(np.float32),
                    lost_fill,
                    tissue_threshold=args.blend_tissue_threshold,
                )
                if drop.any():
                    dropped = (drop_z0, drop_z1, drop, block[drop])
                    block[drop] = 0.0
                    assembly[drop_z0:drop_z1, dst_y0:dst_y1, dst_x0:dst_x1] = block
                del has_tissue, block

        if args.blend and blend_overlap > 0 and z_start < z_cursor:
            # Blend the region [z_cursor - blend_overlap, z_cursor].
            # When blend_overlap == overlap this is the standard behaviour.
            # When blend_overlap < overlap (z-blend refinement found a tighter tissue
            # match), the leading part of the overlap [z_start, z_cursor - blend_overlap]
            # retains the existing fixed-volume data rather than blending non-matching tissue.
            s_blend_start = overlap - blend_overlap  # index into shifted where blend starts
            overlap_z_start = z_cursor - blend_overlap
            overlap_z_end = z_cursor
            overlap_depth = blend_overlap
            # Planes of the blend window that meet at the incoming cut face.
            face_planes = overlap_depth
            if args.blend_cut_face_planes > 0:
                # Hand over at the incoming cut face: the window is the whole
                # overlap, cross-faded over its first planes only.
                s_blend_start = 0
                overlap_z_start = z_start
                overlap_z_end = min(z_cursor, z_end)
                overlap_depth = overlap_z_end - overlap_z_start
                face_planes = min(args.blend_cut_face_planes, overlap_depth)

            if overlap_depth > 0:
                # Get overlap regions from output and shifted
                existing = np.array(assembly[overlap_z_start:overlap_z_end, dst_y0:dst_y1, dst_x0:dst_x1])
                moving_overlap = shifted[s_blend_start : s_blend_start + overlap_depth]

                # No per-seam gain. It sat on the 0.7 floor for almost every
                # slice and painted a dark line at each cut. The Z profile
                # flatten above removes that stripe; Hann mixes the overlap.

                # A few pixels of cut-face residual, including on manuals.
                # The manuals set the slab; this only closes an edge the Hann
                # would otherwise leave as a hard line. Bound stays tight.
                if args.blend_refinement_px > 0:
                    dy, dx, ref_mag = estimate_z_blend_xy_shift(
                        existing[:face_planes],
                        moving_overlap[:face_planes],
                        args.blend_refinement_px,
                        ncc_min_improve=args.blend_refinement_ncc_min_improve,
                        ncc_min_absolute=args.blend_refinement_ncc_min_absolute,
                    )
                    if ref_mag > 0:
                        from scipy.ndimage import shift as ndi_shift

                        shifted = ndi_shift(
                            shifted.astype(np.float32),
                            [0, dy, dx],
                            order=1,
                            mode="constant",
                            cval=0.0,
                        )
                        moving_overlap = shifted[s_blend_start : s_blend_start + overlap_depth]
                        if lost_end is not None:
                            lost_end = ndi_shift(lost_end, [dy, dx], order=0, mode="constant", cval=0.0)
                        logger.info(
                            "Slice %s: z-blend XY dy=%.2f dx=%.2f mag=%.2f px",
                            slice_id,
                            dy,
                            dx,
                            ref_mag,
                        )

                # A slab kept from the top of its window has its surface at a
                # different plane on every A-line. Its joint is made with every
                # A-line moved up by its surface plane, so that the levelling,
                # the hand-over and the cross-fade act at the surface as they do
                # on a cropped slab. The A-lines are moved back afterwards.
                surface = None
                joint_block = moved_block = slab_in_place = np.empty((0, 0, 0), dtype=np.float32)
                # Slabs without their depth trend: the incoming slab is at its
                # level from its first planes, and the slab above is raised to
                # it from the depth of its reference planes on.
                level_planes = max(0, args.joint_level_planes)
                level_mode = "above" if slice_id in depth_trends else "half"
                profile_lift = args.joint_profile_lift and level_mode == "above"
                if level_mode != "half" and level_planes > 0 and slab_z_starts:
                    level_planes = max(level_planes, overlap_z_start - slab_z_starts[-1] - trend_reference[1])
                    if profile_lift:
                        # The profile of the slab above is read from its first plane on.
                        level_planes = max(level_planes, overlap_z_start - slab_z_starts[-1])
                above_z0 = max(0, overlap_z_start - level_planes)
                n_above = overlap_z_start - above_z0
                if slice_id in whole_window_slices and args.blend_cut_face_planes > 0:
                    surface = tissue_surface_plane(moving_overlap, args.blend_tissue_threshold)
                    if surface.any():
                        joint_block = np.array(
                            assembly[above_z0:overlap_z_end, dst_y0:dst_y1, dst_x0:dst_x1], dtype=np.float32
                        )
                        slab_in_place = np.asarray(shifted, dtype=np.float32)
                        moved_block = shift_alines(joint_block, surface)
                        shifted = shift_alines(slab_in_place, surface)
                        existing = moved_block[n_above:]
                        moving_overlap = shifted[:overlap_depth]
                        n_surface_joints += 1
                    else:
                        surface = None

                # Same tissue in both slabs here: level what the depth
                # corrections left between them before they are blended.
                if args.joint_level_planes > 0 and args.blend_cut_face_planes > 0 and overlap_depth > 2:
                    # Measured in the planes of the hand-over, on the voxels of the
                    # incoming slab that are below its own surface. Deeper in the
                    # overlap the slab above has run out of signal in white matter.
                    measure = slice(0, min(overlap_depth, 10))
                    ready = below_own_surface(moving_overlap, measure.stop)
                    # On the scale of the shadows where the slabs are known to be
                    # aligned, over a few hundred microns where they are not. The
                    # lift along the profile of the slab above is measured on the
                    # scale of the shadows at every joint: a pull-down is held to
                    # the difference over the whole overlap, and a lift to the
                    # fade of the slab above, which a misaligned structure is not.
                    level_cell, level_sigma = (4, 1.0) if slice_id in aligned_joints or profile_lift else (8, 4.0)
                    level_field = joint_level_field(
                        existing[measure],
                        moving_overlap[measure],
                        cell=level_cell,
                        tissue_threshold=args.blend_tissue_threshold,
                        sigma_cells=level_sigma,
                        min_fraction=0.3,
                        valid=ready,
                    )
                    if level_field is not None and level_field.any():
                        if surface is not None:
                            above = moved_block[:n_above]
                        else:
                            above = np.array(
                                assembly[above_z0:overlap_z_start, dst_y0:dst_y1, dst_x0:dst_x1], dtype=np.float32
                            )
                        existing = np.asarray(existing, dtype=np.float32)
                        gains = None
                        if profile_lift:
                            # Measured with the lost end of the slab above still in
                            # place: set to zero it has nothing to measure, and the
                            # end that fades most would get no lift at all.
                            measured_on = existing
                            pull_limit = -level_field
                            if dropped is not None:
                                whole = restore_dropped(
                                    np.array(assembly[above_z0:overlap_z_end, dst_y0:dst_y1, dst_x0:dst_x1], dtype=np.float32),
                                    above_z0,
                                    dropped,
                                )
                                if surface is not None:
                                    whole = shift_alines(whole, surface)
                                measured_on = whole[n_above:]
                                whole_field = joint_level_field(
                                    measured_on[measure],
                                    moving_overlap[measure],
                                    cell=level_cell,
                                    tissue_threshold=args.blend_tissue_threshold,
                                    sigma_cells=level_sigma,
                                    min_fraction=0.3,
                                    valid=ready,
                                )
                                pull_limit = np.zeros_like(level_field) if whole_field is None else -whole_field
                            gains = joint_profile_gain(
                                above,
                                measured_on[measure],
                                moving_overlap[measure],
                                valid=ready,
                                pull_limit=pull_limit,
                                cell=level_cell,
                                sigma_cells=level_sigma,
                                tissue_threshold=args.blend_tissue_threshold,
                                max_lift=float(np.log(max(args.joint_profile_max_lift, 1.0))),
                            )
                        if gains is not None:
                            apply_joint_profile_gain(above, existing, gains[0], gains[1], cell=level_cell)
                            if surface is None and args.joint_profile_drop_lift > 1:
                                dropped, n_new = drop_overlifted(
                                    above,
                                    existing,
                                    gains[0],
                                    gains[1],
                                    above_z0,
                                    shifted,
                                    z_start,
                                    lost_fill,
                                    float(np.log(args.joint_profile_drop_lift)),
                                    dropped=dropped,
                                    cell=level_cell,
                                    tissue_threshold=args.blend_tissue_threshold,
                                )
                                n_overlifted += n_new
                            n_profile_joints += 1
                        else:
                            shifted = np.asarray(shifted, dtype=np.float32)
                            level_joint(
                                above,
                                existing,
                                shifted[s_blend_start:],
                                level_field,
                                level_planes,
                                cell=level_cell,
                                mode=level_mode,
                                incoming_planes=args.joint_level_planes,
                            )
                            moving_overlap = shifted[s_blend_start : s_blend_start + overlap_depth]
                        if above.shape[0] and surface is None:
                            assembly[above_z0:overlap_z_start, dst_y0:dst_y1, dst_x0:dst_x1] = above
                        joint_level_rms.append(float(np.sqrt(np.mean(level_field[level_field != 0] ** 2))))
                        n_fine_joints += int(level_cell == 4)

                # Blend
                if args.blend_cut_face_planes > 0:
                    confidence = None
                    if args.surface_handover_planes > 0:
                        confidence = surface_confidence(
                            existing,
                            moving_overlap,
                            args.surface_handover_planes,
                            tissue_threshold=args.blend_tissue_threshold,
                            lost_level=args.surface_lost_level if slice_id in lost_slices else 0.0,
                        )
                        n_surface_voxels += int((confidence < 0.5).sum())
                        if slice_id in lost_slices:
                            logger.info(
                                "Slice %s: flagged signal_lost, slab above kept on %s voxels of the overlap",
                                slice_id,
                                int((confidence < 0.5).sum()),
                            )
                    blended = blend_cut_face(
                        existing,
                        moving_overlap,
                        face_planes,
                        tissue_threshold=args.blend_tissue_threshold,
                        confidence=confidence,
                    )
                else:
                    blended = blend_overlap_z(existing, moving_overlap, tissue_threshold=args.blend_tissue_threshold)
                if surface is None:
                    assembly[overlap_z_start:overlap_z_end, dst_y0:dst_y1, dst_x0:dst_x1] = blended
                else:
                    # Back to the planes the A-lines came from. The planes above
                    # the surface of an A-line were not part of its joint.
                    moved_block[n_above:] = blended
                    below = np.arange(joint_block.shape[0], dtype=np.int32)[:, None, None] >= surface[None]
                    assembly[above_z0:overlap_z_end, dst_y0:dst_y1, dst_x0:dst_x1] = np.where(
                        below, shift_alines(moved_block, -surface), joint_block
                    )
                    below = np.arange(shifted.shape[0], dtype=np.int32)[:, None, None] >= surface[None]
                    shifted = np.where(below, shift_alines(shifted, -surface), slab_in_place)

                # New contribution (always shifted[overlap:] to preserve z-spacing)
                if z_end > z_cursor:
                    new_z = shifted[max(0, overlap) :]
                    existing_new = np.array(assembly[z_cursor:z_end, dst_y0:dst_y1, dst_x0:dst_x1])
                    assembly[z_cursor:z_end, dst_y0:dst_y1, dst_x0:dst_x1] = paste_tissue(
                        existing_new, new_z, threshold=args.blend_tissue_threshold
                    )
        else:
            existing = np.array(assembly[z_start:z_end, dst_y0:dst_y1, dst_x0:dst_x1])
            assembly[z_start:z_end, dst_y0:dst_y1, dst_x0:dst_x1] = paste_tissue(
                existing, shifted, threshold=args.blend_tissue_threshold
            )

        if args.fill_joint_gap_planes > 0 and z_start > 0:
            # Around the incoming cut face: one tissue plane on each side of the longest run filled.
            reach = args.fill_joint_gap_planes + 1
            gap_z0 = max(0, z_start - reach)
            gap_z1 = min(z_end, z_start + reach)
            also = None
            if dropped is not None:
                # The runs left by the lost end of the slab above end at the
                # surface of this slab, which can lie below its first planes.
                drop_z0, drop_z1, drop, _ = dropped
                gap_z0 = min(gap_z0, max(0, drop_z0 - 1))
                gap_z1 = max(gap_z1, min(z_end, drop_z1 + 1))
                also = np.zeros((gap_z1 - gap_z0, *drop.shape[1:]), dtype=bool)
                also[drop_z0 - gap_z0 : drop_z1 - gap_z0] = drop
            around = np.array(assembly[gap_z0:gap_z1, dst_y0:dst_y1, dst_x0:dst_x1])
            filled, n_filled = fill_joint_gaps(
                around,
                z_start - gap_z0,
                args.fill_joint_gap_planes,
                tissue_threshold=args.blend_tissue_threshold,
                also=also,
            )
            if n_filled:
                assembly[gap_z0:gap_z1, dst_y0:dst_y1, dst_x0:dst_x1] = filled
                n_joint_gap_voxels += n_filled
                logger.debug("  Slice %s: filled %s voxels at the joint", slice_id, n_filled)
            del around, filled, also

        if dropped is not None:
            # A dropped voxel that nothing replaced gets its value back: dim data, not a hole.
            drop_z0, drop_z1, drop, values = dropped
            block = np.array(assembly[drop_z0:drop_z1, dst_y0:dst_y1, dst_x0:dst_x1], dtype=np.float32)
            empty = block[drop] <= args.blend_tissue_threshold
            if empty.any():
                restored = block[drop]
                restored[empty] = values[empty]
                block[drop] = restored
                assembly[drop_z0:drop_z1, dst_y0:dst_y1, dst_x0:dst_x1] = block
            n_lost_voxels += int(drop.sum() - empty.sum())
            n_lost_kept += int(empty.sum())
            del dropped, drop, values, block

        if depth_trends:
            lost_below = np.full((out_ny, out_nx), np.inf, dtype=np.float32)
            if lost_end is not None:
                lost_below[dst_y0:dst_y1, dst_x0:dst_x1] = np.where(lost_end > 0, slab_top + slab_planes - lost_end, np.inf)

        z_cursor = z_end
        slab_z_starts.append(int(z_start))

        logger.debug("  Slice %s: z=[%s:%s], xy=[%s:%s, %s:%s]", slice_id, z_start, z_end, dst_y0, dst_y1, dst_x0, dst_x1)

    prepare_pool.shutdown()
    if args.surface_handover_planes > 0:
        logger.info("Kept the slab above on %s voxels where the incoming slab was still above its surface", n_surface_voxels)
    if n_surface_joints:
        logger.info("Made %s joints at the tissue surface of each A-line (slabs kept from the window top)", n_surface_joints)
    if joint_level_rms:
        logger.info(
            "Levelled %s joints (%s on the fine scale): brightness difference in the overlap, rms over cells, "
            "median %.1f %% (largest %.1f %%)",
            len(joint_level_rms),
            n_fine_joints,
            100.0 * float(np.median(joint_level_rms)),
            100.0 * float(np.max(joint_level_rms)),
        )
    if n_profile_joints:
        logger.info(
            "Lifted the slab above along its own profile at %s joints; "
            "%s voxels lifted by more than %.1f were taken out next to the incoming slab",
            n_profile_joints,
            n_overlifted,
            args.joint_profile_drop_lift,
        )
    if depth_trends:
        logger.info(
            "Replaced %s voxels at the end of slabs that had lost their signal; %s more had nothing to replace them",
            n_lost_voxels,
            n_lost_kept,
        )
    if args.fill_joint_gap_planes > 0:
        logger.info("Filled %s voxels in joint gaps of at most %s planes", n_joint_gap_voxels, args.fill_joint_gap_planes)

    # Build per-slice stacking decisions (also fed into the metrics collector)
    decisions = []
    for match in z_matches:
        sid = match["moving_id"]
        has_tfm = sid in registration_transforms and registration_transforms[sid] is not None
        conf = registration_transforms[sid][3] if has_tfm else None
        # Determine overlap source.  The correlation branch reports
        # "correlation_fallback" when the measured NCC was below
        # `z_overlap_min_corr` and the script reverted to the slicing-interval
        # estimate -- so the CSV preserves the measured `correlation` value
        # while still flagging which pairs were not trusted.
        if args.use_expected_overlap:
            overlap_src = "structure" if sid in measured_z_steps else "expected"
        elif has_tfm:
            overlap_src = "registration"
        elif match.get("correlation_fallback_used"):
            overlap_src = "correlation_fallback"
        else:
            overlap_src = "correlation"
        decisions.append(
            {
                "slice_id": sid,
                "fixed_id": match["fixed_id"],
                "transform_loaded": has_tfm,
                "transform_source": "manual" if sid in manual_override_ids else "automated",
                "manual_override": sid in manual_override_ids,
                "confidence": round(conf, 4) if conf is not None else "",
                "overlap_source": overlap_src,
                "overlap_voxels": match["overlap_voxels"],
                "blend_overlap_voxels": match.get("blend_overlap_voxels", match["overlap_voxels"]),
                "correlation": round(match["correlation"], 4),
                # The depth match of the joint: the step between the two cut faces that was
                # applied, why it was not measured when it was not, and the line the planes lie on.
                "moving_z_start": match.get("moving_z_start", 0) or 0,
                **{
                    key: z_step_details.get(sid, {}).get(key, "")
                    for key in (
                        "z_step",
                        "z_step_reason",
                        "z_step_slope",
                        "z_step_residual",
                        "z_step_score",
                        "z_step_shift_px",
                    )
                },
                "signal_lost": sid in lost_slices,
            }
        )
    decisions_df = pd.DataFrame(decisions)
    if args.output_stacking_decisions:
        decisions_df.to_csv(args.output_stacking_decisions, index=False)
        logger.info("Stacking decisions saved to %s", args.output_stacking_decisions)

    if args.slice_config_out:
        if not args.slice_config or not Path(args.slice_config).exists():
            p.error("--slice_config_out needs --slice_config")
        left_out = {match["moving_id"]: int(match.get("moving_z_start", 0) or 0) for match in z_matches}
        slice_config_io.stamp_many(
            Path(args.slice_config),
            Path(args.slice_config_out),
            {
                sid: {
                    "depth_step_planes": int(step),
                    "depth_step_source": source,
                    "depth_planes_left_out": left_out.get(sid, 0),
                }
                for sid, (step, source) in depth_trace.items()
            },
        )
        logger.info("Slice config with the depth of %s slabs saved to %s", len(depth_trace), args.slice_config_out)

    # Remove the depth trend inside each slab. Does not move tissue.
    if args.local_depth_gain:
        report("stack", "removing the depth trend inside the slabs")
        depth_rms = apply_local_depth_gain(
            volume if volume is not None else output.zarray,
            slab_z_starts,
            threshold=args.blend_tissue_threshold,
            half_window=args.local_depth_gain_slabs,
        )
        logger.info("Removed the depth trend inside the slabs (rms %.1f %%)", 100.0 * depth_rms)

    if args.notch_slice_seams:
        period = apply_seam_notch(volume if volume is not None else output.zarray)
        logger.info("Notched slice seams (period %.1f voxels)", period)

    if volume is not None:
        report("stack", "writing the volume")
        output[:] = volume

    # Finalize with pyramid
    logger.info("Generating pyramid levels...")
    report("stack", "building the pyramid")
    output.finalize(
        first_res,
        target_resolutions_um=args.pyramid_resolutions,
        make_isotropic=args.make_isotropic,
        use_gpu=args.use_gpu,
        source=volume,
    )

    write_slab_z_starts(output_path, slab_z_starts, int(output_shape[0]))

    # Collect metrics
    z_offsets = np.array([m["overlap_voxels"] for m in z_matches])
    z_matches_df = pd.DataFrame(z_matches)
    collect_stack_metrics(
        output_shape=output_shape,
        z_offsets=z_offsets,
        num_slices=len(available_ids),
        resolution=list(first_res),
        output_path=output_path,
        blend_enabled=args.blend,
        normalize_enabled=False,
        z_matches_df=z_matches_df,
        decisions_df=decisions_df,
    )

    logger.info("Done! Output saved to %s", output_path)


if __name__ == "__main__":
    main()
