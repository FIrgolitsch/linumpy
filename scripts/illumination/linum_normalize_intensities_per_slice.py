#!/usr/bin/env python3
"""
Normalize intensities of an ome.zarr volume along the z axis.

Intensities for each z are rescaled between the minimum value inside agarose and the value
defined by the `percentile_max` argument.

GPU acceleration is used when available (--use_gpu, default on) for the
Gaussian filtering and Otsu thresholding steps. Falls back to CPU automatically
if no GPU is detected.
"""

# Configure thread limits before numpy/scipy imports
import linumpy.config.threads  # noqa: F401

import argparse
from typing import Any

import dask.array as da
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold

from linumpy.gpu import GPU_AVAILABLE, print_gpu_info
from linumpy.gpu.array_ops import threshold_otsu
from linumpy.gpu.morphology import gaussian_filter
from linumpy.intensity.normalization import normalize_volume
from linumpy.io.zarr import read_omezarr, save_omezarr
from linumpy.metrics import collect_normalization_metrics


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("in_image", help="Input image.")
    p.add_argument("out_image", help="Output image.")
    p.add_argument(
        "--percentile_max", type=float, default=99.9, help="Values above the ith percentile will be clipped. [%(default)s]"
    )
    p.add_argument("--sigma", type=float, default=1.0, help="Smoothing sigma for estimating the agarose mask. [%(default)s]")
    p.add_argument("--use_gpu", default=True, action=argparse.BooleanOptionalAction, help="Use GPU acceleration if available.")
    p.add_argument("--verbose", action="store_true", help="Print GPU information.")
    p.add_argument("--n_levels", type=int, default=3, help="Number of levels in pyramid representation. [%(default)s]")
    p.add_argument(
        "--face_above_window",
        action="store_true",
        help="The cut face of this slab is above the depth window (face_above_window in\n"
        "slice_config.csv): the tissue is brightest in the first planes and falls below the\n"
        "agarose level deeper down. The section is outlined on the first planes (and on the\n"
        "whole depth, for an uncut surface that lies deeper in the window), the dim tissue\n"
        "inside the outline is kept and everything outside it is set to 0.",
    )
    p.add_argument(
        "--keep_dim_tissue",
        action="store_true",
        help="Part of the tissue of this slab is darker than the agarose (keep_dim_tissue in\n"
        "slice_config.csv). The section is outlined as with --face_above_window, the dim\n"
        "tissue inside the outline is kept and everything outside it is set to 0.",
    )
    p.add_argument(
        "--outline_planes",
        type=int,
        default=15,
        help="With an outlined section: number of first planes in the outline of the section. [%(default)s]",
    )
    p.add_argument(
        "--outline_margin",
        type=float,
        default=1.2,
        help="With an outlined section: the outline grows from the bright tissue into the columns\n"
        "next to it that are brighter than this many times the agarose level. 0 keeps the\n"
        "outline at the Otsu threshold. [%(default)s]",
    )
    return p


def get_agarose_mask(vol: Any, smoothing_sigma: float, use_gpu: bool = True) -> Any:
    """Compute agarose mask using GPU-accelerated Gaussian filter and Otsu threshold."""
    reference = np.mean(vol, axis=0)
    reference_smooth = gaussian_filter(reference, sigma=smoothing_sigma, use_gpu=use_gpu)
    threshold = threshold_otsu(reference_smooth[reference > 0], use_gpu=use_gpu)
    agarose_mask = np.logical_and(reference_smooth < threshold, reference > 0)
    return agarose_mask, float(threshold)


def get_section_mask(
    vol: Any, smoothing_sigma: float, n_planes: int, margin: float = 1.2, use_gpu: bool = True
) -> tuple[Any, Any, float]:
    """Outline the section of a slab without a cut face in its window; return (section mask, agarose mask, threshold).

    Where the tissue starts above the window, the first planes are its
    shallowest tissue, far brighter than the agarose; the mean over all planes
    is not, because the deeper tissue is dimmer than the agarose. Where an uncut
    surface lies deeper in the window, the first planes are empty and the mean
    over all planes shows the tissue. The outline is taken on the brighter of
    the two in every column. Gaps in it are closed and holes filled.

    The Otsu threshold separates the brightest tissue from the rest, and dim
    tissue of the same section falls under it. The agarose level is narrow (the
    most frequent value under the threshold), so the outline grows from the
    bright tissue into every connected column above ``margin`` times that
    level.
    """
    footprint = np.mean(vol, axis=0) > 0
    reference = np.maximum(np.mean(vol[: max(1, n_planes)], axis=0), np.mean(vol, axis=0))
    reference_smooth = np.asarray(gaussian_filter(reference, sigma=smoothing_sigma, use_gpu=use_gpu))
    threshold = float(threshold_otsu(reference_smooth[footprint], use_gpu=use_gpu))
    section = np.logical_and(reference_smooth >= threshold, footprint)
    below = reference_smooth[np.logical_and(footprint, ~section)]
    if margin > 0 and below.size:
        counts, edges = np.histogram(below, bins=200)
        peak = int(np.argmax(counts))
        agarose_level = float(edges[peak] + edges[peak + 1]) / 2.0
        low = min(threshold, margin * agarose_level)
        section = np.logical_and(apply_hysteresis_threshold(reference_smooth, low, threshold), footprint)
    section = ndi.binary_fill_holes(np.logical_or(ndi.binary_closing(section, iterations=5), section))
    return section, np.logical_and(footprint, ~section), threshold


def main() -> None:
    """Run function."""
    parser = _build_arg_parser()
    args = parser.parse_args()

    use_gpu = args.use_gpu and GPU_AVAILABLE

    if args.verbose:
        print_gpu_info()
        print(f"Using GPU: {use_gpu}")
        if args.use_gpu and not GPU_AVAILABLE:
            print("GPU requested but not available, falling back to CPU")

    vol, res = read_omezarr(args.in_image, level=0)
    vol_data = vol[:]

    if args.face_above_window or args.keep_dim_tissue:
        section_mask, agarose_mask, otsu_threshold = get_section_mask(
            vol_data, args.sigma, args.outline_planes, args.outline_margin, use_gpu=use_gpu
        )
        reason = "Cut face above the window" if args.face_above_window else "Dim tissue kept"
        print(
            f"{reason}: section outlined on the first {args.outline_planes} planes and the whole depth, "
            f"{int(section_mask.sum())} of {section_mask.size} columns are tissue"
        )
        vol_normalized, background_thresholds = normalize_volume(
            vol_data, agarose_mask, args.percentile_max, tissue_mask=section_mask
        )
    else:
        agarose_mask, otsu_threshold = get_agarose_mask(vol_data, args.sigma, use_gpu=use_gpu)
        vol_normalized, background_thresholds = normalize_volume(vol_data, agarose_mask, args.percentile_max)

    save_omezarr(da.from_array(vol_normalized), args.out_image, res, n_levels=args.n_levels)

    collect_normalization_metrics(
        vol_normalized=vol_normalized,
        agarose_mask=agarose_mask,
        otsu_threshold=otsu_threshold,
        background_thresholds=background_thresholds,
        output_path=args.out_image,
        input_path=args.in_image,
        params={
            "percentile_max": args.percentile_max,
            "sigma": args.sigma,
            "use_gpu": use_gpu,
        },
    )


if __name__ == "__main__":
    main()
