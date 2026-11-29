"""A small made-up run in the layout of a published output folder, for the report tests."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

N_SLICES = 12
SHALLOW = 5  # the slab whose surface sits at the top of the window
UNMEASURED = 8  # the joint into this slab is stacked at the slicing interval
FAR = 6  # the joint into this slab lies far from the interval


def _metrics(path: Path, step: str, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "step_name": step,
        "overall_status": "error",  # the report ignores these statuses
        "metrics": {name: {"value": value, "status": "error"} for name, value in values.items()},
        "warnings": [],
        "errors": ["made up"],
    }
    path.write_text(json.dumps(body))


def _png(path: Path, size: tuple[int, int] = (480, 320)) -> None:
    """Write a small picture with some structure: a ramp, so that it compresses like a preview does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ramp = np.linspace(0, 255, size[0], dtype=np.uint8)[None, :].repeat(size[1], axis=0)
    Image.fromarray(np.dstack([ramp, ramp[::-1], ramp, np.full_like(ramp, 255)]), "RGBA").save(path, compress_level=1)


def make_run(root: Path, subject: str = "sub-99", staged: bool = False) -> Path:
    """Write a made-up run under ``root`` and return ``root``.

    With ``staged`` the files of the first steps lie in ``<process>/`` as the
    report process of the workflow stages them; otherwise in ``NN/<process>/``
    as the pipeline publishes them.
    """
    ids = list(range(1, N_SLICES + 1))
    for sid in ids:
        z = f"z{sid:02d}"
        illum = root / "fix_illumination_basic" if staged else root / f"{sid:02d}" / "fix_illumination_basic"
        _metrics(illum / f"{z}_metrics.json", "fix_illumination_basic", {"seam_pearson": 0.45 + 0.001 * sid, "seam_l1": 0.18})
        _png(illum / f"{z}_diagnostic.png" if staged else illum / "diagnostics" / f"{z}_diagnostic.png", (120, 90))
        _metrics(
            root / "stitch_3d_with_refinement" / f"slice_{z}_stitch_3d.ome_metrics.json",
            "stitch_3d_refined",
            {"num_tiles": 300, "mean_refinement": 2.6 + 0.01 * sid, "max_refinement": 9.0, "clamped_pairs": 0},
        )
        _metrics(
            root / "beam_profile_correction" / f"slice_{z}_axial_corr.ome_metrics.json",
            "psf_compensation",
            {"psf_peak_depth": 14, "agarose_coverage": 0.35},
        )
        surface = 3 if sid == SHALLOW else 9 + sid % 3
        _metrics(
            root / "crop_interface" / f"slice_{z}_crop_interface.ome_metrics.json",
            "crop_interface",
            {"detected_interface_depth": surface, "output_shape": [44, 100, 80], "padding_needed": True},
        )
        _metrics(
            root / "normalize" / f"slice_{z}_normalize.ome_metrics.json",
            "normalize_intensities",
            {"agarose_coverage": 0.35 + 0.002 * sid, "mean_background": 4.8 + 0.01 * sid, "std_background": 0.45},
        )
        profile = [1.0 + 3.0 * np.exp(-((plane - (4 if sid == SHALLOW else 12)) ** 2) / 40.0) for plane in range(50)]
        (root / "estimate_beam_profile").mkdir(parents=True, exist_ok=True)
        (root / "estimate_beam_profile" / f"slice_{z}_beam_profile.json").write_text(
            json.dumps({"profile": profile, "tissue_face": surface, "agarose_face": surface + 2, "coverage": 0.35})
        )
        _png(root / "previews" / "stitched_slices" / f"slice_{z}_stitched.png")
        _png(root / "common_space_previews" / f"slice_{z}_preview.png")

    (root / "beam_profile_correction" / "pooled_beam_profile.json").write_text(
        json.dumps({"depth": list(range(50)), "divisor": [2.0] * 50, "n_used": N_SLICES, "n_excluded": 0, "excluded": []})
    )
    (root / "estimate_global_transform").mkdir(parents=True, exist_ok=True)
    (root / "estimate_global_transform" / "global_affine.json").write_text(
        json.dumps(
            {
                "transform": [[58.0, 1.8], [-1.9, 58.7]],
                "n_pairs_used": 2048,
                "n_pairs_pooled_total": 16080,
                "displacement_model": {"theta_deg": -1.79, "Ox_fraction": 0.217, "Oy_fraction": 0.227},
            }
        )
    )
    (root / "plan_common_space").mkdir(parents=True, exist_ok=True)
    with (root / "plan_common_space" / "common_space_plan.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["slice_id", "filename", "shift_x_px", "shift_y_px", "height", "width"])
        for sid in ids:
            writer.writerow([sid, f"slice_z{sid:02d}_normalize.ome.zarr", 100 + 3 * sid, 50 + 2 * sid, 100, 80])
    _metrics(
        root / "plan_common_space" / "common_space_alignment_metrics.json",
        "common_space_alignment",
        {"n_selected_slices": N_SLICES},
    )
    (root / "estimate_slab_slant").mkdir(parents=True, exist_ok=True)
    (root / "estimate_slab_slant" / "slab_slant.json").write_text(
        json.dumps(
            {
                "used": True,
                "n_joints": N_SLICES - 1,
                "slant_x_px_per_plane": 0.04,
                "slant_y_px_per_plane": -0.02,
                "joints": [{"fixed_id": a, "moving_id": a + 1, "shift_x_px": 0.8, "shift_y_px": -0.4} for a in ids[:-1]],
            }
        )
    )
    stack = root / "stack"
    stack.mkdir(parents=True, exist_ok=True)
    with (stack / "z_matches.csv").open("w", newline="") as zm, (stack / "stacking_decisions.csv").open("w", newline="") as sd:
        matches, decisions = csv.writer(zm), csv.writer(sd)
        matches.writerow(["fixed_id", "moving_id", "overlap_voxels", "blend_overlap_voxels", "moving_z_start", "correlation"])
        decisions.writerow(["slice_id", "fixed_id", "manual_override", "overlap_source", "overlap_voxels", "correlation"])
        for sid in ids[1:]:
            step = 32 if sid == FAR else 20
            overlap = 44 - step
            source = "expected" if sid == UNMEASURED else "structure"
            matches.writerow([sid - 1, sid, overlap, overlap, 0, 0.0 if sid == UNMEASURED else 0.5])
            decisions.writerow([sid, sid - 1, False, source, overlap, 0.0 if sid == UNMEASURED else 0.5])
            _metrics(
                root / "register_pairwise" / f"slice_z{sid:02d}_normalize" / "pairwise_registration_metrics.json",
                "pairwise_registration",
                {"translation_x": 0.5, "translation_y": -0.5, "translation_magnitude": 0.7, "z_correlation": 0.8},
            )
    _metrics(
        stack / f"{subject}.ome_metrics.json",
        "stack_slices",
        {"output_shape": [260, 100, 80], "resolution": [0.01, 0.01, 0.01], "num_slices": N_SLICES},
    )
    for name in (f"{subject}.png", f"{subject}_annotated.png"):
        _png(root / "correct_bias_field" / name, (600, 350))
    _png(root / "align_to_ras" / f"{subject}_ras_preview.png", (300, 300))
    (root / "align_to_ras" / f"{subject}_ras_transform.tfm").write_text(
        "#Insight Transform File V1.0\n#Transform 0\nTransform: Euler3DTransform_double_3_3\n"
        "Parameters: 0.1 -0.2 0.3 1.5 -0.5 2\nFixedParameters: 5 6 4 0\n"
    )
    (root / "README").mkdir(parents=True, exist_ok=True)
    (root / "README" / "readme.txt").write_text(
        "3D reconstruction pipeline\n\n[Params]\n [input:/data/in/,\n output:/data/out/,\n resolution:10,\n"
        " registration_slicing_interval_mm:0.200,\n stack_z_step_search_vox:16,\n made_up_setting:1,\n"
        " align_to_ras_enabled:true]\n\n[Command-line]\nnextflow run reconst.nf -resume\n\n"
        "[Configuration files]\n [/pipe/nextflow.config,\n /data/nextflow.config]\n"
    )
    (root / "pipeline_info").mkdir(parents=True, exist_ok=True)
    (root / "pipeline_info" / "trace.txt").write_text(
        "task_id\thash\tprocess\ttag\tname\tstatus\texit\tsubmit\tduration\trealtime\t%cpu\tpeak_rss\n"
        "1\taa/111111\tnormalize\t-\tnormalize (1)\tCACHED\t0\t2026-01-01 10:00:00.000\t1m\t58s\t100%\t1 GB\n"
        "2\tbb/222222\tstack\t-\tstack\tCOMPLETED\t0\t2026-01-02 10:00:00.000\t4m 50s\t4m 49s\t900%\t30 GB\n"
        "3\tcc/333333\talign_to_ras\t-\talign_to_ras (1)\tCOMPLETED\t0\t2026-01-02 10:05:00.000\t1m 2s\t1m\t800%\t90 GB\n"
    )
    return root


def write_pipeline_config(path: Path) -> Path:
    """Write a made-up pipeline configuration with the default of three parameters."""
    path.write_text(
        "params {\n"
        "    resolution = 10            // Voxel size of the reconstruction (µm)\n"
        "    stack_z_step_search_vox = 12   // Planes searched around the slicing interval\n"
        "    align_to_ras_enabled = false   // Enable Allen atlas registration\n"
        "    registration_slicing_interval_mm = 0.200\n"
        "}\n\nprocess {\n    cpus = 1\n}\n"
    )
    return path
