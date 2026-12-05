# Reconstruction Tuning — Quick Reference

Cheat sheet for tuning the 3D reconstruction pipeline. Assumes you know what
the stages do. For background and recipes, see the full {doc}`Reconstruction
Parameter Tuning Guide <RECONSTRUCTION_TUNING>`.

Setting up a new subject from scratch? Start with
{doc}`Subject-Specific Reconstruction Tuning <SUBJECT_TUNING>` — the
step-by-step workflow (template → `linum-suggest-params` → upstream gates
1-5 → downstream tuning) this cheat sheet supports.

---

## Profiles first

| Profile | When to use |
|---|---|
| `-profile conservative` | Default starting point. Motor-XY + rotation-only. |
| `-profile aggressive` | Registration is reliable; want full pairwise corrections. |
| `-profile minimal` | Motor-only. Registration consistently fails. |

---

## Symptom → fix

| Symptom | First parameters to try |
|---|---|
| Seams within a slice | `stitch_overlap_fraction` (match acquisition); `stitch_blending_method='diffusion'`; raise `max_blend_refinement_px` |
| Per-slice stitch transform jitter | `stitch_global_transform=true` |
| One/two bad slices contaminating neighbours | Mark them `use=false` in `slice_config.csv` |
| Large XY jump at specific slices | Check `shifts_xy.csv`; `detect_rehoming=true`; `common_space_refine_unreliable=true` |
| Repeating large XY steps near tile-FOV multiples (legacy data) | `tile_fov_mm=<acquisition_fov_mm>`, `tile_fov_tolerance=0.05` |
| Image refinement producing wild values | `common_space_refine_max_discrepancy_px=50`, `common_space_refine_min_correlation=0.15` |
| Single-slice gap visible in Z | `interpolate_missing_slices=true` (default); lower `interpolation_min_overlap_correlation` if zmorph keeps falling back |
| Slice-to-slice rotation in oblique samples | `registration_transform='euler'`, raise `registration_max_rotation` (e.g. 35.0) |
| Sudden tilt/jump at one slice | Check `output/stack/stacking_decisions.csv` for `transform_loaded=False`; tighten `load_transform_max_rotation` (e.g. 4.0) |
| Slow XY drift across many slices | Raise `stack_translation_smooth_sigma` (3→5); set `stack_max_cumulative_drift_px=0` |
| Optimizer-boundary translation hits | Keep `skip_warning_transforms=true`; **don't** zero them via `stack_max_pairwise_translation` unless they're clearly worse than zero |
| Visible inter-slice intensity steps | `correct_bias_field=true`, `bias_histogram_match_per_zplane=true`, `bias_zprofile_smooth_sigma=2.0` (raise to 4 if persists) |
| N4 punching black stripes in overlap / orthogonal views | `bias_zero_mask_mode='silhouette'` (keep `bias_zero_outside_mask=true`) |
| Rectangular holes or a stepped outline at the brain edge in orthogonal views | `bias_mask_threshold_scale=0.3`, `bias_zero_mask_mode='section_outline'` |
| Specks or bubbles left around the brain | `bias_mask_min_component_fraction=0.001` |
| Loose tissue or a slab rim attached to the brain | `bias_mask_opening_px=10` |
| One band per slab in the side views, stronger in white matter than in grey | `stack_local_depth_gain=true` (default), `stack_notch_seams=false` |
| A dark band a few planes thick at the top of every slab, and whole slabs brighter or darker than their neighbours, that the settings above leave | `stack_slab_depth_trend=true` with `bias_slab_gain=false` (measures the depth trend and the slab gains on the slabs before they are joined) |
| Thin structures soft or broken along the slicing axis | `stack_notch_seams=false` |
| Broad bands at the slab joints that remain in the side views | `bias_band_sigma_px=240` |
| Some slabs brighter or darker than their neighbours | `bias_slab_gain=true`, `bias_zprofile_equalize=false` |
| Brains on different intensity scales | the same `bias_target_tissue_level` for all |
| White matter brighter on one side of a joint, grey level the same (sample height changed between slabs) | `compensate_attenuation_calibrate_strength=true` |
| Breaks in structures at joints, or a stack that is too short (the surface found by the interface crop moves from slab to slab, a cut thicker or thinner than the interval, a wedge slab) | `stack_z_step_from_structure=true` |
| Dim planes at the top of slabs on one side, or one slab darker on one side after the sample was re-levelled (tilted cut face) | `crop_interface_flatten_tilt=true` |
| Thin dark line at joints where the cut face is tilted or uneven | `stack_mask_above_surface_planes=12` |
| Thin dark lines at joints that fade out away from a tissue edge, with solid tissue in the slab above (the incoming slab's surface lies lower there and its first planes are dim) | `stack_surface_handover_planes=12` |
| A dark band with black holes under the first planes of one slab, where the slab above shows tissue (the slab has lost its signal below its top: sub-18 z21, z23, z25) | `signal_lost=true` for those slices in `slice_config.csv` (needs `stack_surface_handover_planes`) |
| A band at every joint that changes from place to place, darker under bright structures (what the depth corrections left in each slab) | `stack_joint_level_planes=10` |
| Notched tissue outline and dark dots at every joint | `stack_fill_joint_gap_planes=6` |
| White matter that goes dark towards the end of every slab, a ladder of dark rungs along a bundle, with `stack_slab_depth_trend` and `stack_joint_level_planes` on (the fade of a slab differs from that of its neighbours) | `stack_joint_profile_lift=true` |
| Bright hard-edged patches in white matter deep in a slab | `compensate_attenuation_lateral_footprint=true` with `compensate_attenuation_lateral_sigma>0` |
| A hard-edged region inside the tissue that is brighter than the tissue around it over the whole depth of a slab; the attenuation log says "Too little tissue to calibrate" | `compensate_attenuation_tissue_mask='column'` |
| Some slabs fall off quickly with depth and others are flat (seen in the side views of single slabs) | `compensate_psf_method='pooled'` |
| Bias correction over-flattening tissue | Lower `bias_strength` (1.0 → 0.7) |
| Atlas overlay rotated 90° / flipped | `ras_orientation_preview=true`, then tune `ras_input_orientation` and `ras_initial_rotation` |

---

## Per-stage quick tables

### Tile stitching
| Param | Default | Lever |
|---|---|---|
| `use_motor_positions_for_stitching` | `true` | Keep on. |
| `stitch_overlap_fraction` | `0.2` | Must match acquisition. |
| `stitch_blending_method` | `'diffusion'` | `'none'` to debug seams. |
| `stitch_global_transform` | `false` | Pool affine across slices. |

### Common-space alignment
| Param | Default | Lever |
|---|---|---|
| `detect_rehoming` | `false` | Keep off: steps of the mosaic origin are real moves of the slab image. |
| `rehoming_max_shift_mm` | `0.5` | Lower to catch smaller glitches. |
| `tile_fov_mm` | `null` | Set only for legacy shift CSVs with FOV-multiple jumps. |
| `common_space_refine_unreliable` | `false` | Image-based fallback for `reliable=0` shifts. |
| `common_space_refine_max_discrepancy_px` | `0` | Recommended `50` to gate wild image estimates. |
| `common_space_refine_min_correlation` | `0.0` | Recommended `0.15`–`0.3`. |

### Pairwise registration
| Param | Default | Lever |
|---|---|---|
| `registration_transform` | `'euler'` | `'translation'` if no rotation expected. |
| `registration_max_rotation` | `5.0` | Raise for oblique samples (e.g. 35.0). |
| `registration_max_translation` | `200.0` | Keep large; not the actual applied bound. |

### Stacking
| Param | Default | Lever |
|---|---|---|
| `apply_pairwise_transforms` | `true` | `false` for motor-only. |
| `apply_rotation_only` | `false` | `true` (conservative): keep XY from motor. |
| `skip_warning_transforms` | `true` | **Keep on.** Disabling causes Z errors. |
| `skip_error_transforms` | `true` | **Keep on.** |
| `max_rotation_deg` | `5.0` | Clamp applied rotation. |
| `load_transform_max_rotation` | `0.0` | Tighten gate (e.g. 4.0) for noisy pairwise rotations. |
| `stack_accumulate_translations` | `true` | Cumulative canvas offsets. |
| `stack_translation_smooth_sigma` | `3.0` | Higher = smoother accumulated drift. |
| `stack_max_cumulative_drift_px` | `50` | Set `0` to disable cap (recommended). |
| `stack_max_pairwise_translation` | `0` | Set `0` to disable boundary zeroing (recommended). |
| `stack_smooth_window` | `5` | Moving avg over rotations. |
| `transform_confidence_high` | `0.6` | Full transform threshold. |
| `transform_confidence_low` | `0.3` | Skip threshold. Between = rotation-only. |

### Bias correction
| Param | Default | Lever |
|---|---|---|
| `correct_bias_field` | `false` | N4 switch. Agarose zeroing still runs if `bias_zero_outside_mask=true`. |
| `bias_mode` | `'two_pass'` | `'per_section'` if per-slice issues only. |
| `bias_strength` | `1.0` | Lower if over-flattening. |
| `bias_histogram_match_per_zplane` | `true` | Keep on. |
| `bias_zprofile_smooth_sigma` | `2.0` | Range 2–4. |
| `bias_tissue_threshold` | `0.005` | Lower if tissue mistaken for bg. |
| `bias_zero_outside_mask` | `true` | Master switch for agarose zeroing. Keep on. Runs with N4 off (`mask_only`). |
| `bias_zero_mask_mode` | `'section'` | `'silhouette'` keeps dim overlap; use it for atlas registration. |
| `bias_zero_mask_dilate_px` | `0` | Extra XY margin on the silhouette (e.g. 8). |

### Atlas registration
| Param | Default | Lever |
|---|---|---|
| `align_to_ras_enabled` | `false` | Master switch. |
| `allen_resolution` | `25` | Atlas µm. |
| `allen_registration_level` | `2` | Higher = faster, coarser. |
| `ras_input_orientation` | `''` | 3-letter code (e.g. `'PIR'`). |
| `ras_initial_rotation` | `''` | `"Rx Ry Rz"` deg hint. |
| `ras_max_rotation_deg` | `''` | Rotation limit (deg) before a result is rejected; default 40, raise for compound cuts. |
| `ras_orientation_preview` | `false` | Turn on while tuning orientation. |

---

## Upstream-first diagnostic checklist

Run in order. **Do not tune downstream parameters until all steps pass.**

1. **Raw shifts** — `{input}/shifts_xy.csv`: no `x_shift_mm`/`y_shift_mm` step > 0.5 mm without a tile-FOV explanation
2. **Rehoming** — `output/detect_rehoming_events/shifts_xy_clean.csv`: `reliable=0` rows handled (e.g. `common_space_refine_unreliable=true`)
3. **Common space** — `output/common_space_previews/*.png`: no slice-to-slice XY jumps
4. **Pairwise** — `output/register_pairwise/*_metrics.json`: no unexplained `mag` > 100 px
5. **Stack** — `output/stack/stacking_decisions.csv`: no `transform_loaded=False` gaps
6. **Proceed** — tune `bias_*`, `align_to_ras_*` only after steps 1–5 pass

---

## Diagnostic file map

| File | What to look at |
|---|---|
| `output/common_space_previews/*.png` | Per-slice XY/XZ/YZ — most artifacts visible here. |
| `output/stack/stacking_decisions.csv` | `transform_loaded` flags, applied rotations/translations. |
| `output/stack/z_matches.csv` | Z-overlap correlation per pair. |
| `output/register_pairwise/*_metrics.json` | Per-pair `mag`, `rotation`, `overall_status`, `z_correlation`. |
| `output/detect_rehoming_events/shifts_xy_clean.csv` | Corrected shifts; `reliable` column. |
| `shifts_xy.csv` | Raw motor steps (`x_shift_mm`, `y_shift_mm`). Steps > 0.5mm are suspect. |

---

## Rerun cascade rules

A change to a parameter invalidates that stage and all downstream stages.
Use `-resume` — Nextflow caches everything upstream automatically.

| Change to | Re-runs from |
|---|---|
| `detect_rehoming`, `tile_fov_mm` | `detect_rehoming` → all downstream |
| `common_space_*` | `common_space` → all downstream |
| `registration_*` | `register_pairwise` → all downstream |
| `apply_*`, `stack_*`, `load_transform_*`, `transform_confidence_*` | `stack` → all downstream |
| `bias_*`, `correct_bias_field` | `correct_bias_field` → atlas |
| `align_to_ras_*`, `allen_*`, `ras_*` | `align_to_ras` only |
| `stitch_*`, `use_motor_positions_for_stitching` | `stitch_3d_with_refinement` → all downstream |
| `fix_focal_*`, `fix_illumination*`, `normalize*` | respective preprocess process → all downstream |

### Code-change invalidation

| Code change in | Re-run from |
|---|---|
| `detect_rehoming` script/library | `detect_rehoming_events` → all downstream |
| `common_space` / shift alignment code | `plan_common_space` → all downstream |
| Pairwise registration code | `register_pairwise` → all downstream |
| Stacking code | `stack` → all downstream |
| Bias correction code | `correct_bias_field` → `align_to_ras` |
| Atlas registration code | `align_to_ras` only |

Always use `-resume`. Upstream cached tasks reuse automatically when the Nextflow task hash is unchanged. Config changes only invalidate a stage when they alter that process's inputs or script.
