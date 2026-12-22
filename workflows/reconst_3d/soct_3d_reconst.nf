#!/usr/bin/env nextflow
nextflow.enable.dsl = 2

/*
 * 3D RECONSTRUCTION PIPELINE FOR SERIAL OCT DATA
 *
 * Input:  Directory containing mosaic_grid*.ome.zarr files + shifts_xy.csv
 * Output: 3D OME-Zarr volume with multi-resolution pyramid
 *
 * Channel patterns and authoring conventions: docs/NEXTFLOW_WORKFLOWS.md
 *
 * Helper functions (slice ID parsing, path utilities, CLI flag builders, stack
 * option builders) live in ./lib/Helpers.groovy and are auto-loaded by
 * Nextflow. Call sites use the `Helpers.` prefix.
 */

// =============================================================================
// SUB-WORKFLOW INCLUDES
// =============================================================================

// Diagnostic processes (analyze_rotation_drift, stitch_motor_only, stitch_refined,
// compare_stitching, stack_motor_only, analyze_acquisition_rotation) live in
// ./diagnostics.nf and are gated below by `params.diagnostic_mode` and
// per-stage flags.
include {
    analyze_rotation_drift ;
    stitch_motor_only ;
    stitch_refined ;
    compare_stitching ;
    stack_motor_only ;
    analyze_acquisition_rotation
} from './diagnostics.nf'

// =============================================================================
// MAIN WORKFLOW
// =============================================================================

workflow {
    README()

    def inputDir = Helpers.normalizePath(params.input)
    def subject_name = Helpers.resolveSubjectName(inputDir, params.subject_name)

    def resLabel   = params.resolution > 0 ? "${params.resolution} µm/px" : 'skip'
    def illumLabel = params.fix_illum_enabled ? 'linum-basic' : 'disabled'
    def rehomLabel = params.detect_rehoming
        ? (params.tile_fov_mm ? "enabled (tile_fov=${params.tile_fov_mm} mm)" : 'enabled')
        : 'disabled'
    def biasLabel  = params.correct_bias_field
        ? "enabled (mode=${params.bias_mode}, zero_mask=${params.bias_zero_mask_mode})"
        : (params.bias_zero_outside_mask
            ? "mask_only (zero_mask=${params.bias_zero_mask_mode}, N4 off)"
            : 'disabled')
    def manualLabel = (params.refine_manual_transforms && params.manual_transforms_dir)
        ? "${params.manual_transforms_dir}"
        : 'disabled'

    // Pre-compute slice info for the banner (synchronous file I/O)
    def slice_config_path = params.slice_config ?: Helpers.joinPath(inputDir, "slice_config.csv")
    def slicesToUse = null
    def sliceConfigLabel = 'none'
    if (file(slice_config_path).exists()) {
        def parsed = Helpers.parseSliceConfig(slice_config_path)
        slicesToUse = parsed.use
        def total = slicesToUse.size() + parsed.excluded.size()
        sliceConfigLabel = "${slice_config_path} (${total} entries: ${slicesToUse.size()} included, ${parsed.excluded.size()} excluded)"
        // Slabs whose cut face is above the depth window (face_above_window): the crop and the
        // normalisation of those slices get their own option.
        def faceAbove = Helpers.sliceConfigFlagged(slice_config_path, 'face_above_window')
        Helpers.setFaceAboveWindow(faceAbove)
        if (faceAbove) {
            sliceConfigLabel += "; cut face above the window: ${faceAbove.sort().join(' ')}"
        }
        // Slabs with tissue darker than the agarose (keep_dim_tissue): only their normalisation changes.
        def keepDim = Helpers.sliceConfigFlagged(slice_config_path, 'keep_dim_tissue')
        Helpers.setKeepDimTissue(keepDim)
        if (keepDim) {
            sliceConfigLabel += "; dim tissue kept: ${keepDim.sort().join(' ')}"
        }
    }
    else if (params.slice_config) {
        error("Slice config file not found: ${slice_config_path}")
    }

    def debugSlices = Helpers.parseDebugSlices(params.debug_slices)

    def inputDirFile = file(inputDir)
    def mosaicFiles = inputDirFile
        .listFiles()
        .findAll { f -> f.isDirectory() && f.name.startsWith('mosaic_grid') && f.name.endsWith('.ome.zarr') && f.name =~ /z\d+/ }
        .sort { f -> f.name }

    if (mosaicFiles.isEmpty()) {
        error("No mosaic grids found in ${inputDir}. Expected: mosaic_grid*_z00.ome.zarr")
    }

    def selectedIds = mosaicFiles
        .collect { f -> Helpers.extractSliceId(f) }
        .findAll { sid ->
            if (debugSlices != null) {
                return debugSlices.contains(sid)
            }
            if (slicesToUse != null) {
                return slicesToUse.contains(sid)
            }
            return true
        }
    def skippedCount = mosaicFiles.size() - selectedIds.size()
    def slicesLabel = skippedCount > 0
        ? "${mosaicFiles.size()} found, ${selectedIds.size()} selected (${skippedCount} skipped by ${debugSlices != null ? 'debug_slices filter' : 'slice_config'})"
        : "${mosaicFiles.size()} found, all selected"

    log.info("""
    ============================================================
     3D Reconstruction Pipeline
    ============================================================
     Subject           : ${subject_name}
     Input             : ${inputDir}
     Output            : ${params.output}
     GPU               : ${params.use_gpu ? 'enabled' : 'disabled'}
    ------------------------------------------------------------
     Slices            : ${slicesLabel}
     Slice config      : ${sliceConfigLabel}
    ------------------------------------------------------------
     Resolution        : ${resLabel}
     Illumination      : ${illumLabel}
     Focal curvature   : ${params.fix_curvature_enabled ? (params.fix_curvature_before_illum ? 'enabled, before illumination' : 'enabled') : 'disabled'}
     Global transform  : ${params.stitch_global_transform ? 'enabled' : 'disabled'}
     Rehoming detect   : ${rehomLabel}
     Attenuation comp. : ${params.compensate_attenuation_enabled ? 'enabled' : 'disabled'}
     Bias field corr.  : ${biasLabel}
     Manual transforms : ${manualLabel}
     Overlap z-gain    : ${params.stack_overlap_z_gain ? 'enabled' : 'disabled'}
     Atlas alignment   : ${params.align_to_ras_enabled ? 'enabled' : 'disabled'}
    ============================================================
    """)

    if (debugSlices) {
        log.info("DEBUG MODE: Processing only slices ${debugSlices.sort().join(', ')}")
    }

    // Shifts file
    def shifts_xy_path = params.shifts_xy ?: "${inputDir}/shifts_xy.csv"

    if (!file(shifts_xy_path).exists()) {
        error(
            """
        Shifts file not found: ${shifts_xy_path}

        Please ensure shifts_xy.csv exists in your input directory,
        or specify the path with --shifts_xy /path/to/shifts_xy.csv
        """
        )
    }
    // Value channel — fans out to many consumers; see "Authoring Notes" in
    // docs/NEXTFLOW_WORKFLOWS.md.
    shifts_xy = channel.value(file(shifts_xy_path))

    // Discover input mosaic grids (slice_config + mosaicFiles already computed above)
    inputSlices = channel.fromList(mosaicFiles)
        .map { f -> Helpers.toSliceTuple(f) }
        .filter { slice_id, _files ->
            if (debugSlices != null) {
                def included = debugSlices.contains(slice_id)
                if (!included) {
                    log.debug("Skipping slice ${slice_id} (not in debug_slices)")
                }
                return included
            }
            if (slicesToUse != null) {
                return slicesToUse.contains(slice_id)
            }
            return true
        }

    def has_slice_config = file(slice_config_path).exists()
    // Value channel — consumed by common_space, finalise, stack.
    slice_config_channel = channel.value(
        file(slice_config_path).exists() ? file(slice_config_path) : file('NO_SLICE_CONFIG')
    )

    // What each step leaves for the report. A step that is switched off leaves
    // an empty channel, and its section of the report is left out.
    report_shifts = channel.empty()
    report_illum = channel.empty()
    report_lattice = channel.empty()
    report_stitch_previews = channel.empty()
    report_beam = channel.empty()
    report_beam_profiles = channel.empty()
    report_slant = channel.empty()
    report_common_previews = channel.empty()
    report_optional = channel.empty()
    report_atlas = channel.empty()

    if (params.analyze_shifts) {
        analyze_shifts(shifts_xy)
        report_shifts = analyze_shifts.out.flatten()
    }

    // Stage 1: Preprocessing
    resampled = params.resolution > 0 ? resample_mosaic_grid(inputSlices) : inputSlices

    // Order of the focal-curvature roll and the BaSiC illumination correction.
    //
    // Default (fix_curvature_before_illum = false): BaSiC first, on the
    // resample_mosaic_grid output, then the Z-roll. With one flat-field for all
    // depths this is the right order: the roll removes the depth-dependent
    // component the flat-field models, so a fit after the roll collapses to
    // near-identity.
    //
    // With a flat-field per depth plane (fix_illum_per_z_fit) the default order
    // corrects the curvature twice. Each plane is flattened as acquired, so the
    // planes already have a uniform level; the roll then moves every A-line to a
    // plane with a different level and leaves a ramp across each tile. Set
    // fix_curvature_before_illum = true to roll first and fit each plane after.
    //
    // Tile geometry is the zarr chunk size (native camera tile downsampled);
    // tile_fov_mm is intentionally NOT passed here (it misaligns BaSiC tiles).
    roll_first = params.fix_curvature_enabled && params.fix_curvature_before_illum
    if (roll_first) {
        flatten_focal_curvature(resampled)
    }
    illum_input = roll_first ? flatten_focal_curvature.out.mosaics : resampled
    illum_corrected = illum_input
    if (params.fix_illum_enabled) {
        fix_illumination_basic(illum_input)
        illum_corrected = fix_illumination_basic.out.corrected
        report_illum = fix_illumination_basic.out.diagnostics.mix(fix_illumination_basic.out.figures.flatten())
    }

    if (params.fix_curvature_enabled && !roll_first) {
        flatten_focal_curvature(illum_corrected)
    }
    illum_fixed = (params.fix_curvature_enabled && !roll_first) ? flatten_focal_curvature.out.mosaics : illum_corrected

    // Stage 2: XY Stitching (image-registration-based blend refinement)
    if (params.stitch_global_transform) {
        pooled_mosaics = illum_fixed.map { _id, p -> p }.collect()
        estimate_global_transform(pooled_mosaics, slice_config_channel)
        stitch_inputs = illum_fixed.combine(estimate_global_transform.out.transform)
        report_lattice = estimate_global_transform.out.diagnostics
    }
    else {
        // Value channel so the placeholder can fan out to every per-slice tuple.
        no_transform = channel.value(file('NO_TRANSFORM'))
        stitch_inputs = illum_fixed.combine(no_transform)
    }
    stitch_3d_with_refinement(stitch_inputs)
    stitched_slices = stitch_3d_with_refinement.out.stitched

    if (params.stitch_preview) {
        generate_stitch_preview(stitched_slices)
        report_stitch_previews = generate_stitch_preview.out
    }

    // Stage 3: Corrections
    if (params.compensate_psf_enabled && params.compensate_psf_method == 'pooled') {
        // One beam profile for the brain: measured on every slab, pooled, then
        // applied to every slab at its depth from the tissue face.
        estimate_beam_profile(stitched_slices)
        pool_beam_profile(estimate_beam_profile.out.profile.map { _slice_id, profile -> profile }.collect())
        apply_beam_profile(
            stitched_slices
                .join(estimate_beam_profile.out.profile)
                .combine(pool_beam_profile.out.pooled)
        )
        psf_corrected = apply_beam_profile.out.corrected
        report_beam = apply_beam_profile.out.metrics.mix(pool_beam_profile.out.pooled)
        report_beam_profiles = estimate_beam_profile.out.profile.map { _slice_id, profile -> profile }
    }
    else if (params.compensate_psf_enabled) {
        beam_profile_correction(stitched_slices)
        psf_corrected = beam_profile_correction.out.corrected
        report_beam = beam_profile_correction.out.metrics
    }
    else {
        psf_corrected = stitched_slices
    }
    crop_interface(psf_corrected)
    if (params.compensate_attenuation_enabled) {
        compensate_attenuation(crop_interface.out.cropped)
        attn_corrected = compensate_attenuation.out.compensated
    }
    else {
        attn_corrected = crop_interface.out.cropped
    }
    normalize(attn_corrected)

    // current_slice_config = the latest slice_config as it flows through the
    // pipeline; rebound by detect_rehoming when it runs.
    current_slice_config = slice_config_channel

    // Stage 4: Common Space Alignment.
    // detect_rehoming optionally corrects encoder-glitch spikes in the
    // shifts file and (when a real slice_config exists) stamps
    // rehomed/rehoming_reliable flags back into it.
    if (params.detect_rehoming) {
        detect_rehoming_input = shifts_xy.combine(current_slice_config)
        detect_rehoming_events(detect_rehoming_input)
        aligned_shifts = detect_rehoming_events.out.corrected_shifts
        report_optional = report_optional.mix(detect_rehoming_events.out.metrics)
        if (has_slice_config) {
            current_slice_config = detect_rehoming_events.out.slice_config
        }
    }
    else {
        aligned_shifts = shifts_xy
    }

    common_space_input = normalize.out.normalized
        .toSortedList { a, b -> a[0] <=> b[0] }
        .flatten()
        .collate(2)
        .map { _meta, filename -> filename }
        .collect()
        .merge(aligned_shifts) { a, b -> tuple(a, b) }
        .merge(current_slice_config) { a, b -> tuple(a[0], a[1], b) }

    // The slabs are placed with the displacement model they were stitched
    // with: the stage and the scanner that set the tiles within a slab also
    // move the slab origin from one slice to the next.
    tile_lattice = (params.stitch_global_transform && params.common_space_tile_lattice)
        ? estimate_global_transform.out.diagnostics
        : channel.value(file('NO_TILE_LATTICE'))
    common_space_input = common_space_input.merge(tile_lattice) { a, b -> tuple(a[0], a[1], a[2], b) }

    // The frame is planned once for all slices (its size, and where each
    // slice sits in it). Each slice is then shifted in a task of its own, so
    // the slices run side by side and a resume redoes only the slices whose
    // input or position changed.
    plan_common_space(common_space_input)
    planned_shifts = plan_common_space.out.plan
        .splitCsv(header: true)
        .map { row -> tuple(row.filename, row.shift_x_px, row.shift_y_px, row.height, row.width) }
    shift_input = normalize.out.normalized
        .map { slice_id, mosaic -> tuple(mosaic.getName(), slice_id, mosaic) }
        .join(planned_shifts)
        .map { name, slice_id, mosaic, shift_x, shift_y, height, width ->
            tuple(slice_id, name, mosaic, shift_x, shift_y, height, width)
        }

    // The image drifts sideways with depth inside a slab, by the same
    // amount in every slab. It is measured once per brain from the overlaps
    // of neighbouring slabs and removed in the resampling that places a
    // slab, so the stage placement itself stays as it is.
    if (params.common_space_slab_slant == 'auto') {
        slant_mosaics = normalize.out.normalized
            .toSortedList { a, b -> a[0] <=> b[0] }
            .flatten()
            .collate(2)
            .map { _meta, filename -> filename }
            .collect()
        estimate_slab_slant(slant_mosaics, plan_common_space.out.plan)
        slab_slant = estimate_slab_slant.out.slant
        report_slant = estimate_slab_slant.out.slant
    }
    else {
        slab_slant = channel.value(file('NO_SLAB_SLANT'))
    }
    bring_to_common_space(shift_input.combine(slab_slant))

    slices_common_space = bring_to_common_space.out.aligned
        .toSortedList { a, b -> a.getName() <=> b.getName() }

    if (params.common_space_preview) {
        preview_input = bring_to_common_space.out.aligned
            .flatten()
            .map { f -> Helpers.toSliceTuple(f) }
        generate_common_space_preview(preview_input)
        report_common_previews = generate_common_space_preview.out
    }

    // Stage 5: Missing Slice Interpolation (optional).
    // Single-slice gaps (use=false slices already filtered upstream) are
    // interpolated with zmorph; per-slice diagnostics are merged into
    // slice_config_final.csv. See docs/SLICE_INTERPOLATION_FEATURE.md.
    if (params.interpolate_missing_slices) {
        gaps_channel = slices_common_space
            .map { sliceList -> [Helpers.detectSingleGaps(sliceList), sliceList] }
            .flatMap { gapsAndSlices ->
                def gaps = gapsAndSlices[0]
                def sliceList = gapsAndSlices[1]
                if (gaps.isEmpty()) {
                    return []
                }

                gaps
                    .collect { gap ->
                        def (missingId, beforeId, afterId) = gap
                        def sliceBefore = sliceList.find { f -> f.getName().contains("slice_z${beforeId}") }
                        def sliceAfter = sliceList.find { f -> f.getName().contains("slice_z${afterId}") }
                        (sliceBefore && sliceAfter) ? tuple(missingId, sliceBefore, sliceAfter) : null
                    }
                    .findAll { item -> item != null }
            }

        interpolate_missing_slice(gaps_channel)

        // Publish slice_config_final.csv as an artifact for the report.
        // Intentionally NOT piped back into current_slice_config: when no
        // gaps exist, interpolate_missing_slice does not run and finalise's
        // output channel is empty, which would in turn empty out
        // current_slice_config and silently skip stack. Stack only reads
        // use/auto_excluded — neither column is modified here — so reading
        // the upstream config is equivalent.
        if (has_slice_config) {
            finalise_interpolation(
                current_slice_config,
                interpolate_missing_slice.out.manifest.collect(),
            )
        }

        all_slices = slices_common_space
            .mix(interpolate_missing_slice.out.zarr.collect())
            .flatten()
            .toSortedList { a, b -> a.getName() <=> b.getName() }
    }
    else {
        all_slices = slices_common_space
    }

    // Stage 6: Pairwise Registration
    fixed_slices = all_slices
        .map { list -> list.size() > 1 ? list.subList(0, list.size() - 1) : [] }
        .flatten()
    moving_slices = all_slices
        .map { list -> list.size() > 1 ? list.subList(1, list.size()) : [] }
        .flatten()
    pairs = fixed_slices.merge(moving_slices)
        .filter { fixed, moving -> Helpers.isConsecutiveSlicePair(fixed, moving) }

    register_pairwise(pairs)

    slices_collected = all_slices.flatten().collect()
    transforms_collected = register_pairwise.out.collect()

    // Stage 6.5: Export manual-alignment package (optional).
    if (params.export_manual_align) {
        export_input = slices_collected
            .combine(transforms_collected)
            .map { items -> Helpers.partitionSlicesAndTransforms(items) }
        make_manual_align_package(export_input)
    }

    // Stage 6.75: Refine manual transforms (optional). Re-runs pairwise
    // registration initialised from each manual transform; non-manual pairs
    // are copied unchanged. Refined outputs replace automated transforms.
    if (params.refine_manual_transforms && params.manual_transforms_dir) {
        // Re-derive pairs from all_slices (value channel, safe to reuse)
        refine_fixed = all_slices
            .map { list -> list.size() > 1 ? list.subList(0, list.size() - 1) : [] }
            .flatten()
        refine_moving = all_slices
            .map { list -> list.size() > 1 ? list.subList(1, list.size()) : [] }
            .flatten()
        // Key pairs by moving zarr basename (= transform dir name)
        refine_all_pairs = refine_fixed.merge(refine_moving)
        refine_pairs_keyed = refine_all_pairs
            .filter { fixed, moving -> Helpers.isConsecutiveSlicePair(fixed, moving) }
            .map { fixed, moving -> tuple(moving.getName().replace('.ome.zarr', ''), fixed, moving) }
        // Key auto transform dirs by dir name
        auto_transforms_keyed = register_pairwise.out
            .flatten()
            .filter { f -> !f.getName().endsWith('.ome.zarr') }
            .map { dir -> tuple(dir.getName(), dir) }
        // Join pairs with their corresponding auto transform dir.
        // Stage the manual dir as a `path` input so Nextflow fingerprints
        // transform.tfm contents. Passing only --manual_transforms_dir /abs/path
        // hashes the string; replacing files in place never busts -resume.
        manual_transforms_ch = Channel.value(file(params.manual_transforms_dir))
        refine_input = refine_pairs_keyed
            .join(auto_transforms_keyed)
            .combine(manual_transforms_ch)
            .map { _id, fixed, moving, auto_tfm, manuals ->
                tuple(fixed, moving, auto_tfm, manuals)
            }
        // A slab that follows a missing slice has no automated transform, so
        // the join above drops it and the stack applies its manual transform
        // as it is. When the stack takes Z from the cut thickness, the depth
        // at which that slab meets the one before it is known, so its manual
        // can be refined too. The manual stands in for the automated result.
        refine_gaps = params.use_expected_z_overlap && !params.use_manual_z_overlap
        refine_gap_input = refine_all_pairs
            .filter { fixed, moving -> refine_gaps && Helpers.sliceIdStep(fixed, moving) > 1 }
            .map { fixed, moving ->
                tuple(fixed, moving, file("${params.manual_transforms_dir}/slice_z${Helpers.extractSliceId(moving)}"))
            }
            .filter { _fixed, _moving, manual_dir -> manual_dir.exists() }
            .combine(manual_transforms_ch)
        refine_manual_transforms(refine_input.mix(refine_gap_input))
        transforms_for_stack = refine_manual_transforms.out.collect()
    }
    else {
        transforms_for_stack = transforms_collected
    }

    // Stage 7: Stacking
    // Auto-exclude: detect clusters of consecutive low-quality registrations.
    // Stamps auto_excluded/auto_exclude_reason into slice_config so stack
    // sees them via --slice_config. Requires a real slice_config.
    stack_slice_config = current_slice_config
    if (params.auto_exclude_enabled && has_slice_config) {
        auto_exclude_slices(transforms_for_stack, current_slice_config)
        stack_slice_config = auto_exclude_slices.out.slice_config
        report_optional = report_optional.mix(auto_exclude_slices.out.metrics)
    }

    // Build stack_input with `merge` (preserves list-vs-file structure of each
    // input). Earlier versions used `combine`, which flattens lists into a
    // single tuple and forced fragile filename-based dispatch in `.map`.
    stack_input = slices_collected
        .merge(shifts_xy) { s, x -> tuple(s, x) }
        .merge(transforms_for_stack) { acc, t -> tuple(acc[0], acc[1], t) }
        .merge(stack_slice_config) { acc, sc -> tuple(acc[0], acc[1], acc[2], sc) }
        .map { slices, shifts, transforms, sc ->
            tuple(slices, shifts, transforms, sc, subject_name, Helpers.extractSliceIdsString(slices))
        }

    stack(stack_input)
    stack_output = stack.out.volume
    stack_metadata = stack_input.map { _slices, _shifts, _transforms, _sc, name, ids_str ->
        tuple(name, ids_str.split(',').size(), ids_str)
    }

    // Stage 8: Bias field / agarose mask. N4 is optional; agarose zeroing
    // still runs when bias_zero_outside_mask is true (mode=mask_only).
    if (params.correct_bias_field || params.bias_zero_outside_mask) {
        znorm_input = stack_output
            .combine(stack_metadata)
            .map { zarr, _zip, _png, _annotated, name, n, ids_str -> tuple(zarr, name, n, ids_str) }
        correct_bias_field(znorm_input)
        final_stack_output = correct_bias_field.out
    }
    else {
        final_stack_output = stack_output
    }

    // Stage 9: Atlas Registration (optional)
    if (params.align_to_ras_enabled) {
        log.info("Registering to Allen Mouse Brain Atlas (RAS alignment)")
        align_to_ras(final_stack_output, subject_name)
        report_atlas = align_to_ras.out.transform.mix(align_to_ras.out.preview, align_to_ras.out.orientation_preview)
    }

    // Stage 10: Report (optional). The last step: it shows the atlas alignment
    // too. Every file it reads is an output of the step that wrote it, handed
    // over here, so the report shows this run and nothing an earlier run left
    // in the output folder.
    if (params.generate_report) {
        generate_report(
            subject_name,
            final_stack_output.map { _zarr, _zip, png, annotated -> [png, annotated] },
            stack.out.metrics.mix(stack.out.z_matches, stack.out.stacking_decisions).collect().ifEmpty([]),
            // The slice config as the stack wrote it, with the depth of each slab; as the stack read it otherwise.
            stack.out.slice_config.concat(stack_slice_config).first(),
            report_shifts.collect().ifEmpty([]),
            report_illum.collect().ifEmpty([]),
            report_lattice.collect().ifEmpty([]),
            stitch_3d_with_refinement.out.metrics.collect().ifEmpty([]),
            report_stitch_previews.collect().ifEmpty([]),
            report_beam.collect().ifEmpty([]),
            report_beam_profiles.collect().ifEmpty([]),
            crop_interface.out.metrics.collect().ifEmpty([]),
            normalize.out.metrics.collect().ifEmpty([]),
            plan_common_space.out.plan.mix(plan_common_space.out.metrics).collect().ifEmpty([]),
            report_slant.collect().ifEmpty([]),
            report_common_previews.collect().ifEmpty([]),
            register_pairwise.out.collect().ifEmpty([]),
            report_optional.collect().ifEmpty([]),
            report_atlas.collect().ifEmpty([]),
        )
    }

    // Stage 11: Diagnostics (optional). Toggle individually or via diagnostic_mode.
    if (params.diagnostic_mode) {
        log.info("DIAGNOSTIC MODE enabled (acq rotation, rotation drift, motor-only stitch/stack)")
    }

    if (Helpers.diagEnabled(params, 'analyze_acquisition_rotation')) {
        analyze_acquisition_rotation(shifts_xy, register_pairwise.out.collect())
    }

    if (Helpers.diagEnabled(params, 'analyze_rotation_drift')) {
        analyze_rotation_drift(register_pairwise.out.collect())
    }

    if (Helpers.diagEnabled(params, 'motor_only_stack')) {
        motor_only_stack_input = normalize.out.normalized
            .map { _id, slice_file -> slice_file }
            .collect()
        stack_motor_only(motor_only_stack_input, shifts_xy)
    }

    // motor_only_stitch is also a prerequisite for compare_stitching, so run it
    // whenever either is requested. A second `stitch_motor_only(illum_fixed)`
    // call would emit the same channel twice, which Nextflow forbids.
    def runMotorStitch = Helpers.diagEnabled(params, 'motor_only_stitch')
    def runComparison = params.compare_stitching || params.diagnostic_mode
    if (runMotorStitch || runComparison) {
        stitch_motor_only(illum_fixed)
    }

    if (runComparison) {
        log.info("Running stitching comparison (motor-only vs refined)...")

        stitch_refined(illum_fixed)

        motor_stitch_with_id = stitch_motor_only.out.map { f -> Helpers.toSliceTuple(f) }
        refined_stitch_with_id = stitch_refined.out[0].map { f -> Helpers.toSliceTuple(f) }

        comparison_input = motor_stitch_with_id.combine(refined_stitch_with_id, by: 0)

        compare_stitching(comparison_input)
    }
}

// =============================================================================
// PROCESSES
// =============================================================================

// -----------------------------------------------------------------------------
// Utility Processes
// -----------------------------------------------------------------------------

process README {
    publishDir { "${params.output}/${task.process}" }, mode: 'move'

    output:
    path "readme.txt"

    script:
    """
    echo "3D reconstruction pipeline" >> readme.txt
    echo "" >> readme.txt
    echo "[Params]" >> readme.txt
    for p in ${params}; do echo " \$p" >> readme.txt; done
    echo "" >> readme.txt
    echo "[Command-line]" >> readme.txt
    echo "${workflow.commandLine}" >> readme.txt
    echo "" >> readme.txt
    echo "[Configuration files]" >> readme.txt
    for c in ${workflow.configFiles}; do echo " \$c" >> readme.txt; done
    """

    stub:
    """
    touch readme.txt
    """
}

process analyze_shifts {
    input:
    path shifts_file

    output:
    path "shifts_analysis/*"

    script:
    """
    linum-analyze-shifts ${shifts_file} shifts_analysis \
        --resolution ${params.resolution} \
        --iqr_multiplier ${params.outlier_iqr_multiplier}
    """

    stub:
    """
    mkdir -p shifts_analysis
    touch shifts_analysis/placeholder.txt
    """
}

// The inputs are staged in the layout of the published output folder, which
// is the layout linum-generate-pipeline-report reads. So the same command
// remakes a report by hand from a published folder.
process generate_report {
    publishDir "${params.output}", mode: 'copy'
    // The report carries the facts of the run that made it (its name, when it
    // started, its trace), so it is written again by every run. It takes a
    // few seconds.
    cache false
    // The volumes are done when the report starts. A report that fails is
    // reported by Nextflow and does not fail the run.
    errorStrategy 'ignore'

    input:
    val subject_name
    path "in/final/*"
    path "in/stack/*"
    path slice_config
    path "in/analyze_shifts/shifts_analysis/*"
    path "in/fix_illumination_basic/*"
    path "in/estimate_global_transform/*"
    path "in/stitch_3d_with_refinement/*"
    path "in/previews/stitched_slices/*"
    path "in/beam_profile_correction/*"
    path "in/estimate_beam_profile/*"
    path "in/crop_interface/*"
    path "in/normalize/*"
    path "in/plan_common_space/*"
    path "in/estimate_slab_slant/*"
    path "in/common_space_previews/*"
    path "in/register_pairwise/*"
    path "in/optional/*"
    path "in/align_to_ras/*"

    output:
    path "${subject_name}_quality_report.${params.report_format ?: 'zip'}"

    script:
    def fmt = params.report_format ?: 'zip'
    def slice_config_arg = slice_config.name != 'NO_SLICE_CONFIG' ? "--slice_config ${slice_config}" : ""
    def run_facts = groovy.json.JsonOutput.toJson([
        params: params.collectEntries { k, v -> [k, (v instanceof Number || v instanceof Boolean) ? v : v?.toString()] },
        command: workflow.commandLine,
        run_name: workflow.runName,
        started: workflow.start.toString(),
        nextflow_version: nextflow.version.toString(),
        config_files: workflow.configFiles.collect { f -> f.toString() },
    ])
    """
    mkdir -p in
    cat > run.json <<'RUN_FACTS'
${run_facts}
RUN_FACTS
    linum-generate-pipeline-report in ${subject_name}_quality_report.${fmt} \
        --format ${fmt} --subject ${subject_name} ${slice_config_arg} \
        --run_json run.json \
        --trace ${params.output}/pipeline_info/trace.txt \
        --pipeline_config ${projectDir}/nextflow.config
    """

    stub:
    """
    touch ${subject_name}_quality_report.${params.report_format ?: 'zip'}
    """
}

// -----------------------------------------------------------------------------
// Preprocessing Processes
// -----------------------------------------------------------------------------

process resample_mosaic_grid {
    input:
    tuple val(slice_id), path(mosaic_grid)

    output:
    tuple val(slice_id), path("mosaic_grid_z${slice_id}_resampled.ome.zarr")

    script:
    def gpu_flag = params.use_gpu ? "--use_gpu" : "--no-use_gpu"
    def gpu_pin_block = Helpers.gpuPinBlock(params, "resample slice=${slice_id}")
    def prefetch = (params.resample_prefetch ?: 4) as int
    """
    ${gpu_pin_block}
    linum-resample-mosaic-grid ${mosaic_grid} "mosaic_grid_z${slice_id}_resampled.ome.zarr" \
        -r ${params.resolution} ${gpu_flag} --prefetch ${prefetch} --n_levels 0 -v
    """

    stub:
    """
    mkdir -p mosaic_grid_z${slice_id}_resampled.ome.zarr
    """
}

// The optics are the same for all slabs: measured on each, brought to one
// shape, taken out of every slab.
workflow flatten_focal_curvature {
    take:
    mosaics

    main:
    if (params.fix_curvature_pooled) {
        estimate_focal_curvature(mosaics)
        pool_focal_curvature(estimate_focal_curvature.out.collect())
        shape = pool_focal_curvature.out.shape
    }
    else {
        shape = channel.value(file('NO_SHAPE'))
    }
    fix_focal_curvature(mosaics.combine(shape))

    emit:
    mosaics = fix_focal_curvature.out
}

process estimate_focal_curvature {
    input:
    tuple val(slice_id), path(mosaic_grid)

    output:
    path "focal_shape_z${slice_id}.npz"

    script:
    def gpu_flag = params.use_gpu ? "--use_gpu" : "--no-use_gpu"
    """
    linum-estimate-focal-curvature ${mosaic_grid} focal_shape_z${slice_id}.npz \\
        --smoothness ${params.fix_curvature_smoothness} --sigma_z ${params.fix_curvature_sigma_z} \\
        --overlap_fraction ${params.stitch_overlap_fraction} ${gpu_flag}
    """

    stub:
    """
    touch focal_shape_z${slice_id}.npz
    """
}

process pool_focal_curvature {
    publishDir "${params.output}/focal_curvature", mode: 'copy'

    input:
    path "shapes/*"

    output:
    path "focal_shape.npz", emit: shape
    path "focal_shape.json", emit: report

    script:
    """
    linum-pool-focal-curvature focal_shape.npz shapes/*.npz --report focal_shape.json
    """

    stub:
    """
    touch focal_shape.npz focal_shape.json
    """
}

process fix_focal_curvature {
    input:
    tuple val(slice_id), path(mosaic_grid), path(shape)

    output:
    tuple val(slice_id), path("mosaic_grid_z${slice_id}_focal_fix.ome.zarr")

    script:
    def gpu_flag = params.use_gpu ? "--use_gpu" : "--no-use_gpu"
    def shape_arg = shape.name != 'NO_SHAPE' ? "--shape ${shape}" : ""
    """
    linum-detect-focal-curvature ${mosaic_grid} "mosaic_grid_z${slice_id}_focal_fix.ome.zarr" \\
        --n_levels 0 --smoothness ${params.fix_curvature_smoothness} --sigma_z ${params.fix_curvature_sigma_z} \\
        --overlap_fraction ${params.stitch_overlap_fraction} ${shape_arg} ${gpu_flag}
    """

    stub:
    """
    mkdir -p mosaic_grid_z${slice_id}_focal_fix.ome.zarr
    """
}

process fix_illumination_basic {
    cpus params.processes

    publishDir { "${params.output}/${task.process}" }, mode: 'copy', pattern: "*_metrics.json"
    publishDir { "${params.output}/${task.process}" }, mode: 'copy', pattern: "diagnostics/*.png"

    input:
    tuple val(slice_id), path(mosaic_grid)

    output:
    tuple val(slice_id), path("mosaic_grid_z${slice_id}_illum_fix.ome.zarr"), emit: corrected
    path "*_metrics.json", optional: true, emit: diagnostics
    path "diagnostics/*.png", optional: true, emit: figures

    script:
    def gpu_flag = params.use_gpu ? "--use_gpu" : "--no-use_gpu"
    def darkfield_flag = params.fix_illum_darkfield ? "--use_darkfield" : "--no-use_darkfield"
    // tile_fov_flag removed 2026-07-20: tile_fov_mm misaligns BaSiC tiles on the
    // 10um resampled grid (88px instead of the 75px camera-tile chunks). BaSiC
    // now uses vol.chunks as tile_shape (correct camera-tile geometry).
    def per_z_fit_flag = params.fix_illum_per_z_fit ? "--per_z_fit" : "--no-per_z_fit"
    def smoothness_flatfield_flag = params.fix_illum_smoothness_flatfield != null ? "--smoothness_flatfield ${params.fix_illum_smoothness_flatfield}" : ""
    // D-14: pin one GPU per fork when not in multi-GPU z-fan mode (compile-time params; avoids maxForks closure compare)
    def gpu_pin_block = (params.use_gpu && !params.fix_illum_multi_gpu && ((params.gpu_count as int) > 1))
        ? Helpers.gpuPinBlock(params, "fix_illumination_basic slice=${slice_id}")
        : Helpers.gpuExposeAllBlock(params, "fix_illumination_basic slice=${slice_id}")
    """
    ${gpu_pin_block}
    export TORCHINDUCTOR_CACHE_DIR="\${TORCHINDUCTOR_CACHE_DIR:-\$HOME/.cache/linum-basic/inductor}"
    export TORCHINDUCTOR_FX_GRAPH_CACHE=1
    mkdir -p "\$TORCHINDUCTOR_CACHE_DIR"
    linum-fix-illumination-basic ${mosaic_grid} "mosaic_grid_z${slice_id}_illum_fix.ome.zarr" \
        --n_processes ${params.processes} \
        --percentile_max ${params.clip_percentile_upper} ${gpu_flag} --n_levels 0 \
        --fit_max_samples ${params.fix_illum_fit_max_samples} \
        --max_iterations ${params.fix_illum_max_iterations} \
        --darkfield_percentile ${params.fix_illum_darkfield_percentile} \
        ${smoothness_flatfield_flag} \
        ${darkfield_flag} \
        ${per_z_fit_flag} \
        --slice_id z${slice_id} \
        --diagnostics_dir diagnostics
    """

    stub:
    """
    mkdir -p mosaic_grid_z${slice_id}_illum_fix.ome.zarr
    mkdir -p diagnostics
    """
}

// -----------------------------------------------------------------------------
// Stitching Processes
// -----------------------------------------------------------------------------

process estimate_global_transform {
    input:
    path "pool_input/*"
    path slice_config

    output:
    path ("global_affine.npy"), emit: transform
    path ("global_affine.json"), optional: true, emit: diagnostics

    script:
    def slice_config_arg = slice_config.name != 'NO_SLICE_CONFIG' ? "--slice_config ${slice_config}" : ""
    def histogram_arg = params.stitch_global_transform_histogram_match ? "--histogram_match" : ""
    def empty_arg = params.stitch_global_transform_max_empty_fraction != null
        ? "--max_empty_fraction ${params.stitch_global_transform_max_empty_fraction}"
        : ""
    def n_samples_arg = (params.stitch_global_transform_n_samples as int) > 0
        ? "--n_samples ${params.stitch_global_transform_n_samples as int}"
        : ""
    def include_arg = params.stitch_global_transform_slices?.trim()
        ? "--include_slice " + params.stitch_global_transform_slices.toString().split('[,\\s]+').join(' ')
        : ""
    def gpu_flag = params.use_gpu ? "--use_gpu" : "--no-use_gpu"
    """
    linum-estimate-global-transform pool_input global_affine.npy \
        --overlap_fraction ${params.stitch_overlap_fraction} \
        ${slice_config_arg} \
        ${include_arg} \
        ${histogram_arg} \
        ${empty_arg} \
        ${n_samples_arg} \
        --seed ${params.stitch_global_transform_seed} \
        --diagnostics_json global_affine.json \
        -f ${gpu_flag}
    """

    stub:
    """
    touch global_affine.npy
    touch global_affine.json
    """
}

process stitch_3d_with_refinement {
    publishDir { "${params.output}/${task.process}" }, mode: 'copy', pattern: "*_metrics.json"

    input:
    tuple val(slice_id), path(mosaic_grid), path(input_transform)

    output:
    tuple val(slice_id), path("slice_z${slice_id}_stitch_3d.ome.zarr"), emit: stitched
    path ("*_metrics.json"), optional: true, emit: metrics

    script:
    def transform_arg = input_transform.name != 'NO_TRANSFORM' ? "--input_transform ${input_transform}" : ""
    """
    linum-stitch-3d-refined ${mosaic_grid} "slice_z${slice_id}_stitch_3d.ome.zarr" \
        --overlap_fraction ${params.stitch_overlap_fraction} \
        --blending_method ${params.stitch_blending_method} \
        --refinement_mode blend_shift \
        --max_refinement_px ${params.max_blend_refinement_px} \
        ${transform_arg} \
        --n_levels 0 \
        -f
    """

    stub:
    """
    mkdir -p slice_z${slice_id}_stitch_3d.ome.zarr
    """
}

process generate_stitch_preview {
    publishDir "${params.output}/previews/stitched_slices", mode: 'copy'

    input:
    tuple val(slice_id), path(stitched_slice)

    output:
    path "slice_z${slice_id}_stitched.png"

    script:
    """
    linum-screenshot-omezarr ${stitched_slice} "slice_z${slice_id}_stitched.png"
    """

    stub:
    """
    touch slice_z${slice_id}_stitched.png
    """
}

// -----------------------------------------------------------------------------
// Correction Processes
// -----------------------------------------------------------------------------

process beam_profile_correction {
    publishDir { "${params.output}/${task.process}" }, mode: 'copy', pattern: "*_metrics.json"

    input:
    tuple val(slice_id), path(slice_3d)

    output:
    tuple val(slice_id), path("slice_z${slice_id}_axial_corr.ome.zarr"), emit: corrected
    path ("*_metrics.json"), optional: true, emit: metrics

    script:
    if (params.compensate_psf_method == 'model')
        """
        set +e
        linum-compensate-psf-from-model ${slice_3d} "slice_z${slice_id}_axial_corr.ome.zarr" \
            --zr_initial ${params.compensate_psf_zr_initial}
        rc=\$?
        set -e
        if [ \$rc -ne 0 ]; then
            echo "compensate_psf_from_model failed (rc=\$rc) for slice z${slice_id}; falling back to model_free" >&2
            rm -rf "slice_z${slice_id}_axial_corr.ome.zarr"
            linum-compensate-psf-model-free ${slice_3d} "slice_z${slice_id}_axial_corr.ome.zarr" \
                --percentile_max ${params.clip_percentile_upper} --n_levels 0
        fi
        """
    else
        """
        linum-compensate-psf-model-free ${slice_3d} "slice_z${slice_id}_axial_corr.ome.zarr" \
            --percentile_max ${params.clip_percentile_upper} --n_levels 0
        """

    stub:
    """
    mkdir -p slice_z${slice_id}_axial_corr.ome.zarr
    """
}

// Pooled beam correction, step 1 of 3: the agarose depth profile and the
// tissue face of one slab.
process estimate_beam_profile {
    input:
    tuple val(slice_id), path(slice_3d)

    output:
    tuple val(slice_id), path("slice_z${slice_id}_beam_profile.json"), emit: profile

    script:
    """
    linum-estimate-beam-profile ${slice_3d} "slice_z${slice_id}_beam_profile.json" \
        --percentile_max ${params.clip_percentile_upper}
    """

    stub:
    """
    touch slice_z${slice_id}_beam_profile.json
    """
}

// Step 2 of 3: one profile for the brain, by depth from the tissue face.
process pool_beam_profile {
    publishDir "${params.output}/beam_profile_correction", mode: 'copy'

    input:
    path ("profiles/*")

    output:
    path ("pooled_beam_profile.json"), emit: pooled

    script:
    """
    # Pooled plane by plane of the imaging window, each slab below its tissue face.
    linum-pool-beam-profiles pooled_beam_profile.json profiles/*.json
    """

    stub:
    """
    touch pooled_beam_profile.json
    """
}

// Step 3 of 3: divide every plane of a slab by the pooled profile at its
// depth from the tissue face. Output and metrics are named as those of
// beam_profile_correction, which this replaces.
process apply_beam_profile {
    publishDir "${params.output}/beam_profile_correction", mode: 'copy', pattern: "*_metrics.json"

    input:
    tuple val(slice_id), path(slice_3d), path(slab_profile), path(pooled_profile)

    output:
    tuple val(slice_id), path("slice_z${slice_id}_axial_corr.ome.zarr"), emit: corrected
    path ("*_metrics.json"), optional: true, emit: metrics

    script:
    """
    # One divisor per plane of the imaging window, the same for every slab.
    linum-apply-beam-profile ${slice_3d} "slice_z${slice_id}_axial_corr.ome.zarr" \
        --pooled_profile ${pooled_profile} \
        --slab_profile ${slab_profile} \
        --n_levels 0
    """

    stub:
    """
    mkdir -p slice_z${slice_id}_axial_corr.ome.zarr
    """
}

process crop_interface {
    publishDir { "${params.output}/${task.process}" }, mode: 'copy', pattern: "*_metrics.json"

    input:
    tuple val(slice_id), path(image)

    output:
    tuple val(slice_id), path("slice_z${slice_id}_crop_interface.ome.zarr"), emit: cropped
    path ("*_metrics.json"), optional: true, emit: metrics

    script:
    def tilt_flag = params.crop_interface_flatten_tilt ? "--flatten_tilt " : ""
    // Slabs flagged face_above_window in slice_config.csv keep the window from its first plane.
    // Empty for every other slice, so their command, and their cached task, is unchanged.
    def surface_flag = Helpers.cropSurfaceArg(slice_id)
    """
    linum-crop-3d-mosaic-below-interface ${image} "slice_z${slice_id}_crop_interface.ome.zarr" \
        --depth ${params.crop_interface_out_depth} \
        --crop_before_interface \
        ${tilt_flag}${surface_flag}--percentile_max ${params.clip_percentile_upper} --n_levels 0
    """

    stub:
    """
    mkdir -p slice_z${slice_id}_crop_interface.ome.zarr
    """
}

process compensate_attenuation {
    input:
    tuple val(slice_id), path(image)

    output:
    tuple val(slice_id), path("slice_z${slice_id}_attn_corr.ome.zarr"), emit: compensated

    script:
    def footprint_flag = params.compensate_attenuation_lateral_footprint ? "--lateral_footprint " : ""
    def lateral_flag = params.compensate_attenuation_lateral_sigma > 0 ? "--lateral_sigma ${params.compensate_attenuation_lateral_sigma} ${footprint_flag}" : ""
    def calibrate_flag = params.compensate_attenuation_calibrate_strength ? "--calibrate_strength --calibrate_planes ${params.compensate_attenuation_calibrate_planes} " : ""
    def attn_gpu_flag = (params.use_gpu && params.compensate_attenuation_use_gpu) ? "--use_gpu " : ""
    // Emitted only for the column mask, so runs with the default keep their cached tasks.
    def mask_flag = params.compensate_attenuation_tissue_mask == 'column' ? "--tissue_mask column " : ""
    """
    linum-compensate-attenuation-inplace ${image} "slice_z${slice_id}_attn_corr.ome.zarr" \
        --method ${params.compensate_attenuation_method} \
        --min_bias ${params.compensate_attenuation_min_bias} \
        --mask_smoothing_sigma ${params.compensate_attenuation_mask_sigma} \
        --k ${params.compensate_attenuation_k} \
        --median_bin ${params.compensate_attenuation_median_bin} \
        --zshift ${params.compensate_attenuation_zshift} \
        --strength ${params.compensate_attenuation_strength} \
        --snr_threshold_db ${params.compensate_attenuation_snr_threshold_db} \
        ${lateral_flag}${calibrate_flag}${attn_gpu_flag}${mask_flag}--n_levels 0
    """

    stub:
    """
    mkdir -p slice_z${slice_id}_attn_corr.ome.zarr
    """
}

process normalize {
    publishDir { "${params.output}/${task.process}" }, mode: 'copy', pattern: "*_metrics.json"

    input:
    tuple val(slice_id), path(image)

    output:
    tuple val(slice_id), path("slice_z${slice_id}_normalize.ome.zarr"), emit: normalized
    path ("*_metrics.json"), optional: true, emit: metrics

    script:
    def gpu_flag = params.use_gpu ? "--use_gpu" : "--no-use_gpu"
    // Slabs flagged face_above_window or keep_dim_tissue in slice_config.csv keep their dim tissue. Empty for every other slice.
    // The parameter is read here, in the process, so that a new value runs the tasks again.
    def face_flag = Helpers.normalizeFaceArg(slice_id, params.normalize_outline_margin)
    """
    linum-normalize-intensities-per-slice ${image} "slice_z${slice_id}_normalize.ome.zarr" \
        --percentile_max ${params.clip_percentile_upper} ${gpu_flag} --n_levels 0${face_flag}
    """

    stub:
    """
    mkdir -p slice_z${slice_id}_normalize.ome.zarr
    """
}

// -----------------------------------------------------------------------------
// Alignment Processes
// -----------------------------------------------------------------------------

process detect_rehoming_events {
    input:
    tuple path(shifts_csv), path(slice_config_in)

    output:
    path "shifts_xy_clean.csv", emit: corrected_shifts
    // Not named like the input: the input is staged as a link under its own
    // name, and an output of that name replaces it in the work folder.
    path "slice_config_rehomed.csv", optional: true, emit: slice_config
    path "diagnostics/*", optional: true, emit: diagnostics
    path "*_metrics.json", optional: true, emit: metrics

    script:
    def diag_arg = params.rehoming_diagnostics ? "--diagnostics diagnostics" : ""
    def frac_arg = params.rehoming_return_fraction ? "--return_fraction ${params.rehoming_return_fraction}" : ""
    def tile_fov_arg = params.tile_fov_mm ? "--tile_fov_mm ${params.tile_fov_mm}" : ""
    def tile_tol_arg = (params.tile_fov_mm && params.tile_fov_tolerance != null) ? "--tile_fov_tolerance ${params.tile_fov_tolerance}" : ""
    def max_shift_arg = params.rehoming_max_shift_mm ? "--max_shift_mm ${params.rehoming_max_shift_mm}" : ""
    def sc_args = slice_config_in.name != 'NO_SLICE_CONFIG'
        ? "--slice_config_in ${slice_config_in} --slice_config_out slice_config_rehomed.csv"
        : ""
    """
    linum-detect-rehoming ${shifts_csv} shifts_xy_clean.csv \
        ${frac_arg} ${max_shift_arg} ${tile_fov_arg} ${tile_tol_arg} ${diag_arg} \
        ${sc_args}
    """

    stub:
    """
    printf 'fixed_id,moving_id,x_shift,y_shift,x_shift_mm,y_shift_mm,reliable\n' > shifts_xy_clean.csv
    """
}

// Plan the common XY frame: its size and where each slice sits in it. Reads
// the slices only for their shape, and for the transitions it has to refine.
process plan_common_space {
    input:
    tuple path("inputs/*"), path("shifts_xy.csv"), path(slice_config), path(tile_lattice)

    output:
    path "common_space_plan.csv", emit: plan
    path "*_metrics.json", optional: true, emit: metrics

    script:
    def slice_config_arg = slice_config.name != 'NO_SLICE_CONFIG' ? "--slice_config ${slice_config}" : ""

    def excluded_args = params.common_space_excluded_slice_mode
        ? "--excluded_slice_mode ${params.common_space_excluded_slice_mode} --excluded_slice_window ${params.common_space_excluded_slice_window}"
        : ""

    def refine_arg = params.common_space_refine_unreliable ? "--refine_unreliable" : ""
    def discrepancy_arg = (params.common_space_refine_unreliable && params.common_space_refine_max_discrepancy_px > 0)
        ? "--refine_max_discrepancy_px ${params.common_space_refine_max_discrepancy_px}"
        : ""
    def min_corr_arg = (params.common_space_refine_unreliable && params.common_space_refine_min_correlation > 0)
        ? "--refine_min_correlation ${params.common_space_refine_min_correlation}"
        : ""

    def lattice_arg = tile_lattice.name != 'NO_TILE_LATTICE' ? " --tile_lattice ${tile_lattice}" : ""
    """
    linum-align-mosaics-3d-from-shifts inputs shifts_xy.csv common_space --plan_only \
        ${slice_config_arg} ${excluded_args} ${refine_arg} ${discrepancy_arg} ${min_corr_arg}${lattice_arg}
    mv common_space/* .
    """

    stub:
    """
    printf 'slice_id,filename,shift_x_px,shift_y_px,height,width\n' > common_space_plan.csv
    for f in inputs/*.ome.zarr; do
        [ -e "\$f" ] || continue
        printf '0,%s,0.0,0.0,1,1\n' "\$(basename \$f)" >> common_space_plan.csv
    done
    """
}

// Measure the slant inside the slabs from the overlaps of neighbouring slabs.
process estimate_slab_slant {
    input:
    path "inputs/*"
    path plan

    output:
    path "slab_slant.json", emit: slant

    script:
    """
    linum-estimate-slab-slant inputs ${plan} slab_slant.json \
        --slicing_interval_mm ${params.registration_slicing_interval_mm}
    """

    stub:
    """
    printf '{"slant_x_px_per_plane": 0.0, "slant_y_px_per_plane": 0.0, "used": false}\n' > slab_slant.json
    """
}

// Shift one slice into the planned frame. The output keeps the name of the
// input, which is staged in a folder of its own for that reason.
process bring_to_common_space {
    input:
    tuple val(slice_id), val(name), path(mosaic, stageAs: "input/*"), val(shift_x), val(shift_y), val(height), val(width), path(slab_slant)

    output:
    path "${name}", emit: aligned

    script:
    def slant_arg = slab_slant.name != 'NO_SLAB_SLANT' ? " --slant_file ${slab_slant}" : ""
    """
    linum-apply-common-space-shift ${mosaic} ${name} \
        --shift_x_px=${shift_x} --shift_y_px=${shift_y} --shape ${height} ${width}${slant_arg}
    """

    stub:
    """
    mkdir -p ${name}
    """
}

process generate_common_space_preview {
    publishDir "${params.output}/common_space_previews", mode: 'copy'

    input:
    tuple val(slice_id), path(slice_zarr)

    output:
    path "slice_z${slice_id}_preview.png"

    script:
    """
    linum-screenshot-omezarr ${slice_zarr} "slice_z${slice_id}_preview.png"
    """

    stub:
    """
    touch slice_z${slice_id}_preview.png
    """
}

// Interpolate a single missing slice via z-aware morphing (zmorph).
// Hard skip only when neighbours do not share tissue. An implausible warp
// morphs with T=I (--allow_identity). Flags are in the script block so
// -resume does not cache-hit a previous skip. See
// docs/SLICE_INTERPOLATION_FEATURE.md.
process interpolate_missing_slice {
    input:
    tuple val(missing_slice_id), path(slice_before), path(slice_after)

    output:
    path "slice_z${missing_slice_id}_interpolated.ome.zarr", optional: true, emit: zarr
    path "slice_z${missing_slice_id}_interpolated_preview.png", optional: true, emit: preview
    path "slice_z${missing_slice_id}_interpolated_diagnostics.json", emit: diagnostics
    path "slice_z${missing_slice_id}_manifest.csv", emit: manifest

    script:
    def preview_opt = params.interpolation_preview ? "--preview slice_z${missing_slice_id}_interpolated_preview.png" : ""
    def slab_opt = params.interpolation_reference_slab_size ? "--reference_slab_size ${params.interpolation_reference_slab_size}" : ""
    def fg_opt = params.interpolation_min_foreground_fraction != null ? "--min_foreground_fraction ${params.interpolation_min_foreground_fraction}" : ""
    def ncc_opt = params.interpolation_min_ncc_improvement != null ? "--min_ncc_improvement ${params.interpolation_min_ncc_improvement}" : ""
    def tissue_opt = params.interpolation_tissue_threshold != null ? "--tissue_threshold ${params.interpolation_tissue_threshold}" : ""
    def fg_vox_opt = params.interpolation_foreground_min_voxels != null ? "--foreground_min_voxels ${params.interpolation_foreground_min_voxels}" : ""
    """
    linum-interpolate-missing-slice ${slice_before} ${slice_after} \
        "slice_z${missing_slice_id}_interpolated.ome.zarr" \
        --method ${params.interpolation_method} \
        --blend_method ${params.interpolation_blend_method} \
        --registration_metric ${params.interpolation_registration_metric} \
        --max_iterations ${params.interpolation_max_iterations} \
        --overlap_search_window ${params.interpolation_overlap_search_window} \
        --min_overlap_correlation ${params.interpolation_min_overlap_correlation} \
        --registration_method euler \
        --allow_identity \
        ${slab_opt} \
        ${fg_opt} \
        ${ncc_opt} \
        ${tissue_opt} \
        ${fg_vox_opt} \
        --slice_id ${missing_slice_id} \
        --diagnostics slice_z${missing_slice_id}_interpolated_diagnostics.json \
        --manifest_entry slice_z${missing_slice_id}_manifest.csv \
        ${preview_opt}
    """

    stub:
    """
    mkdir -p slice_z${missing_slice_id}_interpolated.ome.zarr
    echo '{}' > slice_z${missing_slice_id}_interpolated_diagnostics.json
    printf 'slice_id,interpolated\n${missing_slice_id},true\n' > slice_z${missing_slice_id}_manifest.csv
    """
}

// Merge per-slice interpolation manifest fragments into slice_config.csv.
// See docs/NEXTFLOW_WORKFLOWS.md "Authoring Notes" for the two-input pattern.
process finalise_interpolation {
    publishDir "${params.output}", mode: 'copy'

    input:
    path slice_config
    path "fragments/*"

    output:
    path "slice_config_final.csv"
    path "*_metrics.json", optional: true, emit: metrics

    script:
    """
    linum-interpolate-missing-slice --finalise \\
        --slice_config_in ${slice_config} \\
        --slice_config_out slice_config_final.csv \\
        --fragments fragments
    """

    stub:
    """
    printf 'slice_id,use\n' > slice_config_final.csv
    """
}

// -----------------------------------------------------------------------------
// Registration Processes
// -----------------------------------------------------------------------------

process register_pairwise {
    input:
    tuple path(fixed_vol), path(moving_vol)

    output:
    path "*"

    script:
    def rotation_flag = params.registration_transform == 'translation' ? "--no_rotation" : "--enable_rotation"
    """
    dirname=\$(basename ${moving_vol} .ome.zarr)
    linum-register-pairwise ${fixed_vol} ${moving_vol} \$dirname \
        --slicing_interval_mm ${params.registration_slicing_interval_mm} \
        --search_range_mm ${params.registration_allowed_drifting_mm} \
        --moving_z_index ${params.moving_slice_first_index} \
        --max_rotation_deg ${params.registration_max_rotation} \
        --max_translation_px ${params.registration_max_translation} \
        --initial_alignment ${params.registration_initial_alignment} \
        ${rotation_flag}
    """

    stub:
    """
    dirname=\$(basename ${moving_vol} .ome.zarr)
    mkdir -p \$dirname
    touch \$dirname/transform.tfm
    """
}

// Optional: re-register slice pairs that have a manual transform, using the
// manual alignment as initialisation.  Produces a refined transform that
// combines the manual correction with a tight image-based residual correction.
// Only runs when params.refine_manual_transforms = true.
process refine_manual_transforms {
    input:
    tuple path(fixed_vol), path(moving_vol), path("auto_transforms"), path(manual_transforms)

    output:
    path "*"

    script:
    def manual_fp = Helpers.manualTransformsFingerprint(params)
    def manual_z_flag = params.use_manual_z_overlap ? "" : " --no-manual-z"
    // The stack joins the slabs one cut thickness apart when it takes Z from
    // the cut thickness and ignores the manual Z. Compare those planes then.
    // Emitted only in that case, so other runs keep their cached refinements.
    def joined_flag = (params.use_expected_z_overlap && !params.use_manual_z_overlap)
        ? " --slicing_interval_mm ${params.registration_slicing_interval_mm}" : ""
    def coarse_flag = params.refine_coarse_max_translation_px > 0
        ? " --coarse_max_translation_px ${params.refine_coarse_max_translation_px}" : ""
    def similarity_flag = params.refine_similarity != 'intensity' ? " --similarity ${params.refine_similarity}" : ""
    def coarse_min_flag = params.refine_coarse_min_ncc > 0 ? " --coarse_min_ncc ${params.refine_coarse_min_ncc}" : ""
    """
    # manual_transforms_fingerprint ${manual_fp}
    # refine_against_corrected_fixed 1
    # manual_z ${params.use_manual_z_overlap}
    dirname=\$(basename ${moving_vol} .ome.zarr)
    linum-refine-manual-transforms ${fixed_vol} ${moving_vol} auto_transforms \$dirname \
        --max_translation_px ${params.refine_max_translation_px} \
        --max_rotation_deg ${params.refine_max_rotation_deg} \
        --manual_transforms_dir ${manual_transforms} \
        --overlap_px ${params.refine_overlap_px}${manual_z_flag}${joined_flag}${coarse_flag}${similarity_flag}${coarse_min_flag} \
        -f
    """

    stub:
    """
    dirname=\$(basename ${moving_vol} .ome.zarr)
    mkdir -p \$dirname
    touch \$dirname/transform.tfm
    """
}

// Auto-exclude clusters of consecutive low-quality registrations by stamping
// auto_excluded/auto_exclude_reason into slice_config.csv; stack reads them
// via --slice_config and treats those slices as motor-only.
// See docs/NEXTFLOW_WORKFLOWS.md "Authoring Notes" for the two-input pattern.
process auto_exclude_slices {
    input:
    path "transforms/*"
    path slice_config_in

    output:
    // Not named like the input, see detect_rehoming_events.
    path "slice_config_auto_excluded.csv", emit: slice_config
    path "*_metrics.json", optional: true, emit: metrics

    script:
    """
    linum-auto-exclude-slices transforms ${slice_config_in} slice_config_auto_excluded.csv \
        --consecutive_threshold ${params.auto_exclude_consecutive} \
        --z_corr_threshold ${params.auto_exclude_z_corr}
    """

    stub:
    """
    printf 'slice_id,use\n' > slice_config_auto_excluded.csv
    """
}

// -----------------------------------------------------------------------------
// Stacking Processes
// -----------------------------------------------------------------------------

// Export lightweight data package for the manual alignment tool.
// Produces AIP images and copies pairwise transforms into a self-contained
// directory that can be downloaded and opened by the manual alignment widget.
process make_manual_align_package {
    input:
    tuple path("slices/*"), path("transforms/*")

    output:
    path ("manual_align_package"), emit: pkg

    script:
    // When interpolation is enabled, interpolated slices live in a separate
    // publish dir (interpolate_missing_slice/) rather than bring_to_common_space/.
    // Pass that directory so the plugin's SSH reader can locate them.
    def interp_dir_opt = params.interpolate_missing_slices
        ? "--interpolated_slices_remote_dir ${params.output}/interpolate_missing_slice"
        : ""
    """
    linum-export-manual-align slices transforms manual_align_package \
        --level ${params.manual_align_level} \
        --slices_remote_dir ${params.output}/bring_to_common_space \
        ${interp_dir_opt}
    """

    stub:
    """
    mkdir -p manual_align_package
    """
}

// Stacking: assembles common-space slices into a 3D volume using motor positions
// for XY placement, pairwise registration for rotation/translation refinement,
// and correlation or physics-based Z-matching.
// Always 'symlink': downstream stages (correct_bias_field, generate_report,
// align_to_ras) may be enabled later with -resume, in which case 'move'
// would strip companion files from the workdir and leave the resumed
// run waiting on staged inputs that no longer exist.
process stack {
    publishDir { "${params.output}/${task.process}" }, mode: 'symlink', saveAs: { fn -> fn.endsWith('.ome.zarr') ? null : fn }

    input:
    tuple path("slices/*"), path(shifts_file), path("transforms/*"), path(slice_config), val(subject_name), val(slice_ids_str)

    output:
    tuple path("${subject_name}.ome.zarr"), path("${subject_name}.ome.zarr.zip"), path("${subject_name}.png"), path("${subject_name}_annotated.png"), emit: volume
    path ("*_metrics.json"), optional: true, emit: metrics
    path ("z_matches.csv"), optional: true, emit: z_matches
    path ("stacking_decisions.csv"), optional: true, emit: stacking_decisions
    path ("slice_config_stacked.csv"), optional: true, emit: slice_config

    script:
    def gpu_flag = params.use_gpu ? " --use_gpu" : " --no-use_gpu"
    // Keep overlap z-gain and blend-refine flags in this script block (not
    // only Helpers.groovy) so they participate in the Nextflow task hash.
    def overlap_z_gain_flag = params.stack_overlap_z_gain
        ? " --overlap_z_gain --overlap_z_gain_threshold ${params.stack_overlap_z_gain_threshold} --overlap_z_gain_min_overlap ${params.stack_overlap_z_gain_min_overlap} --overlap_z_gain_clamp_lo ${params.stack_overlap_z_gain_clamp_lo} --overlap_z_gain_clamp_hi ${params.stack_overlap_z_gain_clamp_hi}"
        : " --no-overlap_z_gain"
    // Explicit --blend/--no-blend so a subject-config false cannot cache-hit a
    // hashed task that still mixed overlap (focused_franklin hit d5/49159b).
    def blend_flag = params.stack_blend_enabled ? " --blend" : " --no-blend"
    def flatten_flag = " --no-flatten_z_profile"
    def outline_flag = " --max_outline_step_px 0"
    // Both values of each switch are passed, so the default of the script
    // cannot decide. An empty flag for false once left the notch on.
    def notch_flag = params.stack_notch_seams ? " --notch_slice_seams" : " --no-notch_slice_seams"
    // The depth trend of the slabs before the joints replaces the one after the stack.
    def depth_gain_flag = params.stack_slab_depth_trend
        ? " --no-local_depth_gain --local_depth_gain_slabs ${params.stack_local_depth_gain_slabs} --slab_depth_trend --slab_depth_trend_max_gain ${params.stack_slab_depth_trend_max_gain}"
        : params.stack_local_depth_gain
        ? " --local_depth_gain --local_depth_gain_slabs ${params.stack_local_depth_gain_slabs}"
        : " --no-local_depth_gain"
    // Emitted only when set, so subjects that leave it at 0 keep their cached stack.
    def cut_face_flag = params.stack_blend_cut_face_planes > 0 ? " --blend_cut_face_planes ${params.stack_blend_cut_face_planes}" : ""
    def zreg_flag = params.z_overlap_from_registration ? " --z_from_registration" : ""
    // Emitted only when set, so subjects that leave them off keep their cached stack.
    def zstep_flag = params.stack_z_step_from_structure ? " --z_step_from_structure --z_step_search_vox ${params.stack_z_step_search_vox}" : ""
    def surface_flag = params.stack_mask_above_surface_planes > 0 ? " --mask_above_surface_planes ${params.stack_mask_above_surface_planes}" : ""
    def joint_gap_flag = params.stack_fill_joint_gap_planes > 0 ? " --fill_joint_gap_planes ${params.stack_fill_joint_gap_planes}" : ""
    def joint_level_flag = params.stack_joint_level_planes > 0 ? " --joint_level_planes ${params.stack_joint_level_planes}" : ""
    def joint_profile_flag = params.stack_joint_profile_lift
        ? " --joint_profile_lift --joint_profile_max_lift ${params.stack_joint_profile_max_lift} --joint_profile_drop_lift ${params.stack_joint_profile_drop_lift}"
        : ""
    // A change of the lift itself: on its own line only when the lift is on, so the other subjects keep their stack.
    def joint_profile_marker = params.stack_joint_profile_lift ? "\n    # joint_profile_lift_held_to_own_top 1" : ""
    // A change of the slab gains: on its own line only when the depth trend is on, which is when they are measured.
    def slab_gain_marker = params.stack_slab_depth_trend ? "\n    # slab_gain_level_on_tissue_rim 1" : ""
    def surface_handover_flag = params.stack_surface_handover_planes > 0 ? " --surface_handover_planes ${params.stack_surface_handover_planes}" : ""
    def ignore_manual_z_flag = params.use_manual_z_overlap ? "" : " --ignore_manual_z"
    // In the hashed script block so a default-only Python change cannot cache-hit.
    def blend_tissue_flag = " --blend_tissue_threshold ${params.stack_overlap_z_gain_threshold}"
    def blend_refine_flag = " --blend_refinement_px ${params.blend_refinement_px} --blend_refinement_ncc_min_improve ${params.blend_refinement_ncc_min_improve} --blend_refinement_ncc_min_absolute ${params.blend_refinement_ncc_min_absolute ?: 0.2}"
    def slice_step_flag = " --max_slice_step_px ${params.stack_max_slice_step_px}"
    def options = Helpers.stackBlendingArgs(params) + Helpers.stackZMatchingArgs(params) + Helpers.stackPairwiseTransformArgs(params) + Helpers.stackSliceConfigArg(slice_config) + Helpers.stackManualOverrideArg(params) + Helpers.stackCumulativeArgs(params) + Helpers.stackSmoothingArgs(params) + " --no_xy_shift" + gpu_flag + Helpers.pyramidArgs(params) + overlap_z_gain_flag + blend_flag + blend_tissue_flag + blend_refine_flag + slice_step_flag + flatten_flag + outline_flag + notch_flag + depth_gain_flag + cut_face_flag + zreg_flag + ignore_manual_z_flag + zstep_flag + surface_flag + joint_gap_flag + joint_level_flag + joint_profile_flag + surface_handover_flag

    def annotated_args = Helpers.annotatedScreenshotArgs(params, slice_ids_str)
    def manual_fp = Helpers.manualTransformsFingerprint(params)
    """
    # manual_transforms_fingerprint ${manual_fp}
    # gap_bridge_skip_id_step 1
    # paste_tissue_no_blend 1
    # no_cascade_slice_scale 1
    # stack_keep_cut_face 1
    # restore_accum_pairwise_xy 1
    # manual_gap_chain 1
    # manual_euler_one_rigid 1
    # seam_snap_8 1
    # seam_feather_8px 1
    # registration_z_clamp 1
    # keep_manual_low_zcorr 1
    # flatten_slice_z 1
    # preview_tissue_center 1
    # outline_step_36 1
    # slice_median_match 1
    # flatten_z_repeat 1
    # no_z_band_suppress 1
    # z_from_registration 1
    # manual_z_when_off 1
    # good_stack_geometry 1
    # notch_slice_seams 1
    # annotated_panel_vmax 1
    # rim_keeps_own_value 1
    # z_step_at_cut_face 1, z_step_shift_cap 1
    # z_step_checked_shift 2, z_step_second_fit 1
    # joint_level_at_handover 1
    # joint_at_surface_of_whole_window_slabs 1${joint_profile_marker}${slab_gain_marker}
    linum-stack-slices-motor slices ${shifts_file} ${subject_name}.ome.zarr ${options}
    # One Zarr ZipStore archive that zarr opens in place: the keys of the store at the root of the
    # archive, stored (the chunks are zstd-compressed already, deflating gains nothing).
    echo "[stack] packing the volume into a Zarr ZipStore"
    linum-pack-zarr-zipstore ${subject_name}.ome.zarr ${subject_name}.ome.zarr.zip
    echo "[stack] drawing the overview pictures"
    linum-screenshot-omezarr ${subject_name}.ome.zarr ${subject_name}.png
    linum-screenshot-omezarr-annotated ${subject_name}.ome.zarr ${subject_name}_annotated.png ${annotated_args}
    """

    stub:
    """
    mkdir -p ${subject_name}.ome.zarr
    touch ${subject_name}.ome.zarr.zip
    touch ${subject_name}.png
    touch ${subject_name}_annotated.png
    """
}

// Post-stacking N4 bias field correction.
// Always 'symlink' so the work-dir files survive for downstream consumers
// (generate_report, align_to_ras).  Using 'move' would silently strip the
// .zip / .png companions from the workdir; if `align_to_ras_enabled` is
// later flipped on with -resume, the cached `correct_bias_field` outputs
// would reference vanished files and `align_to_ras` would queue forever
// waiting for inputs that can never be staged.
process correct_bias_field {
    cpus params.processes

    publishDir { "${params.output}/${task.process}" }, mode: 'symlink', saveAs: { fn -> fn.endsWith('.ome.zarr') ? null : fn }

    input:
    tuple path(stacked_zarr), val(subject_name), val(n_slices), val(slice_ids_str)

    output:
    tuple path("${subject_name}.ome.zarr"), path("${subject_name}.ome.zarr.zip"), path("${subject_name}.png"), path("${subject_name}_annotated.png")

    script:
    def bias_mode = params.correct_bias_field ? params.bias_mode : "mask_only"
    def n_slices_opt = n_slices > 0 ? "--n_serial_slices ${n_slices}" : ""
    def annotated_args = Helpers.annotatedScreenshotArgs(params, slice_ids_str)
    def backend_flag = params.use_gpu ? "auto" : "cpu"
    def hm_flag = params.bias_histogram_match ? "--histogram_match" : "--no-histogram_match"
    def hm_perz_flag = params.bias_histogram_match_per_zplane ? "--histogram_match_per_zplane" : "--no-histogram_match_per_zplane"
    def tissue_thresh_flag = params.bias_tissue_threshold != null ? "--tissue_threshold ${params.bias_tissue_threshold}" : ""
    def zprofile_flag = params.bias_zprofile_smooth_sigma != null ? "--zprofile_smooth_sigma ${params.bias_zprofile_smooth_sigma}" : ""
    def zprofile_eq_flag = params.bias_zprofile_equalize ? "--zprofile_equalize" : "--no-zprofile_equalize"
    def z_smooth_flag = params.bias_z_smooth_sigma ? "--z_smooth_sigma ${params.bias_z_smooth_sigma}" : ""
    def zero_mask_flag = params.bias_zero_outside_mask ? "--zero_outside_mask" : "--no-zero_outside_mask"
    def zero_mask_mode_flag = "--zero_mask_mode ${params.bias_zero_mask_mode}"
    def zero_mask_dilate_flag = "--zero_mask_dilate_px ${params.bias_zero_mask_dilate_px}"
    def mask_scale_flag = params.bias_mask_threshold_scale != 1.0 ? "--mask_threshold_scale ${params.bias_mask_threshold_scale}" : ""
    def mask_component_flag = params.bias_mask_min_component_fraction > 0 ? "--mask_min_component_fraction ${params.bias_mask_min_component_fraction}" : ""
    // Emitted only when set, so runs that do not use them keep their cache.
    def mask_opening_flag = params.bias_mask_opening_px > 0 ? "--mask_opening_px ${params.bias_mask_opening_px}" : ""
    def harmonize_on = params.bias_slab_gain || params.bias_band_sigma_px > 0 || params.bias_target_tissue_level > 0
    def slab_gain_flag = params.bias_slab_gain ? "--slab_gain" : ""
    def band_flag = params.bias_band_sigma_px > 0 ? "--band_sigma_px ${params.bias_band_sigma_px}" : ""
    def target_level_flag = params.bias_target_tissue_level > 0 ? "--target_tissue_level ${params.bias_target_tissue_level}" : ""
    def slab_blend_flag = harmonize_on && params.stack_blend_cut_face_planes > 0 ? "--slab_blend_planes ${params.stack_blend_cut_face_planes}" : ""
    def harmonize_flags = [mask_opening_flag, slab_gain_flag, band_flag, target_level_flag, slab_blend_flag]
        .findAll { flag -> flag }
        .collect { flag -> " ${flag}" }
        .join('')
    def gpu_pin_block = Helpers.gpuPinBlock(params, "correct_bias_field ${subject_name}")
    """
    ${gpu_pin_block}
    # Host-copy GPU volumes before zarr write (zarr rejects CuPy arrays).
    linum-correct-bias-field ${stacked_zarr} ${subject_name}.ome.zarr \
        ${n_slices_opt} \
        --mode ${bias_mode} \
        --strength ${params.bias_strength} \
        --backend ${backend_flag} \
        --n_processes ${task.cpus} \
        --verbose \
        ${hm_flag} \
        ${hm_perz_flag} \
        ${tissue_thresh_flag} \
        ${zprofile_flag} \
        ${zprofile_eq_flag} \
        ${z_smooth_flag} \
        ${zero_mask_flag} \
        ${zero_mask_mode_flag} \
        ${zero_mask_dilate_flag} \
        ${mask_scale_flag} \
        ${mask_component_flag}${harmonize_flags} \
        ${Helpers.pyramidArgs(params)}

    # One Zarr ZipStore archive that zarr opens in place: the keys of the store at the root of the
    # archive, stored (the chunks are zstd-compressed already, deflating gains nothing).
    echo "[correct_bias_field] packing the volume into a Zarr ZipStore"
    linum-pack-zarr-zipstore ${subject_name}.ome.zarr ${subject_name}.ome.zarr.zip

    echo "[correct_bias_field] drawing the overview pictures"
    linum-screenshot-omezarr ${subject_name}.ome.zarr ${subject_name}.png

    linum-screenshot-omezarr-annotated ${subject_name}.ome.zarr ${subject_name}_annotated.png ${annotated_args}
    """

    stub:
    """
    mkdir -p ${subject_name}.ome.zarr
    touch ${subject_name}.ome.zarr.zip
    touch ${subject_name}.png
    touch ${subject_name}_annotated.png
    """
}

// Atlas registration to Allen Mouse Brain Atlas. Always the final step when enabled.
process align_to_ras {
    // symlink, not move: mode 'move' strips zip/preview/tfm from the workdir,
    // so -resume can never cache-hit and always re-runs this "final" step.
    publishDir { "${params.output}/${task.process}" }, mode: 'symlink', saveAs: { fn ->
        fn.endsWith('.ome.zarr') ? null : fn
    }

    input:
    tuple path(stacked_zarr), path(zarr_zip), path(png), path(annotated_png)
    val subject_name

    output:
    path "${subject_name}_ras.ome.zarr"
    path "${subject_name}_ras.ome.zarr.zip"
    path "${subject_name}_ras_transform.tfm", optional: true, emit: transform
    path "${subject_name}_ras_preview.png", optional: true, emit: preview
    path "${subject_name}_ras_orientation_preview.png", optional: true, emit: orientation_preview

    script:
    def orientation_arg = params.ras_input_orientation ? "--input-orientation ${params.ras_input_orientation}" : ""
    // The rotation limit is appended to this argument so the script of a subject that does not set
    // it stays unchanged, and `-resume` keeps its cached alignment.
    def rotation_arg = params.ras_initial_rotation ? "--initial-rotation ${params.ras_initial_rotation}" : ""
    if (params.ras_max_rotation_deg) {
        rotation_arg += " --max-rotation-deg ${params.ras_max_rotation_deg}"
    }
    def preview_arg = params.allen_preview ? "--preview ${subject_name}_ras_preview.png" : ""
    def orientation_preview_arg = params.ras_orientation_preview ? "--orientation-preview ${subject_name}_ras_orientation_preview.png" : ""
    def ras_pyramid_opts = Helpers.pyramidArgs(params, '--n-levels')
    """
    # ras_reject_yaw 1, ras_initial_rotation_as_previewed 1
    linum-align-to-ras ${stacked_zarr} ${subject_name}_ras.ome.zarr \
        --allen-resolution ${params.allen_resolution} \
        --metric ${params.allen_metric} \
        --max-iterations ${params.allen_max_iterations} \
        --level ${params.allen_registration_level} \
        ${orientation_arg} ${rotation_arg} ${preview_arg} ${orientation_preview_arg} \
        ${ras_pyramid_opts}
    # One Zarr ZipStore archive that zarr opens in place: the keys of the store at the root of the
    # archive, stored (the chunks are zstd-compressed already, deflating gains nothing).
    echo "[align_to_ras] packing the volume into a Zarr ZipStore"
    linum-pack-zarr-zipstore ${subject_name}_ras.ome.zarr ${subject_name}_ras.ome.zarr.zip
    """

    stub:
    """
    mkdir -p ${subject_name}_ras.ome.zarr
    touch ${subject_name}_ras.ome.zarr.zip
    """
}
