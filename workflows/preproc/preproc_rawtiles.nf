#!/usr/bin/env nextflow
nextflow.enable.dsl = 2


workflow {
    if (params.use_old_folder_structure) {
        inputSlices = channel.fromPath("${params.input}/tile_x*_y*_z*/", type: 'dir')
            .map { path -> tuple(path.toString().substring(path.toString().length() - 2), path) }
            .groupTuple()
    }
    else {
        inputSlices = channel.fromPath("${params.input}/**/tile_x*_y*_z*/", type: 'dir')
            .map { path -> tuple(path.toString().substring(path.toString().length() - 2), path) }
            .groupTuple()
    }
    input_dir_channel = channel.fromPath("${params.input}", type: 'dir')

    // What is set by hand for single slices lives in slice_config.csv, next to
    // the grids. Here that is the galvo shift (column galvo_shift_override, in
    // A-lines). The value goes into the task of that slice only, so setting it
    // for one slice makes only that grid again on resume.
    def slice_config_file = file(params.slice_config ?: "${params.output}/slice_config.csv")
    def galvo_overrides = [:]
    if (slice_config_file.exists()) {
        // Split on the commas that are not inside a quoted cell (the notes can hold commas).
        def separator = /,(?=(?:[^"]*"[^"]*")*[^"]*$)/
        def lines = slice_config_file.readLines().findAll { line -> line.trim() }
        def header = lines[0].split(separator, -1).collect { cell -> cell.replace('"', '').trim() }
        def id_column = header.indexOf('slice_id')
        def shift_column = header.indexOf('galvo_shift_override')
        if (id_column >= 0 && shift_column >= 0) {
            galvo_overrides = lines.drop(1).collectEntries { line ->
                def cells = line.split(separator, -1)
                def value = cells.size() > shift_column ? cells[shift_column].replace('"', '').trim() : ''
                value ? [(cells[id_column].replace('"', '').trim().toInteger()): new BigDecimal(value).intValueExact()] : [:]
            }
        }
        log.info("Slice config: ${slice_config_file} (galvo shift set by hand for ${galvo_overrides.size()} slice(s): ${galvo_overrides})")
    }
    grid_input = inputSlices.map { slice_id, tiles ->
        def forced = slice_id.toString().isInteger() ? galvo_overrides[slice_id.toString().toInteger()] : null
        tuple(slice_id, tiles, forced != null ? forced.toString() : '')
    }

    // Generate a 3D mosaic grid at full resolution
    create_mosaic_grid(grid_input)

    // [Optional] Generate AIP images from mosaic grids for QC visualization
    if (params.generate_aips) {
        generate_aip(create_mosaic_grid.out)
    }

    // [Optional] Generate orthogonal view previews of mosaic grids.
    // The preview is drawn from the coarsest pyramid level. With
    // pyramid_resolutions set that is a small array; without it the grid has
    // only its full-resolution level and each preview reads the whole grid,
    // which is why maxForks 1 on the process keeps the screenshots sequential.
    if (params.generate_previews) {
        generate_mosaic_preview(create_mosaic_grid.out)
    }

    // Estimate XY shifts from metadata
    estimate_xy_shifts_from_metadata(input_dir_channel)

    // Generate slice configuration file (for controlling which slices to use in reconstruction)
    if (params.generate_slice_config) {
        // Combine shifts file with input directory for optional galvo detection
        slice_config_input = estimate_xy_shifts_from_metadata.out.combine(input_dir_channel)
        generate_slice_config(slice_config_input, slice_config_file.toString())
    }
}

// Workflow Description
// Convert raw S-OCT tiles into mosaic grids and xy shifts
// Input: Directory containing raw data set tiles
// Output: Mosaic grids and xy shifts
//
// Parameters are defined in nextflow.config

process create_mosaic_grid {
    publishDir "${params.output}", mode: 'link'

    input:
    tuple val(slice_id), path(tiles), val(forced_galvo_shift)

    output:
    tuple val(slice_id), path("*.ome.zarr")

    script:
    def options: String = ""
    options += params.fix_galvo_shift ? "--fix_galvo_shift" : "--no-fix_galvo_shift"
    options += " "
    options += params.fix_camera_shift ? "--fix_camera_shift" : "--no-fix_camera_shift"
    options += " "
    options += params.preprocess ? "--preprocess" : "--no-preprocess"
    // Select GPU or CPU script based on use_gpu parameter
    def gpu_opts: String = params.use_gpu ? "--use_gpu --galvo_threshold ${params.galvo_confidence_threshold}" : "--no-use_gpu"
    // Extra pyramid levels (e.g. 10 um next to the native grid). Empty when the
    // parameter is unset, so the command of a grid without levels is unchanged.
    def pyramid_res: String = [params.pyramid_resolutions].flatten().findAll { r -> r != null && r.toString().trim() }.join(' ')
    def pyramid_opts: String = pyramid_res ? " --pyramid_resolutions ${pyramid_res}" : ""
    // Galvo shift set by hand for this slice (galvo_shift_override in slice_config.csv). Empty for
    // every other slice, so their command, and their cached grid, is unchanged.
    def galvo_shift_opt: String = forced_galvo_shift ? " --galvo_shift ${forced_galvo_shift}" : ""
    """
    linum-create-mosaic-grid-3d mosaic_grid_3d_z${slice_id}.ome.zarr --from_tiles_list ${tiles} --resolution ${params.resolution} --n_processes ${params.processes} --axial_resolution ${params.axial_resolution} --sharding_factor ${params.sharding_factor} ${options} ${gpu_opts}${pyramid_opts}${galvo_shift_opt}
    """

    stub:
    """
    mkdir -p mosaic_grid_3d_z${slice_id}.ome.zarr
    """
}

process generate_aip {
    publishDir "${params.output}/aips", mode: 'copy'

    input:
    tuple val(slice_id), path(mosaic_grid)

    output:
    tuple val(slice_id), path("aip_z${slice_id}.png")

    script:
    def gpu_opts: String = params.use_gpu ? "--use_gpu" : "--no-use_gpu"
    """
    linum-aip-png ${mosaic_grid} aip_z${slice_id}.png ${gpu_opts}
    """

    stub:
    """
    touch aip_z${slice_id}.png
    """
}

process generate_mosaic_preview {
    maxForks 1
    publishDir "${params.output}/previews", mode: 'copy'

    input:
    tuple val(slice_id), path(mosaic_grid)

    output:
    path "mosaic_grid_z${slice_id}_preview.png"

    script:
    """
    linum-screenshot-omezarr ${mosaic_grid} mosaic_grid_z${slice_id}_preview.png --level -1
    """

    stub:
    """
    touch mosaic_grid_z${slice_id}_preview.png
    """
}

process estimate_xy_shifts_from_metadata {
    cpus params.processes
    publishDir "${params.output}", mode: 'copy'

    input:
    path input_dir

    output:
    path "shifts_xy.csv"

    script:
    """
    linum-estimate-xy-shift-from-metadata ${input_dir} shifts_xy.csv --n_processes ${params.processes}
    """

    stub:
    """
    printf 'fixed_id,moving_id,x_shift,y_shift,x_shift_mm,y_shift_mm\n' > shifts_xy.csv
    """
}

process generate_slice_config {
    publishDir "${params.output}", mode: 'copy'

    input:
    tuple path(shifts_file), path(input_dir)
    // The config that is published already, as a path and not as a staged
    // file: this step replaces that file, and a staged input that its own
    // output changes would run again on every resume.
    val existing_config

    output:
    path "slice_config.csv"

    script:
    def galvo_opts: String = params.detect_galvo ? "--detect_galvo --tiles_dir ${input_dir} --galvo_threshold ${params.galvo_confidence_threshold}" : ""
    def exclude_first_opt: String = params.exclude_first_slices > 0 ? "--exclude_first ${params.exclude_first_slices}" : "--exclude_first 0"
    """
    linum-generate-slice-config ${shifts_file} slice_config.csv --from_shifts ${exclude_first_opt} ${galvo_opts} --existing ${existing_config}
    """

    stub:
    """
    if [ -f "${existing_config}" ]; then cp "${existing_config}" slice_config.csv; else printf 'slice_id,use\n' > slice_config.csv; fi
    """
}
