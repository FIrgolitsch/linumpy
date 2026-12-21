"""Write the report page from the data of a run.

The page answers, in this order: what came out, what to look at, how each
slice did, what each stage of the pipeline measured, and how the run was made.
Every chart has slices on its horizontal axis, and a mark, a row of the slice
table and a picture of the same slice lead to one another.
"""

import re
from datetime import datetime
from html import escape
from statistics import median
from typing import TYPE_CHECKING, Any

from linumpy.report import charts
from linumpy.report.findings import LOOK, Finding, flagged_slices, robust_outliers, series, slice_list, stage_moves
from linumpy.report.page import CSS, JS

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from linumpy.report.collect import RunData, SliceRecord
    from linumpy.report.images import ImageSet

#: Parameters that say where the run reads and writes; they differ in every run.
RUN_SPECIFIC = {"input", "output", "subject_name", "shifts_xy", "slice_config", "scratch_dir"}

_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def seconds(text: str) -> float:
    """Read a Nextflow duration such as ``1h 5m 21s`` or ``450ms``."""
    total = 0.0
    for number, unit in re.findall(r"([\d.]+)\s*(ms|s|m|h|d)", text or ""):
        total += float(number) * _UNITS[unit]
    return total


def duration(value: float) -> str:
    """Write seconds as ``1 h 05 min``, ``3 min 30 s`` or ``12 s``."""
    value = max(0.0, value)
    if value >= 3600:
        return f"{int(value // 3600)} h {int(value % 3600 // 60):02d} min"
    if value >= 60:
        return f"{int(value // 60)} min {int(value % 60):02d} s"
    return f"{value:.0f} s" if value >= 10 else f"{value:.1f} s"


def _same(value: Any, default: str) -> bool:
    text = _show(value).strip().strip("'\"")
    if text.lower() == default.lower():
        return True
    try:
        return abs(float(text) - float(default)) <= 1e-9 * max(1.0, abs(float(default)))
    except ValueError:
        return False


def changed_parameters(data: RunData) -> tuple[list[tuple[str, str, str, str]], list[tuple[str, str]]]:
    """Return the parameters that differ from the pipeline defaults, and those the pipeline does not define.

    Returns
    -------
    list of (name, value, default, comment)
        Parameters set to something other than the default.
    list of (name, value)
        Parameters of the run that the pipeline's own configuration does not list.
    """
    changed, unknown = [], []
    for name, value in sorted(data.params.items()):
        if name in RUN_SPECIFIC:
            continue
        if name not in data.defaults:
            if data.defaults:
                unknown.append((name, _show(value)))
            continue
        default, comment = data.defaults[name]
        if not _same(value, default):
            changed.append((name, _show(value), default, comment))
    return changed, unknown


def _show(value: Any) -> str:
    """Write a parameter value the way a Nextflow configuration does."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _float(value: Any) -> float:
    try:
        return float(value)
    except TypeError, ValueError:
        return float("nan")


def _num(value: Any, digits: int = 2) -> str:
    if value is None or isinstance(value, bool):
        return "&ndash;"
    try:
        number = float(value)
    except TypeError, ValueError:
        return escape(str(value))
    if number.is_integer() and abs(number) < 1e6:
        return f"{int(number)}"
    return f"{number:.{digits}f}"


def _picture(images: ImageSet, key: str, caption: str) -> str:
    if key not in images.urls:
        return ""
    thumb, full = images.urls[key]
    return (
        f'<figure><img src="{thumb}" data-full="{full}" alt="{escape(caption)}" loading="lazy">'
        f"<figcaption>{escape(caption)}</figcaption></figure>"
    )


def _section(anchor: str, title: str, lead: str, body: str) -> str:
    if not body.strip():
        return ""
    return f'<section id="{anchor}"><h2>{escape(title)}</h2><p class="lead">{lead}</p>{body}</section>'


def _chart(title: str, hint: str, svg: str, legend: str = "") -> str:
    if not svg:
        return ""
    return f'<h3>{escape(title)}</h3><p class="hint">{hint}</p>{legend}{svg}'


def _facts(items: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div class="fact"><b>{value}</b><span>{escape(label)}</span></div>' for label, value in items if value)
    return f'<div class="facts">{cells}</div>' if cells else ""


def _summary(data: RunData, findings: list[Finding], images: ImageSet) -> str:
    shape = data.stack.get("output_shape")
    resolution = data.stack.get("resolution")
    size = ""
    if isinstance(shape, list) and isinstance(resolution, list) and len(shape) == 3 == len(resolution):
        size = " &times; ".join(f"{_float(s) * _float(r):.1f}" for s, r in zip(shape, resolution, strict=True)) + " mm"
    joints = [j for j in data.joints if not j.is_gap]
    measured = sum(1 for j in joints if j.source == "measured")
    look = sum(1 for f in findings if f.level == LOOK)
    items = [
        ("slices in the volume", str(len(data.slices))),
        ("slices left out", str(len(data.excluded)) if data.slice_config_source else ""),
        ("voxels: depth, rows, columns", " &times; ".join(str(s) for s in shape) if isinstance(shape, list) else ""),
        (
            "size at "
            + (f"{1000 * resolution[0]:g} µm" if isinstance(resolution, list) and resolution else "full resolution"),
            size,
        ),
        ("joints with a measured depth", f"{measured} of {len(joints)}" if joints else ""),
        (
            "atlas alignment",
            "done" if "overview/atlas" in images.urls else ("off" if not _on(data, "align_to_ras_enabled") else "missing"),
        ),
        ("things to look at", str(look)),
    ]
    made = data.run.get("generated", "")
    lead = (
        f"Reconstruction of <strong>{escape(data.subject)}</strong>, report made {escape(made)}. "
        "It is built from the measurements each pipeline step wrote; no volume was opened for it."
    )
    pictures = (
        _picture(images, "overview/stack_annotated", "The stacked volume, with the slice of each slab at the side")
        + _picture(images, "overview/atlas", "Before and after the atlas alignment, with the Allen template")
        + _picture(images, "overview/stack", "Three sections through the stacked volume")
    )
    body = _facts(items) + (f'<div class="pictures">{pictures}</div>' if pictures else "")
    return f'<section id="summary"><h1>{escape(data.subject)}</h1><p class="lead">{lead}</p>{body}</section>'


def _on(data: RunData, name: str) -> bool:
    return str(data.params.get(name, "")).strip().lower() == "true"


def _findings(findings: list[Finding]) -> str:
    if not findings:
        items = (
            '<li class="clear"><span class="tag">✓ nothing flagged</span>No slice or joint stands out from the rest of this brain.'
            '<span class="detail">That is a statement about the measurements below, not about the anatomy: look at the pictures too.</span></li>'
        )
    else:
        items = ""
        for finding in findings:
            css, tag = ("look", "▲ look at this") if finding.level == LOOK else ("", "● note")
            items += (
                f'<li class="{css}"><span class="tag">{tag}</span><a href="#{finding.section}">{escape(finding.title)}</a>'
                f'<span class="detail">{escape(finding.detail)}</span></li>'
            )
    lead = (
        "A value is compared with the other slices of this brain, and a joint with the slicing interval. "
        "“Look at this” marks what usually shows in the volume; a note is context."
    )
    return (
        f'<section id="findings"><h2>What to look at</h2><p class="lead">{lead}</p><ul class="findings">{items}</ul></section>'
    )


def _slice_table(data: RunData, findings: list[Finding], images: ImageSet) -> str:
    flags = flagged_slices(findings)
    joints = {j.moving_id: j for j in data.joints}
    ordered = sorted(data.slices)
    moved = stage_moves(data)

    columns: list[tuple[str, str, Callable[[SliceRecord], Any], int, str]] = [
        ("Tiles", "Tiles of the mosaic", lambda r: r.value("stitch", "num_tiles"), 0, ""),
        (
            "Seam fix px",
            "Mean correction of the tile positions at the seams",
            lambda r: r.value("stitch", "mean_refinement"),
            2,
            "high",
        ),
        (
            "Seam match",
            "Correlation across tile seams after the illumination correction",
            lambda r: r.value("illumination", "seam_pearson"),
            2,
            "low",
        ),
        (
            "Surface",
            "Plane of the scan where the tissue surface was found",
            lambda r: r.value("crop", "detected_interface_depth"),
            0,
            "both",
        ),
        ("Agarose", "Share of the field that is agarose", lambda r: r.value("normalize", "agarose_coverage"), 2, "both"),
        ("Background", "Mean level of the agarose", lambda r: r.value("normalize", "mean_background"), 2, "both"),
    ]
    outliers = {
        name: set(robust_outliers(series(data, getter), k=5.0, side=side)) if side else set()
        for name, _hint, getter, _digits, side in columns
    }
    head = '<th data-sort class="text" title="Slice number">Slice</th><th class="text">Notes</th>'
    head += "".join(f'<th data-sort title="{escape(hint)}">{escape(name)}</th>' for name, hint, *_ in columns)
    head += (
        '<th data-sort title="Distance the stage moved the sample from the slice before">Stage move px</th>'
        '<th data-sort title="Planes between the cut face of the slab above and of this slab">Depth step</th>'
        '<th class="text" title="How the depth step was set">Set by</th>'
        '<th data-sort title="Score of the depth match">Match</th>'
        '<th data-sort title="What the image registration still finds sideways after placement">Sideways px</th>'
    )
    rows, templates = [], []
    for sid in ordered:
        record = data.slices[sid]
        notes = "".join(
            f'<span class="pill look">{escape(label)}</span>'
            for column, label in (
                ("signal_lost", "signal lost"),
                ("interpolated", "interpolated"),
                ("auto_excluded", "auto-excluded"),
            )
            if str(record.config.get(column, "")).strip().lower() in {"true", "1", "yes", "y", "t"}
        )
        for finding in flags.get(sid, []):
            if finding.tag in ("signal lost", "interpolated", "auto excluded"):
                continue
            css = "pill look" if finding.level == LOOK else "pill"
            notes += f'<a class="{css}" href="#{finding.section}" title="{escape(finding.title)}">{escape(finding.tag or "flagged")}</a>'
        cells = f'<td data-v="{sid}">z{sid:02d}</td><td class="text">{notes}</td>'
        for name, _hint, getter, digits, _side in columns:
            value = getter(record)
            css = ' class="flag"' if sid in outliers[name] else ""
            cells += f'<td{css} data-v="{value if value is not None else ""}">{_num(value, digits)}</td>'
        cells += f'<td data-v="{moved.get(sid, "")}">{_num(moved.get(sid), 0)}</td>'
        joint = joints.get(sid)
        if joint:
            far = joint.step is not None and abs(joint.step - joint.nominal) >= 8
            residual = joint.pairwise.get("translation_magnitude")
            wide = isinstance(residual, (int, float)) and residual >= 5
            cells += (
                f'<td{" class=flag" if far else ""} data-v="{joint.step if joint.step is not None else ""}">{_num(joint.step, 0)}</td>'
                f'<td class="text{" flag" if joint.source in ("nominal", "gap") else " dim"}">{escape(_source_label(joint.source))}</td>'
                f'<td data-v="{joint.score if joint.source == "measured" and joint.score is not None else ""}">'
                f"{_num(joint.score) if joint.source == 'measured' else '&ndash;'}</td>"
                f'<td{" class=flag" if wide else ""} data-v="{residual if residual is not None else ""}">{_num(residual, 1)}</td>'
            )
        else:
            cells += '<td class="dim" data-v="">&ndash;</td><td class="text dim">first slab</td><td class="dim" data-v="">&ndash;</td><td class="dim" data-v="">&ndash;</td>'
        flagged = " data-flagged" if sid in flags or notes else ""
        rows.append(f'<tr class="slice" data-slice="{sid}"{flagged}>{cells}</tr>')
        pictures = "".join(
            _picture(images, f"{kind}/z{sid:02d}", caption)
            for kind, caption in (
                ("stitch", f"z{sid:02d} stitched"),
                ("common_space", f"z{sid:02d} placed in the common frame"),
                ("illumination", f"z{sid:02d} illumination correction"),
            )
        )
        if pictures:
            templates.append(f'<template id="pics-{sid}"><div class="pictures">{pictures}</div></template>')
    lead = (
        "One row per slab, in the order of the stack. A value in colour lies far from the other slices of this brain. "
        "Click a row for the pictures of that slice, a column name to sort."
    )
    toolbar = '<div class="toolbar"><label><input type="checkbox" id="only-flagged"> only slices with something flagged</label></div>'
    table = f'<div class="table-wrap"><table id="slice-table"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    left_out = ""
    if data.excluded:
        items = "".join(
            f"<li>z{sid:02d}: {escape((row.get('exclude_reason') or row.get('auto_exclude_reason') or row.get('notes') or 'no reason given').strip())}</li>"
            for sid, row in sorted(data.excluded.items())
        )
        left_out = f"<details><summary>{len(data.excluded)} slices left out of the volume</summary><ul>{items}</ul></details>"
    source = (
        f'<p class="hint">Slice list from <code>{escape(data.slice_config_source)}</code>.</p>'
        if data.slice_config_source
        else ""
    )
    return _section("slices", "Slices", lead, toolbar + table + left_out + source + "".join(templates))


def _source_label(source: str) -> str:
    return {
        "measured": "measured",
        "nominal": "slicing interval",
        "gap": "gap, not measured",
        "manual": "manual",
        "registration": "registration",
        "correlation": "correlation",
    }.get(source, source)


def _stitching(data: RunData) -> str:
    model = data.lattice.get("displacement_model") or {}
    facts = []
    transform = data.lattice.get("transform")
    if isinstance(transform, list) and len(transform) == 2:
        facts.append(("tile step, px", f"{transform[0][0]:.1f} &times; {transform[1][1]:.1f}"))
    if "theta_deg" in model:
        facts.append(("scan rotated against the stage", f"{model['theta_deg']:.2f}°"))
    if "Ox_fraction" in model:
        facts.append(("tile overlap, x and y", f"{100 * model['Ox_fraction']:.1f} % · {100 * model['Oy_fraction']:.1f} %"))
    if "n_pairs_used" in data.lattice:
        facts.append(
            (
                "tile pairs behind the lattice",
                f"{data.lattice['n_pairs_used']} of {data.lattice.get('n_pairs_pooled_total', '?')}",
            )
        )
    refinement = series(data, lambda r: r.value("stitch", "mean_refinement"))
    largest = series(data, lambda r: r.value("stitch", "max_refinement"))
    clamped = series(data, lambda r: r.value("stitch", "clamped_pairs"))
    pearson = series(data, lambda r: r.value("illumination", "seam_pearson"))
    body = _facts(facts)
    body += _chart(
        "Correction of the tile positions at the seams",
        "Mean over the tile pairs of a slice. One lattice places the tiles of every slice; this is what each seam still needed.",
        charts.slice_chart([("mean correction", refinement)], "px", robust_outliers(refinement, side="high", floor=1.0)),
    )
    body += _chart(
        "Largest correction in a slice",
        "One seam. A large value on a few slices points at a tile with little tissue; on many slices at a lattice that does not fit.",
        charts.slice_chart([("largest correction", largest)], "px", height=120),
    )
    body += _chart(
        "Tile pairs whose correction was held at the limit",
        "Pairs that wanted to move further than the pipeline allows. They are placed at the limit.",
        charts.slice_chart([("pairs at the limit", clamped)], "pairs", height=120),
    )
    body += _chart(
        "How well tiles match across their seams after the illumination correction",
        "Correlation of the two sides of the seams, 1 is a perfect match. A slice that falls below the others kept a tile pattern.",
        charts.slice_chart([("seam correlation", pearson)], "", robust_outliers(pearson, side="low", floor=0.1)),
    )
    return _section(
        "stitching",
        "Tiles and seams",
        "Each slice is a mosaic of tiles. The illumination of the tiles is evened out, and the tiles are placed on one lattice fitted for the whole brain.",
        body,
    )


def _depth_profile(data: RunData, findings: list[Finding]) -> str:
    depth = series(data, lambda r: r.value("crop", "detected_interface_depth"))
    marked = sorted({sid for f in findings if f.section == "depth_profile" for sid in f.slices})
    profiles = {sid: record.profile for sid, record in data.slices.items() if record.profile}
    pooled = data.pooled_profile
    facts = []
    if pooled:
        facts.append(("slabs in the pooled depth profile", f"{pooled.get('n_used', '?')}"))
        facts.append(("slabs left out of it", f"{pooled.get('n_excluded', 0)}"))
    cut = data.params.get("crop_interface_out_depth")
    if cut:
        facts.append(("depth kept below the surface", f"{cut} µm"))
    method = data.params.get("compensate_attenuation_method")
    if method and _on(data, "compensate_attenuation_enabled"):
        facts.append(("attenuation compensation", escape(str(method))))
    body = _facts(facts)
    body += _chart(
        "Plane where the tissue surface was found",
        "Counted from the top of the scan. Each slab is cut to start here. A surface at the very top means the tissue reached above the window.",
        charts.slice_chart([("surface", depth)], "plane", marked),
    )
    body += _chart(
        "Brightness against depth, one line per slab",
        "Each slab divided by its own brightest plane, before the depth correction. The slabs of one brain should fall on one curve; "
        "the flagged slabs are drawn in colour.",
        charts.profile_chart(profiles, marked),
        '<div class="legend"><span><i style="background:var(--faint)"></i>a slab</span>'
        '<span><i style="background:var(--look)"></i>a flagged slab</span></div>',
    )
    return _section(
        "depth_profile",
        "Surface and depth profile",
        "Signal falls with depth below the cut face. The surface of each slab is found, the slab is cut to start there, "
        "and one depth profile pooled over the brain is divided out.",
        body,
    )


def _intensity(data: RunData) -> str:
    background = series(data, lambda r: r.value("normalize", "mean_background"))
    spread = series(data, lambda r: r.value("normalize", "std_background"))
    coverage = series(data, lambda r: r.value("normalize", "agarose_coverage"))
    body = _chart(
        "Level of the agarose around the tissue",
        "Mean and spread per slice, on the scale all slices share. A drift along the brain is a drift of the light source or the focus.",
        charts.slice_chart([("mean", background), ("spread", spread)], "", robust_outliers(background, floor=0.5)),
        '<div class="legend"><span><i style="background:var(--data)"></i>mean</span>'
        '<span><i style="background:var(--data2)"></i>spread</span></div>',
    )
    body += _chart(
        "Share of the field that is agarose",
        "Falls and rises with the size of the tissue section. Where little agarose is in view, the background level rests on few pixels.",
        charts.slice_chart([("agarose", coverage)], "", robust_outliers(coverage, floor=0.25)),
    )
    return _section(
        "intensity",
        "Intensity scale",
        "Every slice is put on one intensity scale, read from the agarose around the tissue. No slice is matched to another.",
        body,
    )


def _placement(data: RunData, images: ImageSet) -> str:
    shift_x = {sid: r.plan_shift[0] for sid, r in data.slices.items() if r.plan_shift}
    shift_y = {sid: r.plan_shift[1] for sid, r in data.slices.items() if r.plan_shift}
    slant = data.slant
    facts = []
    if slant:
        if slant.get("used"):
            facts.append(
                (
                    "slant inside the slabs, px per plane (x, y)",
                    f"{slant.get('slant_x_px_per_plane', 0):+.3f} · {slant.get('slant_y_px_per_plane', 0):+.3f}",
                )
            )
            facts.append(("joints behind the slant", str(slant.get("n_joints", "?"))))
        else:
            facts.append(("slant inside the slabs", "measured, not removed"))
    for key, label in (
        ("n_unreliable", "slices with an unreliable stage position"),
        ("n_refined_image_based", "slices placed by the image instead"),
    ):
        if data.placement.get(key):
            facts.append((label, str(data.placement[key])))
    tx = {
        j.moving_id: float(j.pairwise["translation_x"])
        for j in data.joints
        if isinstance(j.pairwise.get("translation_x"), (int, float))
    }
    ty = {
        j.moving_id: float(j.pairwise["translation_y"])
        for j in data.joints
        if isinstance(j.pairwise.get("translation_y"), (int, float))
    }
    large = [
        j.moving_id
        for j in data.joints
        if isinstance(j.pairwise.get("translation_magnitude"), (int, float)) and j.pairwise["translation_magnitude"] >= 5
    ]
    slant_x = {j.moving_id: j.slant_shift[0] for j in data.joints if j.slant_shift}
    slant_y = {j.moving_id: j.slant_shift[1] for j in data.joints if j.slant_shift}
    two = (
        '<div class="legend"><span><i style="background:var(--data)"></i>x</span>'
        '<span><i style="background:var(--data2)"></i>y</span></div>'
    )
    body = _facts(facts)
    body += _chart(
        "Position of each slab in the common frame",
        "From the stage positions. A smooth curve is the sample drifting on the stage; a step is the stage moving it on purpose, or losing its place.",
        charts.slice_chart([("x", shift_x), ("y", shift_y)], "px"),
        two,
    )
    body += _chart(
        "What the image registration still finds between neighbouring slabs",
        "Sideways shift of each slab against the slab above, after placement. It is measured and not applied. Values near zero mean the stage positions fit the image.",
        charts.slice_chart([("x", tx), ("y", ty)], "px", large, baseline=0.0),
        two,
    )
    body += _chart(
        "Sideways shift between the bottom of a slab and the top of the next",
        "This is what the slant inside the slabs is measured from: the same tissue, seen deep in one slab and at the top of the next.",
        charts.slice_chart([("x", slant_x), ("y", slant_y)], "px", baseline=0.0),
        two,
    )
    extra = ""
    if data.shifts_text:
        extra += f"<details><summary>Stage positions: the analysis of the shifts file</summary><pre>{escape(data.shifts_text)}</pre></details>"
    drift = _picture(images, "overview/shifts", "Stage positions along the brain")
    if drift:
        extra += f'<details><summary>Stage positions: picture</summary><div class="pictures">{drift}</div></details>'
    return _section(
        "placement",
        "Placing the slabs sideways",
        "Each slab is placed from where the stage held the sample, not by registering it to its neighbour. "
        "The registration runs as a check, and the slant inside the slabs is taken out.",
        body + extra,
    )


def _depth(data: RunData) -> str:
    joints = [j for j in data.joints if j.step is not None]
    if not joints:
        return ""
    nominal = data.interval_planes
    marks = []
    for joint in joints:
        if joint.step is None:
            continue
        kind = joint.source if joint.source in ("measured", "nominal", "gap") else "other"
        # Across missing slices the step is shown per slicing interval, on the scale of the others.
        step = joint.step / max(1, joint.moving_id - joint.fixed_id)
        tip = f"z{joint.fixed_id:02d} → z{joint.moving_id:02d} · {joint.step} planes · {_source_label(joint.source)}"
        if joint.left_out:
            tip += f" · first {joint.left_out} planes left out"
        marks.append((joint.moving_id, float(step), kind, tip))
    plain = [j for j in joints if not j.is_gap]
    total = sum(j.step for j in plain if j.step is not None)
    expected = sum(j.nominal for j in plain)
    facts = [
        ("slicing interval", f"{nominal} planes"),
        ("joints measured", f"{sum(1 for j in plain if j.source == 'measured')} of {len(plain)}"),
        ("median step", f"{median(j.step for j in plain if j.step is not None):g} planes" if plain else ""),
        ("depth of the stack against the stage", f"{100 * (total / expected - 1):+.1f} %" if expected else ""),
    ]
    legend = (
        '<div class="legend"><span><i style="background:var(--data)"></i>measured</span>'
        '<span><i class="ring"></i>not measured, slicing interval used</span>'
        '<span><i style="background:var(--look)"></i>across missing slices</span>'
        '<span><i class="dash"></i>slicing interval</span></div>'
    )
    body = _facts(facts) + _chart(
        "Depth step into each slab",
        "Planes from the cut face of the slab above to the cut face of this slab. It is measured by matching tissue structure "
        "between the two slabs. A step far from the interval is a thick or thin cut, or a surface found too high or too low.",
        charts.joint_chart(marks, float(nominal)),
        legend,
    )
    odd = [
        j for j in joints if j.source != "measured" or (j.step is not None and abs(j.step - j.nominal) >= 5) or j.left_out >= 5
    ]
    if odd:
        with_slope = any(j.slope is not None for j in odd)
        rows = "".join(
            f'<tr><td class="text">z{j.fixed_id:02d} → z{j.moving_id:02d}</td><td>{j.step}</td><td>{j.nominal}</td>'
            f'<td class="text">{escape(_source_label(j.source))}{" (" + escape(j.reason) + ")" if j.reason else ""}</td>'
            f"<td>{_num(j.score) if j.source == 'measured' else '&ndash;'}</td>"
            + (f"<td>{_num(j.slope)}</td>" if with_slope else "")
            + f"<td>{j.left_out or ''}</td></tr>"
            for j in odd
        )
        slope_head = '<th title="Planes of the slab above per plane of this slab">Slope</th>' if with_slope else ""
        body += (
            f"<details open><summary>{len(odd)} joints that are not a plain measured step near the interval</summary>"
            '<div class="table-wrap"><table><thead><tr><th class="text">Joint</th><th>Step</th><th>Interval</th>'
            f'<th class="text">Set by</th><th>Match</th>{slope_head}'
            '<th title="First planes of the slab that were left out because it started above the interval">Left out</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></div></details>"
        )
    return _section(
        "depth",
        "Stacking the slabs in depth",
        "The slabs overlap in depth. How far below the slab above each one starts is measured at every joint; "
        "where it cannot be measured the slicing interval is used.",
        body,
    )


def _atlas(data: RunData, images: ImageSet) -> str:
    pictures = _picture(images, "overview/atlas", "Before, after, and the Allen template") + _picture(
        images,
        "overview/atlas_orientation",
        "The volume after the orientation code and the initial rotation, before registration",
    )
    facts = [
        ("orientation of the stack", escape(str(data.params.get("ras_input_orientation", "")))),
        ("initial rotation", escape(str(data.params.get("ras_initial_rotation", "")))),
    ]
    if data.atlas.get("rotation_deg"):
        facts.append(("rotation found, degrees", " · ".join(f"{v:g}" for v in data.atlas["rotation_deg"])))
    if data.atlas.get("translation_mm"):
        facts.append(("translation found, mm", " · ".join(f"{v:g}" for v in data.atlas["translation_mm"])))
    if not pictures and not data.atlas:
        return ""
    return _section(
        "atlas",
        "Atlas alignment",
        "The volume is turned to the atlas orientation and registered rigidly to the Allen template. "
        "Check left against right, and front against back: a registration can settle on a brain that is turned by 180°.",
        _facts(facts) + (f'<div class="pictures">{pictures}</div>' if pictures else ""),
    )


def _run(data: RunData) -> str:
    by_process: dict[str, dict[str, float]] = {}
    for row in data.trace:
        entry = by_process.setdefault(
            row.get("process", "?").rsplit(":", 1)[-1], {"tasks": 0, "cached": 0, "time": 0.0, "failed": 0}
        )
        entry["tasks"] += 1
        status = row.get("status", "")
        if status == "CACHED":
            entry["cached"] += 1
        elif status in ("FAILED", "ABORTED"):
            entry["failed"] += 1
        else:
            entry["time"] += seconds(row.get("realtime", ""))
    body = ""
    if by_process:
        ran = sum(e["tasks"] - e["cached"] for e in by_process.values())
        cached = sum(e["cached"] for e in by_process.values())
        total = sum(e["time"] for e in by_process.values())
        facts = [
            ("tasks run in this run", f"{ran:.0f}"),
            ("tasks reused from earlier runs", f"{cached:.0f}"),
            ("task time of this run, summed", duration(total)),
        ]
        rows = [
            (
                name,
                entry["time"],
                duration(entry["time"]) if entry["time"] else "reused",
                f"{entry['tasks'] - entry['cached']:.0f} run, {entry['cached']:.0f} reused"
                + (f", {entry['failed']:.0f} failed" if entry["failed"] else ""),
            )
            for name, entry in sorted(by_process.items(), key=lambda item: -item[1]["time"])
        ]
        body += _facts(facts) + "<h3>Task time by step</h3>"
        body += '<p class="hint">Summed over the tasks of a step that ran in this run. Tasks run side by side, so the sum is more than the wall time.</p>'
        body += charts.bar_rows(rows)
    if data.run.get("wall_seconds") is not None:
        body += _facts([("wall time from the start of the run to this report", duration(_float(data.run["wall_seconds"])))])
    changed, unknown = changed_parameters(data)
    if changed:
        rows_html = "".join(
            f'<tr><td class="text"><code>{escape(name)}</code></td><td class="text">{escape(value)}</td>'
            f'<td class="text dim">{escape(default)}</td><td class="text dim wrap">{escape(comment)}</td></tr>'
            for name, value, default, comment in changed
        )
        body += (
            f"<h3>Settings that differ from the pipeline defaults ({len(changed)})</h3>"
            '<p class="hint">Everything else ran with the default of this version of the pipeline.</p>'
            '<div class="table-wrap"><table><thead><tr><th class="text">Setting</th><th class="text">This run</th>'
            f'<th class="text">Default</th><th class="text">What it does</th></tr></thead><tbody>{rows_html}</tbody></table></div>'
        )
    if unknown:
        items = "".join(f"<li><code>{escape(name)}</code> = {escape(value)}</li>" for name, value in unknown)
        body += (
            f"<details><summary>{len(unknown)} settings of the run that this version of the pipeline does not define</summary>"
            f'<p class="hint">A setting from an older version, or a name with a typing error. The pipeline ignores them.</p><ul>{items}</ul></details>'
        )
    if data.params:
        items = "".join(
            f"<tr><td class='text'><code>{escape(k)}</code></td><td class='text'>{escape(_show(v))}</td></tr>"
            for k, v in sorted(data.params.items())
        )
        body += f'<details><summary>All {len(data.params)} settings</summary><div class="table-wrap"><table><tbody>{items}</tbody></table></div></details>'
    facts_run = []
    for key, label in (
        ("command", "Command"),
        ("run_name", "Nextflow run"),
        ("nextflow_version", "Nextflow"),
        ("started", "Started"),
        ("linumpy_commit", "linumpy commit"),
        ("linumpy_package", "linumpy version"),
    ):
        if data.run.get(key):
            facts_run.append(
                f"<tr><td class='text dim'>{label}</td><td class='text'><code>{escape(str(data.run[key]))}</code></td></tr>"
            )
    facts_run.extend(
        f"<tr><td class='text dim'>Configuration file</td><td class='text'><code>{escape(str(path))}</code></td></tr>"
        for path in data.run.get("config_files", []) or []
    )
    facts_run.extend(
        f"<tr><td class='text dim'>{key.capitalize()}</td><td class='text'><code>{escape(str(data.params[key]))}</code></td></tr>"
        for key in ("input", "output")
        if data.params.get(key)
    )
    if facts_run:
        body += (
            f'<h3>How this run was made</h3><div class="table-wrap"><table><tbody>{"".join(facts_run)}</tbody></table></div>'
        )
    return _section("run", "The run", "What ran, how long it took, and with which settings.", body)


def _gallery(data: RunData, images: ImageSet) -> str:
    body = ""
    for kind, title in (
        ("stitch", "Stitched slices"),
        ("common_space", "Slabs placed in the common frame"),
        ("illumination", "Illumination correction"),
    ):
        items = "".join(_picture(images, f"{kind}/z{sid:02d}", f"z{sid:02d}") for sid in sorted(data.slices))
        if items:
            count = items.count("<figure>")
            body += f'<details><summary>{title} ({count})</summary><div class="gallery">{items}</div></details>'
    return _section("pictures", "All pictures", "Every preview the pipeline made, by kind. Click one to enlarge it.", body)


def render(data: RunData, findings: list[Finding], images: ImageSet, title: str | None = None) -> str:
    """Return the report page.

    Parameters
    ----------
    data : RunData
        The run, from :func:`linumpy.report.collect.collect`.
    findings : list of Finding
        From :func:`linumpy.report.findings.find`.
    images : ImageSet
        From :func:`linumpy.report.images.build`.
    title : str, optional
        Title of the page. Defaults to the subject name.
    """
    data.run.setdefault("generated", datetime.now().strftime("%Y-%m-%d %H:%M"))
    sections: list[tuple[str, str]] = [
        ("summary", _summary(data, findings, images)),
        ("findings", _findings(findings)),
        ("slices", _slice_table(data, findings, images)),
        ("stitching", _stitching(data)),
        ("depth_profile", _depth_profile(data, findings)),
        ("intensity", _intensity(data)),
        ("placement", _placement(data, images)),
        ("depth", _depth(data)),
        ("atlas", _atlas(data, images)),
        ("run", _run(data)),
        ("pictures", _gallery(data, images)),
    ]
    names: Mapping[str, str] = {
        "summary": "Result",
        "findings": "What to look at",
        "slices": "Slices",
        "stitching": "Tiles",
        "depth_profile": "Depth profile",
        "intensity": "Intensity",
        "placement": "Placement",
        "depth": "Depth",
        "atlas": "Atlas",
        "run": "Run",
        "pictures": "Pictures",
    }
    nav = "".join(f'<a href="#{anchor}">{names[anchor]}</a>' for anchor, html in sections if html)
    body = "".join(html for _, html in sections)
    heading = escape(title or f"{data.subject} reconstruction report")
    version = escape(str(data.run.get("linumpy_commit") or data.run.get("linumpy_package") or ""))
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{heading}</title><style>{CSS}</style></head><body>"
        f'<header class="top"><strong>{escape(data.subject)}</strong><nav>{nav}</nav></header>'
        f"<main>{body}<footer>{heading} · {escape(str(data.run['generated']))} · linumpy {version}. "
        "Slices mentioned are the ones of this run: " + escape(slice_list(data.slices, limit=6)) + ".</footer></main>"
        '<div id="tip"></div><div id="lightbox"><img alt=""></div>'
        f"<script>{JS}</script></body></html>"
    )
