"""Read what a reconstruction run left behind into one structure for the report.

The report is built from small files only: the metrics JSON of each step, the
tables the stack and the placement write, the previews, the parameters of the
run and the Nextflow trace. No volume is opened.

Two layouts are read. The published output folder of a run has one folder per
process, and per-slice folders ``NN/<process>`` for the first steps. The
report process of the workflow stages the same files as ``<process>/<file>``.
Every file is looked up by an explicit pattern: the published folder links to
the zarr volumes of every step, and a recursive search would walk their
chunks.

A published folder can hold files of earlier runs, for slices that are no
longer selected or from steps that are now off. Per-slice files are kept only
for the slices of this run, which are the slices of the placement plan.
"""

import csv
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from linumpy.io import slice_config as slice_config_io

#: Per-slice metrics files: step key -> patterns, tried in order.
SLICE_METRICS: dict[str, tuple[str, ...]] = {
    "illumination": ("fix_illumination_basic/z*_metrics.json", "[0-9]*/fix_illumination_basic/z*_metrics.json"),
    "stitch": ("stitch_3d_with_refinement/*_metrics.json", "stitch_3d/*_metrics.json"),
    "beam": ("beam_profile_correction/slice_z*_metrics.json", "apply_beam_profile/slice_z*_metrics.json"),
    "crop": ("crop_interface/*_metrics.json",),
    "normalize": ("normalize/*_metrics.json",),
}

#: Per-slice preview images: kind -> patterns, tried in order.
SLICE_IMAGES: dict[str, tuple[str, ...]] = {
    "stitch": ("previews/stitched_slices/*.png", "generate_stitch_preview/*.png"),
    "common_space": ("common_space_previews/*.png", "generate_common_space_preview/*.png"),
    "illumination": (
        "fix_illumination_basic/diagnostics/z*_diagnostic.png",
        "fix_illumination_basic/z*_diagnostic.png",
        "[0-9]*/fix_illumination_basic/diagnostics/z*_diagnostic.png",
    ),
}

#: Volume-level metrics files written by optional steps: key -> (process, patterns).
OPTIONAL_METRICS: dict[str, tuple[str, tuple[str, ...]]] = {
    "rehoming": ("detect_rehoming_events", ("detect_rehoming_events/*_metrics.json",)),
    "auto_exclude": ("auto_exclude_slices", ("auto_exclude_slices/*_metrics.json",)),
    "interpolation": ("finalise_interpolation", ("finalise_interpolation/*_metrics.json", "slice_interpolation_metrics.json")),
}

_SLICE_ID = re.compile(r"z(\d{2,3})")


@dataclass
class SliceRecord:
    """What the run knows about one slice."""

    slice_id: int
    steps: dict[str, dict[str, Any]] = field(default_factory=dict)
    config: dict[str, str] = field(default_factory=dict)
    images: dict[str, Path] = field(default_factory=dict)
    profile: list[float] = field(default_factory=list)
    plan_shift: tuple[float, float] | None = None

    def value(self, step: str, name: str) -> Any:
        """Return one metric of one step, or ``None``."""
        return self.steps.get(step, {}).get(name)


@dataclass
class Joint:
    """The joint between a slab and the slab above it in the stack."""

    fixed_id: int
    moving_id: int
    nominal: int
    step: int | None = None
    source: str = "unknown"
    reason: str = ""
    score: float | None = None
    slope: float | None = None
    residual: float | None = None
    left_out: int = 0
    overlap: int | None = None
    pairwise: dict[str, Any] = field(default_factory=dict)
    slant_shift: tuple[float, float] | None = None

    @property
    def is_gap(self) -> bool:
        """Whether slices are missing between the two slabs."""
        return self.moving_id - self.fixed_id > 1


@dataclass
class RunData:
    """Everything the report shows."""

    subject: str
    root: Path
    slices: dict[int, SliceRecord] = field(default_factory=dict)
    excluded: dict[int, dict[str, str]] = field(default_factory=dict)
    joints: list[Joint] = field(default_factory=list)
    stack: dict[str, Any] = field(default_factory=dict)
    placement: dict[str, Any] = field(default_factory=dict)
    lattice: dict[str, Any] = field(default_factory=dict)
    slant: dict[str, Any] = field(default_factory=dict)
    pooled_profile: dict[str, Any] = field(default_factory=dict)
    optional: dict[str, dict[str, Any]] = field(default_factory=dict)
    atlas: dict[str, Any] = field(default_factory=dict)
    images: dict[str, Path] = field(default_factory=dict)
    shifts_text: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    defaults: dict[str, tuple[str, str]] = field(default_factory=dict)
    run: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, str]] = field(default_factory=list)
    slice_config_source: str = ""
    missing: list[str] = field(default_factory=list)
    interval_planes: int = 20


def slice_id_of(path: Path) -> int | None:
    """Return the slice number in a file or folder name such as ``slice_z21_x`` or ``z21_metrics``."""
    for part in (path.name, path.parent.name, *(p.name for p in path.parents)):
        if part.isdigit() and len(part) <= 3:
            return int(part)
        match = _SLICE_ID.search(part)
        if match:
            return int(match.group(1))
    return None


def _first(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    """Return the files of the first pattern that matches anything."""
    for pattern in patterns:
        found = sorted(root.glob(pattern))
        if found:
            return found
    return []


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open() as handle:
            data = json.load(handle)
    except OSError, ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def flatten_metrics(data: dict[str, Any]) -> dict[str, Any]:
    """Return ``name -> value`` of a metrics file written by :class:`linumpy.metrics.PipelineMetrics`.

    The status each metric carries is dropped: it comes from thresholds that
    were set for other data, and the report judges a value against the rest
    of the brain instead.
    """
    return {name: entry.get("value") for name, entry in data.get("metrics", {}).items() if isinstance(entry, dict)}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except TypeError, ValueError:
        return None


def _int(value: Any, default: int = 0) -> int:
    number = _number(value)
    return default if number is None else round(number)


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in slice_config_io.TRUE_STRINGS


def read_defaults(config: Path) -> dict[str, tuple[str, str]]:
    """Read ``name -> (default, comment)`` from the ``params`` block of a pipeline ``nextflow.config``."""
    defaults: dict[str, tuple[str, str]] = {}
    try:
        lines = config.read_text().splitlines()
    except OSError:
        return defaults
    inside = False
    depth = 0
    for line in lines:
        stripped = line.strip()
        if not inside:
            if re.match(r"^params\s*\{", stripped):
                inside, depth = True, 1
            continue
        code = stripped.split("//", 1)[0]
        match = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.+?)\s*(?://\s*(.*))?$", stripped)
        if match and depth == 1:
            defaults[match.group(1)] = (match.group(2).strip().strip("'\""), (match.group(3) or "").strip())
        depth += code.count("{") - code.count("}")
        if depth <= 0:
            break
    return defaults


def read_readme_params(readme: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Read the parameters and the command line from the ``readme.txt`` the pipeline writes."""
    params: dict[str, str] = {}
    run: dict[str, Any] = {}
    try:
        text = readme.read_text()
    except OSError:
        return params, run
    section = ""
    config_files: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]") and ":" not in stripped:
            section = stripped.strip("[]")
            continue
        if not stripped:
            continue
        if section == "Params":
            key, _, value = stripped.lstrip("[").rstrip(",]").partition(":")
            if key:
                params[key.strip()] = value.strip()
        elif section == "Command-line":
            run["command"] = stripped
        elif section == "Configuration files":
            config_files.append(stripped.strip("[],"))
    if config_files:
        run["config_files"] = config_files
    return params, run


def read_trace(path: Path) -> list[dict[str, str]]:
    """Read the Nextflow trace file (tab separated)."""
    try:
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle, delimiter="\t"))
    except OSError:
        return []


def code_version() -> dict[str, str]:
    """Return the version of linumpy that builds the report, with the git commit when it runs from a checkout."""
    import linumpy

    try:
        from importlib.metadata import version

        info = {"package": version("linumpy")}
    except Exception:
        info = {"package": ""}
    repo = Path(linumpy.__file__).resolve().parents[1]
    if (repo / ".git").exists():
        try:
            commit = subprocess.run(
                ["git", "-C", str(repo), "log", "-1", "--format=%h %cs %s"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout.strip()
            dirty = subprocess.run(
                ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout.strip()
        except OSError, subprocess.SubprocessError:
            commit, dirty = "", ""
        if commit:
            info["commit"] = commit + (" (with uncommitted changes)" if dirty else "")
    return info


def read_euler_transform(path: Path) -> dict[str, Any]:
    """Read the rotation (degrees) and translation (mm) of an ITK Euler transform file."""
    import math

    try:
        text = path.read_text()
    except OSError:
        return {}
    kind = re.search(r"^Transform:\s*(\S+)", text, re.MULTILINE)
    values = re.search(r"^Parameters:\s*(.+)$", text, re.MULTILINE)
    if not kind or not values:
        return {}
    numbers = [float(v) for v in values.group(1).split()]
    out: dict[str, Any] = {"transform_type": kind.group(1).split("_")[0]}
    if kind.group(1).startswith("Euler3D") and len(numbers) >= 6:
        out["rotation_deg"] = [round(math.degrees(v), 2) for v in numbers[:3]]
        out["translation_mm"] = [round(v, 3) for v in numbers[3:6]]
    return out


def _read_slice_metrics(root: Path, wanted: set[int] | None) -> dict[int, dict[str, dict[str, Any]]]:
    per_slice: dict[int, dict[str, dict[str, Any]]] = {}
    for step, patterns in SLICE_METRICS.items():
        for path in _first(root, patterns):
            sid = slice_id_of(path)
            if sid is None or (wanted is not None and sid not in wanted):
                continue
            per_slice.setdefault(sid, {})[step] = flatten_metrics(_read_json(path))
    return per_slice


def _read_joints(data: RunData, root: Path, pairwise: dict[int, dict[str, Any]]) -> None:
    decisions = {_int(row.get("slice_id")): row for row in _read_csv(root / "stack" / "stacking_decisions.csv")}
    matches = _read_csv(root / "stack" / "z_matches.csv")
    slant = {(_int(j.get("fixed_id")), _int(j.get("moving_id"))): j for j in data.slant.get("joints", [])}
    for row in matches:
        fixed, moving = _int(row.get("fixed_id")), _int(row.get("moving_id"))
        decision = decisions.get(moving, {})
        joint = Joint(fixed, moving, nominal=data.interval_planes * max(1, moving - fixed))
        joint.overlap = _int(row.get("overlap_voxels"), -1)
        joint.left_out = _int(row.get("moving_z_start"))
        joint.score = (
            _number(decision.get("z_step_score")) if decision.get("z_step_score") else _number(row.get("correlation"))
        )
        # The stack also records its depth decisions in the slice config it writes.
        config = data.slices[moving].config if moving in data.slices else {}
        config_source = (config.get("depth_step_source") or "").strip()
        if decision.get("z_step") not in (None, ""):
            joint.step = _int(decision.get("z_step"))
        elif config.get("depth_step_planes") not in (None, ""):
            joint.step = _int(config.get("depth_step_planes"))
        else:
            # Older stacks do not write the step: the slab above reaches `depth` planes
            # down, the incoming slab starts `overlap` planes before its end.
            above = data.slices.get(fixed)
            depth = above.value("crop", "output_shape") if above else None
            if isinstance(depth, list) and depth and joint.overlap is not None and joint.overlap >= 0:
                joint.step = int(depth[0]) - joint.overlap - joint.left_out
        source = decision.get("overlap_source", "")
        if joint.is_gap:
            joint.source = "gap"
        elif _truthy(decision.get("manual_override")):
            joint.source = "manual"
        else:
            joint.source = {
                "structure": "measured",
                "expected": "nominal",
                "registration": "registration",
                "correlation": "correlation",
                "correlation_fallback": "nominal",
            }.get(source, "unknown")
        joint.reason = decision.get("z_step_reason", "") or ""
        if not joint.reason and config_source.startswith("interval (") and not joint.is_gap:
            joint.reason = config_source[len("interval (") :].rstrip(")")
        if joint.source == "unknown" and config_source:
            joint.source = "measured" if config_source == "measured" else "nominal"
        joint.slope = _number(decision.get("z_step_slope"))
        joint.residual = _number(decision.get("z_step_residual"))
        joint.pairwise = pairwise.get(moving, {})
        shift = slant.get((fixed, moving))
        if shift:
            joint.slant_shift = (float(shift.get("shift_x_px", 0.0)), float(shift.get("shift_y_px", 0.0)))
        data.joints.append(joint)


def _read_slice_config(data: RunData, root: Path, explicit: Path | None) -> None:
    candidates = [explicit] if explicit else []
    candidates += [root / "slice_config.csv", root / "slice_config_final.csv"]
    # A report made by hand from a published folder: the file the run was given, if it can still be read.
    named = str(data.params.get("slice_config") or "").strip()
    if named:
        candidates.append(Path(named))
    elif data.params.get("input"):
        candidates.append(Path(str(data.params["input"])) / "slice_config.csv")
    for candidate in candidates:
        if candidate and candidate.is_file():
            try:
                rows = slice_config_io.read(candidate)
            except OSError, ValueError:
                continue
            data.slice_config_source = str(candidate)
            for sid_text, row in rows.items():
                if not sid_text.isdigit():
                    continue
                sid = int(sid_text)
                if sid in data.slices:
                    data.slices[sid].config = row
                elif not _truthy(row.get("use", "true")) or _truthy(row.get("auto_excluded")):
                    data.excluded[sid] = row
            return


def collect(
    root: Path,
    subject: str | None = None,
    slice_config: Path | None = None,
    run_json: Path | None = None,
    trace: Path | None = None,
    pipeline_config: Path | None = None,
) -> RunData:
    """Read the files of one run.

    Parameters
    ----------
    root : Path
        Published output folder of the run, or the folder the report process staged.
    subject : str, optional
        Subject name. Read from the stack's file names when omitted.
    slice_config : Path, optional
        The ``slice_config.csv`` the stack used. Without it the file at the top
        of ``root`` is read, if there is one.
    run_json : Path, optional
        Parameters and run facts written by the workflow. Without it they are
        read from ``README/readme.txt``.
    trace : Path, optional
        Nextflow trace file. Defaults to ``pipeline_info/trace.txt`` in ``root``.
    pipeline_config : Path, optional
        The pipeline's own ``nextflow.config``, for the default of each
        parameter. Defaults to the one next to the installed linumpy.

    Returns
    -------
    RunData
        Everything the report shows. ``missing`` lists what a section needed and did not find.
    """
    root = Path(root)
    stack_metrics_files = _first(root, ("stack/*_metrics.json",))
    if subject is None:
        named = stack_metrics_files or _first(
            root, ("final/*.png", "stack/*.png", "correct_bias_field/*.png", "align_to_ras/*.png")
        )
        subject = named[0].name.split(".")[0].split("_")[0] if named else root.resolve().parent.name
    data = RunData(subject=subject, root=root)

    # Parameters and run facts.
    if run_json and run_json.is_file():
        facts = _read_json(run_json)
        data.params = facts.get("params", {})
        data.run = {k: v for k, v in facts.items() if k != "params"}
    else:
        data.params, data.run = read_readme_params(root / "README" / "readme.txt")
    if pipeline_config is None:
        import linumpy

        pipeline_config = Path(linumpy.__file__).resolve().parents[1] / "workflows" / "reconst_3d" / "nextflow.config"
    data.defaults = read_defaults(pipeline_config)
    data.run.update({f"linumpy_{k}": v for k, v in code_version().items()})
    started = data.run.get("started")
    if started:
        from datetime import datetime

        try:
            begun = datetime.fromisoformat(str(started))
            elapsed = (datetime.now(begun.tzinfo) - begun).total_seconds()
        except ValueError:
            elapsed = -1.0
        if elapsed >= 0:
            data.run["wall_seconds"] = elapsed
    data.trace = read_trace(trace or root / "pipeline_info" / "trace.txt")

    interval_mm = _number(data.params.get("registration_slicing_interval_mm"))
    resolution = _number(data.params.get("resolution"))
    if interval_mm and resolution:
        data.interval_planes = max(1, round(1000.0 * interval_mm / resolution))

    # The slices of this run are the slices of the placement plan.
    plan = _read_csv(root / "plan_common_space" / "common_space_plan.csv")
    wanted: set[int] | None = {_int(row.get("slice_id")) for row in plan} or None
    per_slice = _read_slice_metrics(root, wanted)
    if wanted is None:
        wanted = set(per_slice)
    for sid in sorted(wanted):
        data.slices[sid] = SliceRecord(sid, steps=per_slice.get(sid, {}))
    for row in plan:
        record = data.slices.get(_int(row.get("slice_id")))
        x, y = _number(row.get("shift_x_px")), _number(row.get("shift_y_px"))
        if record and x is not None and y is not None:
            record.plan_shift = (x, y)
    for step in SLICE_METRICS:
        n_found = sum(1 for record in data.slices.values() if step in record.steps)
        if data.slices and n_found < len(data.slices):
            data.missing.append(f"{step}: metrics of {n_found} of {len(data.slices)} slices")

    for kind, patterns in SLICE_IMAGES.items():
        for path in _first(root, patterns):
            sid = slice_id_of(path)
            if sid in data.slices:
                data.slices[sid].images[kind] = path
    for path in _first(root, ("estimate_beam_profile/*_beam_profile.json",)):
        sid = slice_id_of(path)
        if sid in data.slices:
            profile = _read_json(path)
            data.slices[sid].profile = [float(v) for v in profile.get("profile", [])]
            data.slices[sid].steps.setdefault("beam", {}).update(
                {k: profile[k] for k in ("tissue_face", "agarose_face", "coverage") if k in profile}
            )

    # Tables and volume-level files.
    data.lattice = _read_json(root / "estimate_global_transform" / "global_affine.json")
    data.slant = _read_json(root / "estimate_slab_slant" / "slab_slant.json")
    data.pooled_profile = _read_json(root / "beam_profile_correction" / "pooled_beam_profile.json")
    placement = _first(root, ("plan_common_space/*_metrics.json",))
    data.placement = flatten_metrics(_read_json(placement[0])) if placement else {}
    data.stack = flatten_metrics(_read_json(stack_metrics_files[0])) if stack_metrics_files else {}
    if not stack_metrics_files:
        data.missing.append("stack: no metrics file")
    # A published folder keeps the files of steps that an earlier run had on.
    # With a trace, a step counts only when this run has a task of it.
    ran = {row.get("process", "").rsplit(":", 1)[-1] for row in data.trace}
    for key, (process, patterns) in OPTIONAL_METRICS.items():
        found = _first(root, patterns)
        if found and (not ran or process in ran):
            data.optional[key] = flatten_metrics(_read_json(found[0]))
    # The workflow hands the metrics of its optional steps over in one folder.
    step_keys = {"rehoming_detection": "rehoming", "auto_exclude": "auto_exclude", "slice_interpolation": "interpolation"}
    for path in sorted(root.glob("optional/*_metrics.json")):
        content = _read_json(path)
        key = step_keys.get(str(content.get("step_name", "")))
        if key:
            data.optional[key] = flatten_metrics(content)

    pairwise: dict[int, dict[str, Any]] = {}
    for path in _first(root, ("register_pairwise/*/pairwise_registration_metrics.json",)):
        sid = slice_id_of(path.parent)
        if sid in data.slices:
            pairwise[sid] = flatten_metrics(_read_json(path))
    _read_slice_config(data, root, slice_config)
    _read_joints(data, root, pairwise)

    # Pictures of the volume.
    for key, patterns in {
        "stack": (f"final/{subject}.png", f"correct_bias_field/{subject}.png", f"stack/{subject}.png"),
        "stack_annotated": ("final/*_annotated.png", "correct_bias_field/*_annotated.png", "stack/*_annotated.png"),
        "atlas": ("align_to_ras/*_ras_preview.png",),
        "atlas_orientation": ("align_to_ras/*_ras_orientation_preview.png",),
        "shifts": ("analyze_shifts/shifts_analysis/drift_analysis.png", "analyze_shifts/drift_analysis.png"),
    }.items():
        found = _first(root, patterns)
        if found:
            data.images[key] = found[0]
    transform = _first(root, ("align_to_ras/*_ras_transform.tfm",))
    if transform:
        data.atlas = read_euler_transform(transform[0])
    atlas_metrics = _first(root, ("align_to_ras/*_metrics.json",))
    if atlas_metrics:
        data.atlas.update(flatten_metrics(_read_json(atlas_metrics[0])))
    for candidate in ("analyze_shifts/shifts_analysis/shifts_analysis.txt", "analyze_shifts/shifts_analysis.txt"):
        if (root / candidate).is_file():
            data.shifts_text = (root / candidate).read_text(errors="replace")
            break
    return data
