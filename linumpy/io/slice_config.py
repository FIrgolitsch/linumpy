"""
Shared helpers for reading, writing and stamping ``slice_config.csv``.

``slice_config.csv`` is the single per-slice trace file threaded through
the reconstruction pipeline. Each stage that makes a per-slice decision
(quality assessment, rehoming correction, auto-exclusion, missing-slice
interpolation, ...) stamps its flag columns via this module and hands
the enriched file to the next stage.

Only pipeline-*decision* columns live here; raw metrics belong in the
pipeline report and per-stage diagnostics JSON.

Concurrency model
-----------------

This module does **not** implement any file locking. Safe concurrent use
depends on the upstream Nextflow pipeline's channel discipline:

* Every process receives ``slice_config.csv`` as an immutable input
  staged into its own work directory. Nothing reads and writes the same
  file at the same time.
* Per-slice stages (interpolation, pairwise registration, ...) emit
  per-slice fragment files (``slice_z{NN}_manifest.csv``). Those fragments
  are collected and merged sequentially in a single downstream process
  (``finalise_interpolation``), so the CSV writer always runs on a single
  worker.
* Stamping helpers (:func:`stamp` / :func:`merge_fragments`) always produce
  a *new* CSV at ``slice_config_out`` rather than updating in place, so a
  reader on the old version is never in a torn state.

If you ever need to call these helpers outside of Nextflow (e.g. ad-hoc
scripts running in parallel), make sure each writer targets a distinct
output path; otherwise the last writer wins.
"""

import csv
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

CANONICAL_COLUMNS: list[str] = [
    "slice_id",
    "use",
    "exclude_reason",
    "quality_score",
    "galvo_confidence",
    "galvo_fix",
    "notes",
    "rehomed",
    "rehoming_reliable",
    "auto_excluded",
    "auto_exclude_reason",
    "interpolated",
    "interpolation_failed",
    "interpolation_method_used",
    "interpolation_fallback_reason",
    "signal_lost",
    "same_face_as_next",
    "face_above_window",
    "keep_dim_tissue",
    "galvo_shift_override",
    "shift_override_from",
    "shift_override_x_mm",
    "shift_override_y_mm",
    "shift_override_source",
    "depth_step_override",
    "depth_step_planes",
    "depth_step_source",
    "depth_planes_left_out",
]

TRUE_STRINGS = frozenset({"true", "1", "yes", "y", "t"})
FALSE_STRINGS = frozenset({"false", "0", "no", "n", "f", ""})


def normalize_slice_id(slice_id: object) -> str:
    """Return ``slice_id`` as a two-digit zero-padded string (``"01"``, ``"17"``).

    Accepts int / str / float ("1.0") inputs. Falls back to ``str(slice_id).strip()``
    for non-numeric ids.
    """
    if slice_id is None:
        return ""
    if isinstance(slice_id, (int,)):
        return f"{int(slice_id):02d}"
    text = str(slice_id).strip()
    if not text:
        return ""
    try:
        return f"{int(float(text)):02d}"
    except ValueError:
        return text


def _coerce_bool(value: object) -> bool:
    """Coerce a CSV cell to bool; empty / unknown => False."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in TRUE_STRINGS:
        return True
    if text in FALSE_STRINGS:
        return False
    return False


def read(path: Path) -> OrderedDict[str, dict[str, str]]:
    """Read ``slice_config.csv``; return ``slice_id -> row`` with normalized ids.

    Raises :class:`FileNotFoundError` if the file does not exist.
    Row values are kept as strings (CSV native); use :func:`get_flag` for bool
    coercion.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"slice_config not found: {path}")
    rows: OrderedDict[str, dict[str, str]] = OrderedDict()
    with path.open() as f:
        reader = csv.DictReader(f)
        for raw in reader:
            sid = normalize_slice_id(raw.get("slice_id", ""))
            if not sid:
                continue
            cleaned = {k: ("" if v is None else str(v)) for k, v in raw.items()}
            cleaned["slice_id"] = sid
            rows[sid] = cleaned
    return rows


def read_header(path: Path) -> list[str]:
    """Return the header row of ``path`` (empty list if file has no header)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"slice_config not found: {path}")
    with path.open() as f:
        reader = csv.reader(f)
        try:
            return next(reader)
        except StopIteration:
            return []


def _as_cell(value: object) -> str:
    """Stringify a value for CSV storage (bool -> 'true'/'false')."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _build_header(rows: Iterable[Mapping[str, object]], extra_columns: Iterable[str]) -> list[str]:
    """Build header: canonical columns (in order) + any other columns seen in rows or in ``extra_columns``.

    Preserves insertion order.
    """
    seen: list[str] = []
    seen_set: set[str] = set()
    for col in CANONICAL_COLUMNS:
        if col not in seen_set:
            seen.append(col)
            seen_set.add(col)
    for col in extra_columns:
        if col not in seen_set:
            seen.append(col)
            seen_set.add(col)
    for row in rows:
        for col in row:
            if col not in seen_set:
                seen.append(col)
                seen_set.add(col)
    return seen


def write(
    path: Path,
    rows: Iterable[Mapping[str, object]],
    extra_columns: Iterable[str] = (),
) -> None:
    """Atomically write ``rows`` to ``path``.

    - The header always starts with :data:`CANONICAL_COLUMNS` (in that order);
      any extra columns come after. Missing canonical columns are emitted
      empty.
    - Rows are sorted by ``slice_id``.
    - ``slice_id`` is normalised to a 2-digit string.
    """
    rows_list = [dict(r) for r in rows]
    for r in rows_list:
        r["slice_id"] = normalize_slice_id(r.get("slice_id", ""))
    rows_list.sort(key=lambda r: str(r.get("slice_id", "")))

    header = _build_header(rows_list, extra_columns)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in rows_list:
            writer.writerow({col: _as_cell(row.get(col, "")) for col in header})
    tmp.replace(path)


def stamp(
    path_in: Path,
    path_out: Path,
    slice_id: object,
    **flags: object,
) -> None:
    """Stamp a single slice: read ``path_in``, update ``slice_id`` with ``flags``, write to ``path_out``.

    New slice rows are appended with ``use=false`` when the row is absent.
    """
    stamp_many(path_in, path_out, {normalize_slice_id(slice_id): dict(flags)})


def stamp_many(
    path_in: Path,
    path_out: Path,
    updates: Mapping[str, Mapping[str, object]],
) -> None:
    """Stamp multiple slices at once.

    ``updates`` maps ``slice_id -> {column: value}``. Unknown slices are
    appended with ``use=false`` unless the caller supplies a ``use`` key.
    """
    rows = read(path_in)
    for raw_sid, flags in updates.items():
        sid = normalize_slice_id(raw_sid)
        if not sid:
            continue
        existing = rows.get(sid)
        if existing is None:
            new_row: dict[str, str] = {"slice_id": sid, "use": "false"}
            for k, v in flags.items():
                new_row[k] = _as_cell(v)
            rows[sid] = new_row
        else:
            for k, v in flags.items():
                existing[k] = _as_cell(v)
    write(path_out, rows.values())


def merge_fragments(
    path_in: Path,
    fragment_paths: Iterable[Path],
    path_out: Path,
    column_map: Mapping[str, str] | None = None,
) -> None:
    """Merge per-slice CSV fragments into ``path_in`` and write to ``path_out``.

    Each fragment is a small CSV with at least a ``slice_id`` column. Columns
    from the fragment are stamped onto the matching slice row, renamed via
    ``column_map`` if provided (``{fragment_col: target_col}``).

    Fragments that reference slices absent from the base config add new rows
    (``use=false``).
    """
    updates: dict[str, dict[str, object]] = {}
    for frag in fragment_paths:
        frag_path = Path(frag)
        if not frag_path.exists():
            continue
        with frag_path.open() as f:
            reader = csv.DictReader(f)
            for raw in reader:
                sid = normalize_slice_id(raw.get("slice_id", ""))
                if not sid:
                    continue
                entry = updates.setdefault(sid, {})
                for col, val in raw.items():
                    if col == "slice_id" or val is None:
                        continue
                    target = column_map.get(col, col) if column_map else col
                    if target:
                        entry[target] = val
    stamp_many(path_in, path_out, updates)


def filter_slices_to_use(path: Path) -> set[str]:
    """Return the set of slice IDs whose ``use`` column is truthy.

    When ``slice_config.csv`` is missing this raises :class:`FileNotFoundError`
    -- callers should guard on ``path.exists()`` or pass an optional path
    themselves.
    """
    rows = read(path)
    return {sid for sid, row in rows.items() if _coerce_bool(row.get("use", ""))}


def get_flag(row: Mapping[str, object], column: str, default: bool = False) -> bool:
    """Return a boolean flag from a config row (default when absent/empty)."""
    if column not in row:
        return default
    value = row.get(column, "")
    if value is None or value == "":
        return default
    return _coerce_bool(value)


def is_interpolated(path: Path, slice_id: object) -> bool:
    """Return True if ``slice_id`` is flagged as interpolated in ``path``."""
    sid = normalize_slice_id(slice_id)
    rows = read(path)
    row = rows.get(sid)
    if row is None:
        return False
    return get_flag(row, "interpolated")


def force_skip_slices(path: Path) -> set[str]:
    """Return slice IDs that stacking should treat as motor-only (force-skip their pairwise transforms).

    A slice is force-skipped when it is explicitly excluded (``use=false``)
    or was flagged by auto-exclude (``auto_excluded=true``).
    """
    rows = read(path)
    skip: set[str] = set()
    for sid, row in rows.items():
        used = _coerce_bool(row.get("use", "true")) if row.get("use", "") != "" else True
        if not used or get_flag(row, "auto_excluded"):
            skip.add(sid)
    return skip


def signal_lost_slices(path: Path) -> set[str]:
    """Return slice IDs flagged ``signal_lost=true``: slabs that lose their signal below their first planes.

    The flag is set by hand. Stacking keeps the slab above under such a slab
    wherever the slab is much darker than it. A file without the column
    flags no slice.
    """
    rows = read(path)
    return {sid for sid, row in rows.items() if get_flag(row, "signal_lost")}


def shift_overrides(path: Path) -> list[dict[str, float | int]]:
    """Return the slab placements that are fixed by hand, one per flagged row.

    A row with ``shift_override_x_mm`` and ``shift_override_y_mm`` fixes the
    shift from slice ``shift_override_from`` to the slice of the row. The
    result has the columns of a shifts file: ``fixed_id``, ``moving_id``,
    ``x_shift_mm``, ``y_shift_mm``. A file without the columns gives an empty
    list.

    Raises
    ------
    ValueError
        When a row gives only part of an override, or a value that is not a
        number.
    """
    found: list[dict[str, float | int]] = []
    for sid, row in read(path).items():
        cells = {key: str(row.get(f"shift_override_{key}", "") or "").strip() for key in ("from", "x_mm", "y_mm")}
        if not any(cells.values()):
            continue
        if not all(cells.values()):
            msg = f"slice {sid}: a shift override needs shift_override_from, shift_override_x_mm and shift_override_y_mm"
            raise ValueError(msg)
        try:
            found.append(
                {
                    "fixed_id": int(float(cells["from"])),
                    "moving_id": int(sid),
                    "x_shift_mm": float(cells["x_mm"]),
                    "y_shift_mm": float(cells["y_mm"]),
                }
            )
        except ValueError as error:
            msg = f"slice {sid}: shift override is not numeric ({cells})"
            raise ValueError(msg) from error
    return found


def galvo_shift_overrides(path: Path) -> dict[str, int]:
    """Return the galvo shift set by hand, in A-lines, for the slices that have one.

    A value in ``galvo_shift_override`` replaces the shift the grid step
    detects for that slice. A file without the column gives an empty dict.

    Raises
    ------
    ValueError
        When a value is not a whole number.
    """
    found: dict[str, int] = {}
    for sid, row in read(path).items():
        cell = str(row.get("galvo_shift_override", "") or "").strip()
        if not cell:
            continue
        try:
            value = float(cell)
        except ValueError as error:
            msg = f"slice {sid}: galvo_shift_override is not a number ({cell!r})"
            raise ValueError(msg) from error
        if value != int(value):
            msg = f"slice {sid}: galvo_shift_override has to be a whole number of A-lines ({cell!r})"
            raise ValueError(msg)
        found[sid] = int(value)
    return found


def same_face_slices(path: Path) -> set[str]:
    """Return slice IDs flagged ``same_face_as_next=true``.

    No tissue was cut between such a slice and the next one: both show the
    same block face, as when a face is scanned a second time. The slice still
    has its own number, so the step from it to the next number is not a
    slicing interval. A file without the column flags no slice.
    """
    rows = read(path)
    return {sid for sid, row in rows.items() if get_flag(row, "same_face_as_next")}


def face_above_window_slices(path: Path) -> set[str]:
    """Return slice IDs flagged ``face_above_window=true``.

    The cut face of such a slab lies above the depth window: the window shows
    tissue from its first plane on, and no surface to find. The interface crop
    starts at the first plane of the window for these slabs, and the
    normalisation keeps the dim tissue inside the outline of the section. The
    flag is set by hand. A file without the column flags no slice.
    """
    rows = read(path)
    return {sid for sid, row in rows.items() if get_flag(row, "face_above_window")}


def keep_dim_tissue_slices(path: Path) -> set[str]:
    """Return slice IDs flagged ``keep_dim_tissue=true``.

    Part of the tissue of such a slab is darker than the agarose around it. The
    normalisation outlines the section and keeps that tissue in place of setting
    it to zero. Nothing else changes for the slab. The flag is set by hand. A
    file without the column flags no slice.
    """
    rows = read(path)
    return {sid for sid, row in rows.items() if get_flag(row, "keep_dim_tissue")}


def depth_step_overrides(path: Path) -> dict[str, int]:
    """Return the depth step set by hand, in planes, for the slices that have one.

    A value in ``depth_step_override`` is the number of planes from the first
    plane of the slab above (the last used slice before this one) to the first
    plane of this slab. It replaces the depth match and the slicing interval at
    that joint. A file without the column gives an empty dict.

    Raises
    ------
    ValueError
        When a value is not a whole number of at least 1.
    """
    found: dict[str, int] = {}
    for sid, row in read(path).items():
        cell = str(row.get("depth_step_override", "") or "").strip()
        if not cell:
            continue
        try:
            value = float(cell)
        except ValueError as error:
            msg = f"slice {sid}: depth_step_override is not a number ({cell!r})"
            raise ValueError(msg) from error
        if value != int(value) or value < 1:
            msg = f"slice {sid}: depth_step_override has to be a whole number of planes, 1 or more ({cell!r})"
            raise ValueError(msg)
        found[sid] = int(value)
    return found


def cuts_between(first_id: int, second_id: int, same_face: Iterable[object] = ()) -> int:
    """Return the number of slicing intervals from slice ``first_id`` to slice ``second_id``.

    That is the difference of the two numbers, less the slices from
    ``first_id`` up to but not including ``second_id`` that share their block
    face with the slice after them (``same_face``, as from
    :func:`same_face_slices`). At least 1.
    """
    shared = {int(float(str(sid))) for sid in same_face}
    skipped = sum(1 for sid in range(int(first_id), int(second_id)) if sid in shared)
    return max(1, int(second_id) - int(first_id) - skipped)
