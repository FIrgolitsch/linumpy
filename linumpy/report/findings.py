"""Turn the numbers of a run into the short list of things a person should look at.

The metrics files carry a status per value, from fixed thresholds that were
set on other data: on the pilot brains they report more than a hundred errors
per run, none of which point at a real problem. The report does not use them.
A per-slice value is judged against the other slices of the same brain, and a
joint against the slicing interval. A finding names the slices, says what was
seen and what it usually means, and links to the section that shows it.
"""

from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from linumpy.report.collect import RunData, SliceRecord

LOOK = "look"
NOTE = "note"


@dataclass
class Finding:
    """One thing worth knowing about the run."""

    level: str
    title: str
    detail: str
    section: str
    slices: list[int] = field(default_factory=list)
    tag: str = ""


def count(number: int, singular: str, plural: str | None = None) -> str:
    """Write ``1 joint`` or ``3 joints``; ``plural`` defaults to ``singular`` with an s."""
    return f"{number} {singular if number == 1 else (plural or singular + 's')}"


def slice_list(ids: Iterable[int], limit: int = 12) -> str:
    """Write slice numbers as ``z03, z07-z09, z21``."""
    ordered = sorted(set(ids))
    if not ordered:
        return ""
    runs: list[list[int]] = [[ordered[0], ordered[0]]]
    for sid in ordered[1:]:
        if sid == runs[-1][1] + 1:
            runs[-1][1] = sid
        else:
            runs.append([sid, sid])
    parts = [f"z{a:02d}" if a == b else f"z{a:02d}-z{b:02d}" for a, b in runs]
    if len(parts) > limit:
        parts = [*parts[:limit], f"and {len(parts) - limit} more"]
    return ", ".join(parts)


def robust_outliers(values: dict[int, float], k: float = 5.0, floor: float = 0.0, side: str = "both") -> list[int]:
    """Return the keys whose value lies far from the median of all values.

    Far means more than ``k`` robust standard deviations (1.4826 times the
    median absolute deviation) and more than ``floor`` in absolute terms.
    ``side`` limits the test to values above (``"high"``) or below (``"low"``)
    the median.
    """
    if len(values) < 5:
        return []
    centre = median(values.values())
    spread = 1.4826 * median(abs(v - centre) for v in values.values())
    limit = max(k * spread, floor)
    out = []
    for key, value in values.items():
        delta = value - centre
        if side == "high" and delta <= 0:
            continue
        if side == "low" and delta >= 0:
            continue
        if abs(delta) > limit and abs(delta) > 0:
            out.append(key)
    return sorted(out)


def series(data: RunData, getter: Callable[[SliceRecord], Any]) -> dict[int, float]:
    """Return ``slice id -> number`` for the slices where ``getter`` gives one."""
    out: dict[int, float] = {}
    for sid, record in data.slices.items():
        value = getter(record)
        if isinstance(value, bool) or value is None:
            continue
        try:
            out[sid] = float(value)
        except TypeError, ValueError:
            continue
    return out


def stage_moves(data: RunData) -> dict[int, float]:
    """Return ``slice id -> distance in pixels`` between the planned position of a slab and of the slab before it."""
    positions: dict[int, tuple[float, float]] = {}
    for sid, record in data.slices.items():
        if record.plan_shift is not None:
            positions[sid] = record.plan_shift
    return {
        b: ((positions[b][0] - positions[a][0]) ** 2 + (positions[b][1] - positions[a][1]) ** 2) ** 0.5
        for a, b in pairwise(sorted(positions))
    }


def _config_flags(data: RunData, column: str) -> list[int]:
    truthy = {"true", "1", "yes", "y", "t"}
    return [sid for sid, record in data.slices.items() if str(record.config.get(column, "")).strip().lower() in truthy]


def _find_selection(data: RunData, out: list[Finding]) -> None:
    if data.excluded:
        reasons: dict[str, list[int]] = {}
        for sid, row in data.excluded.items():
            reason = (
                row.get("exclude_reason") or row.get("auto_exclude_reason") or row.get("notes") or "no reason given"
            ).strip()
            reasons.setdefault(reason, []).append(sid)
        detail = "; ".join(f"{slice_list(ids)}: {reason}" for reason, ids in reasons.items())
        out.append(
            Finding(
                NOTE,
                f"{count(len(data.excluded), 'slice is', 'slices are')} left out of the volume",
                detail,
                "slices",
                sorted(data.excluded),
                "left out",
            )
        )
    gaps = [j for j in data.joints if j.is_gap]
    if gaps:
        detail = "; ".join(
            f"z{j.fixed_id:02d} to z{j.moving_id:02d} ({j.moving_id - j.fixed_id - 1} missing, "
            f"{'bridged' if j.overlap is not None and j.overlap >= 0 else 'empty planes left'})"
            for j in gaps
        )
        out.append(
            Finding(
                LOOK,
                f"{count(len(gaps), 'place')} where slices are missing inside the volume",
                detail + ". The depth across a gap is not measured: it is the slicing interval times the slices missing.",
                "depth",
                [j.moving_id for j in gaps],
                "gap above",
            )
        )
    for column, title, meaning in (
        ("signal_lost", "flagged as losing their signal", "The stack keeps the slab above where these slabs are dark."),
        ("interpolated", "are interpolated from their neighbours", "They are not measured data."),
        ("interpolation_failed", "could not be interpolated", "Their place in the volume is a gap."),
        (
            "auto_excluded",
            "were excluded automatically",
            "Their pairwise registration was unreliable for several slices in a row.",
        ),
    ):
        ids = _config_flags(data, column)
        if ids:
            out.append(Finding(NOTE, f"{slice_list(ids)} {title}", meaning, "slices", ids, column.replace("_", " ")))


def _find_surface(data: RunData, out: list[Finding]) -> None:
    depth = series(data, lambda r: r.value("crop", "detected_interface_depth"))
    if not depth:
        return
    usual = median(depth.values())
    # Shallow in absolute terms and against the rest of the brain: in a brain
    # scanned with the surface near the top throughout, no slab stands out.
    ids = sorted(sid for sid, value in depth.items() if value <= 5 and value <= usual - 2)
    if ids:
        out.append(
            Finding(
                LOOK,
                f"The tissue surface sits at the top of the imaging window in {slice_list(ids)}",
                "The surface was found 5 planes or less below the top of the scan "
                f"(plane {usual:g} in a typical slice of this brain). "
                "Such a slab is often bright for a few planes and dark below, and its depth is hard to match.",
                "depth_profile",
                ids,
                "surface at top",
            )
        )
    odd = [sid for sid in robust_outliers(depth, k=5.0, floor=6.0, side="high") if sid not in ids]
    if odd:
        out.append(
            Finding(
                NOTE,
                f"The tissue surface lies unusually deep in {slice_list(odd)}",
                "Deeper than in the other slices by more than 6 planes. Less of the slab is left below the surface.",
                "depth_profile",
                odd,
                "surface deep",
            )
        )


def _find_depth(data: RunData, out: list[Finding]) -> None:
    joints = [j for j in data.joints if not j.is_gap]
    if not joints:
        return
    kept = [j for j in joints if j.source == "nominal"]
    if kept:
        reasons: dict[str, list[int]] = {}
        for joint in kept:
            reasons.setdefault(joint.reason or "no clear match", []).append(joint.moving_id)
        detail = "; ".join(f"{slice_list(ids)} ({reason})" for reason, ids in reasons.items())
        out.append(
            Finding(
                LOOK if len(kept) > max(3, len(joints) // 10) else NOTE,
                f"{len(kept)} of {len(joints)} joints are stacked at the slicing interval "
                "because their depth could not be measured",
                f"Joints into {detail}. A real depth that differs shows as a step in structures that cross the joint.",
                "depth",
                [j.moving_id for j in kept],
                "depth not measured",
            )
        )
    far = [j for j in joints if j.source == "measured" and j.step is not None and abs(j.step - j.nominal) >= 8]
    if far:
        detail = ", ".join(f"z{j.moving_id:02d}: {j.step} planes" for j in far)
        out.append(
            Finding(
                LOOK,
                f"{count(len(far), 'joint lies', 'joints lie')} 8 planes or more "
                f"from the slicing interval of {joints[0].nominal}",
                f"{detail}. A thick or thin cut, or a surface found at the wrong depth in one of the two slabs.",
                "depth",
                [j.moving_id for j in far],
                "depth far from interval",
            )
        )
    measured = [j for j in joints if j.step is not None]
    if measured:
        total = sum(j.step for j in measured if j.step is not None)
        nominal = sum(j.nominal for j in measured)
        change = 100.0 * (total / nominal - 1.0)
        if abs(change) >= 3.0:
            out.append(
                Finding(
                    NOTE,
                    f"The stack is {abs(change):.1f} % {'longer' if change > 0 else 'shorter'} than the stage travel",
                    f"{total} planes against {nominal} at the slicing interval, over {len(measured)} joints.",
                    "depth",
                )
            )


def _find_alignment(data: RunData, out: list[Finding]) -> None:
    residual = {
        j.moving_id: float(j.pairwise["translation_magnitude"])
        for j in data.joints
        if isinstance(j.pairwise.get("translation_magnitude"), (int, float))
    }
    large = sorted(sid for sid, value in residual.items() if value >= 5.0)
    if large:
        detail = ", ".join(f"z{sid:02d}: {residual[sid]:.1f} px" for sid in large)
        out.append(
            Finding(
                LOOK,
                f"{count(len(large), 'joint is', 'joints are')} 5 px or more apart sideways after placement",
                f"{detail}. The slabs are placed from the stage positions; this is what the image registration still "
                "finds between them, and it is not applied.",
                "placement",
                large,
                "sideways residual",
            )
        )
    slant = data.slant
    if slant and slant.get("used") is False:
        out.append(
            Finding(
                NOTE,
                "The slant inside the slabs was measured and not removed",
                "Too few joints gave a usable measurement.",
                "placement",
            )
        )
    jumps = stage_moves(data)
    big = robust_outliers(jumps, k=6.0, floor=40.0, side="high")
    if big:
        detail = ", ".join(f"z{sid:02d}: {jumps[sid]:.0f} px" for sid in big)
        out.append(
            Finding(
                NOTE,
                f"The stage moved the sample far between slices at {slice_list(big)}",
                f"{detail} from the slice before. The placement follows the stage; "
                "a stage error shows as a sideways step here.",
                "placement",
                big,
                "stage move",
            )
        )


def _find_slices(data: RunData, out: list[Finding]) -> None:
    for step, name, label, side, floor, section, meaning, tag in (
        (
            "stitch",
            "mean_refinement",
            "tile seams needed large corrections",
            "high",
            1.0,
            "stitching",
            "px on average",
            "seam corrections",
        ),
        (
            "illumination",
            "seam_pearson",
            "tiles match poorly across their seams after the illumination correction",
            "low",
            0.1,
            "stitching",
            "correlation",
            "seam match",
        ),
        (
            "normalize",
            "mean_background",
            "the agarose level differs",
            "both",
            0.5,
            "intensity",
            "background level",
            "background",
        ),
        (
            "normalize",
            "agarose_coverage",
            "the share of agarose in the field is unusual",
            "both",
            0.25,
            "intensity",
            "of the field",
            "agarose share",
        ),
    ):
        values = series(data, lambda r, s=step, n=name: r.value(s, n))
        ids = robust_outliers(values, k=5.0, floor=floor, side=side)
        if ids:
            shown = ", ".join(f"z{sid:02d}: {values[sid]:.2f}" for sid in ids[:8])
            more = f" and {len(ids) - 8} more" if len(ids) > 8 else ""
            out.append(
                Finding(
                    NOTE,
                    f"In {slice_list(ids)} {label}",
                    f"{shown}{more} ({meaning}; median of the brain {median(values.values()):.2f}).",
                    section,
                    ids,
                    tag,
                )
            )
    excluded = data.pooled_profile.get("excluded") or []
    if excluded:
        out.append(
            Finding(
                NOTE,
                f"{count(len(excluded), 'slab was', 'slabs were')} left out of the pooled depth profile",
                f"{', '.join(str(e) for e in excluded)}. They are still corrected with the profile of the others.",
                "depth_profile",
            )
        )


def _find_run(data: RunData, out: list[Finding]) -> None:
    failed = [row for row in data.trace if row.get("status") in ("FAILED", "ABORTED")]
    if failed:
        names = ", ".join(sorted({row.get("name", "?") for row in failed})[:8])
        out.append(
            Finding(
                LOOK,
                f"{count(len(failed), 'task')} failed during the run",
                f"{names}. Tasks that were retried are counted too.",
                "run",
            )
        )
    if not data.images.get("atlas") and str(data.params.get("align_to_ras_enabled", "")).lower() == "true":
        out.append(
            Finding(
                LOOK,
                "The atlas alignment is switched on and left no preview",
                "The step failed, or it had not finished when the report was made.",
                "atlas",
            )
        )
    if data.missing:
        out.append(Finding(NOTE, "Some sections are incomplete", "Not found: " + "; ".join(data.missing) + ".", "run"))


def find(data: RunData) -> list[Finding]:
    """Return the findings of a run, the ones to look at first."""
    out: list[Finding] = []
    for rule in (_find_selection, _find_surface, _find_depth, _find_alignment, _find_slices, _find_run):
        rule(data, out)
    out.sort(key=lambda f: 0 if f.level == LOOK else 1)
    return out


def flagged_slices(findings: list[Finding]) -> dict[int, list[Finding]]:
    """Return ``slice id -> findings`` for the findings that name a slice."""
    flags: dict[int, list[Finding]] = {}
    for finding in findings:
        for sid in finding.slices:
            flags.setdefault(sid, []).append(finding)
    return flags
