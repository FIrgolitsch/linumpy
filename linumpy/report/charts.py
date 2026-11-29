"""Small inline SVG charts for the report.

Every chart has one vertical axis, thin marks and a slice number on the
horizontal axis. Colours are CSS variables of the page, so the charts follow
its light and dark theme. A mark carries its slice and value in a ``data-tip``
attribute, which the page shows on hover, and in a ``<title>`` for readers
without scripts.
"""

import math
from html import escape
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

WIDTH = 760
LEFT, RIGHT, TOP, BOTTOM = 46, 12, 20, 24


def nice_ticks(low: float, high: float, count: int = 4) -> list[float]:
    """Return round tick values that cover ``low`` to ``high``."""
    if not math.isfinite(low) or not math.isfinite(high):
        return [0.0, 1.0]
    if high <= low:
        pad = abs(low) * 0.1 or 1.0
        low, high = low - pad, high + pad
    raw = (high - low) / max(1, count)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    value = math.floor(low / step + 1e-9) * step
    ticks = [round(value, 10)]
    while ticks[-1] < high - step * 1e-9:
        value += step
        ticks.append(round(value, 10))
    return ticks


def format_number(value: float) -> str:
    """Write a number with the digits a reader needs and no more."""
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 100 or float(value).is_integer():
        return f"{value:,.0f}"
    if magnitude >= 10:
        return f"{value:.1f}"
    if magnitude >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _frame(
    ids: Sequence[int], low: float, high: float, height: int, unit: str
) -> tuple[list[str], float, float, float, float, list[float]]:
    """Return the axes of a chart and the scale factors ``(x0, dx, y0, dy)``."""
    ticks = nice_ticks(low, high)
    low, high = ticks[0], ticks[-1]
    first, last = min(ids), max(ids)
    span = max(1, last - first)
    dx = (WIDTH - LEFT - RIGHT) / span
    dy = (height - TOP - BOTTOM) / (high - low)
    parts = []
    for tick in ticks:
        y = height - BOTTOM - (tick - low) * dy
        parts.append(f'<line class="grid" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{LEFT - 6}" y="{y + 3.5:.1f}" text-anchor="end">{format_number(tick)}</text>')
    every = 10 if span > 40 else 5 if span > 15 else 1
    for sid in range(first, last + 1):
        if sid % every == 0:
            x = LEFT + (sid - first) * dx
            parts.append(f'<text class="tick" x="{x:.1f}" y="{height - 7}" text-anchor="middle">z{sid:02d}</text>')
    if unit:
        parts.append(f'<text class="tick" x="{LEFT - 6}" y="{TOP - 10}" text-anchor="end">{escape(unit)}</text>')
    return parts, float(LEFT - first * dx), dx, float(height - BOTTOM + low * dy), dy, ticks


def _svg(parts: Iterable[str], height: int, label: str) -> str:
    return (
        f'<svg class="chart" viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{escape(label)}" '
        f'preserveAspectRatio="xMidYMid meet">{"".join(parts)}</svg>'
    )


def slice_chart(
    series: Sequence[tuple[str, Mapping[int, float]]],
    unit: str = "",
    highlight: Iterable[int] = (),
    baseline: float | None = None,
    height: int = 150,
    label: str = "",
) -> str:
    """Draw one or a few values per slice as points joined by a thin line.

    Parameters
    ----------
    series : sequence of (name, values)
        ``values`` maps a slice number to a number. Up to three series; the
        first uses the main data colour.
    unit : str
        Unit of the vertical axis, written above it.
    highlight : iterable of int
        Slices drawn larger and in the attention colour.
    baseline : float, optional
        A reference value drawn as a dashed line.
    height : int
        Height of the chart in SVG units.
    label : str
        Accessible name of the chart.
    """
    series = [(name, values) for name, values in series if values]
    if not series:
        return ""
    ids = sorted({sid for _, values in series for sid in values})
    everything = [v for _, values in series for v in values.values()]
    if baseline is not None:
        everything.append(baseline)
    marked = set(highlight)
    parts, x0, dx, y0, dy, _ticks = _frame(ids, min(everything), max(everything), height, unit)
    if baseline is not None:
        y = y0 - baseline * dy
        parts.append(f'<line class="baseline" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>')
    for index, (name, values) in enumerate(series):
        ordered = sorted(values)
        points = " ".join(f"{x0 + sid * dx:.1f},{y0 - values[sid] * dy:.1f}" for sid in ordered)
        parts.append(f'<polyline class="line s{index}" points="{points}"/>')
        for sid in ordered:
            x, y = x0 + sid * dx, y0 - values[sid] * dy
            tip = escape(f"z{sid:02d} · {name}: {format_number(values[sid])}{' ' + unit if unit else ''}")
            flag = " flag" if sid in marked else ""
            radius = 4.5 if sid in marked else 2.5
            parts.append(
                f'<circle class="dot s{index}{flag}" cx="{x:.1f}" cy="{y:.1f}" r="{radius}" data-tip="{tip}" '
                f'data-slice="{sid}"><title>{tip}</title></circle>'
            )
    return _svg(parts, height, label or series[0][0])


def joint_chart(
    joints: Sequence[tuple[int, float, str, str]],
    nominal: float,
    unit: str = "planes",
    height: int = 170,
    label: str = "Depth step of each joint",
) -> str:
    """Draw the depth step of each joint as a stem from the slicing interval.

    Parameters
    ----------
    joints : sequence of (slice, step, kind, tip)
        ``slice`` is the incoming slab, ``kind`` one of ``measured``,
        ``nominal``, ``gap``, ``other``; ``tip`` the text shown on hover.
    nominal : float
        The slicing interval, drawn as the baseline.
    unit : str
        Unit of the vertical axis.
    height : int
        Height of the chart in SVG units.
    label : str
        Accessible name of the chart.
    """
    if not joints:
        return ""
    ids = [sid for sid, *_ in joints]
    steps = [step for _, step, *_ in joints]
    parts, x0, dx, y0, dy, _ticks = _frame(ids, min([*steps, nominal]), max([*steps, nominal]), height, unit)
    base = y0 - nominal * dy
    parts.append(f'<line class="baseline" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{base:.1f}" y2="{base:.1f}"/>')
    for sid, step, kind, tip in joints:
        x, y = x0 + sid * dx, y0 - step * dy
        text = escape(tip)
        parts.append(f'<line class="stem {kind}" x1="{x:.1f}" x2="{x:.1f}" y1="{base:.1f}" y2="{y:.1f}"/>')
        parts.append(
            f'<circle class="dot joint {kind}" cx="{x:.1f}" cy="{y:.1f}" r="3.5" data-tip="{text}" data-slice="{sid}">'
            f"<title>{text}</title></circle>"
        )
    return _svg(parts, height, label)


def profile_chart(
    profiles: Mapping[int, Sequence[float]],
    highlight: Iterable[int] = (),
    reference: Sequence[float] | None = None,
    height: int = 200,
    label: str = "Brightness against depth, one line per slab",
) -> str:
    """Draw the depth profile of every slab as a thin line, each divided by its own maximum.

    Parameters
    ----------
    profiles : mapping of slice to sequence of float
        Mean brightness per plane of each slab.
    highlight : iterable of int
        Slabs drawn in the attention colour, on top.
    reference : sequence of float, optional
        A curve drawn thick over the others, on the same relative scale.
    height : int
        Height of the chart in SVG units.
    label : str
        Accessible name of the chart.
    """
    curves: dict[int, list[float]] = {}
    for sid, profile in profiles.items():
        values = [float(v) for v in profile if math.isfinite(float(v))]
        peak = max(values, default=0.0)
        if len(values) < 4 or peak <= 0:
            continue
        curves[sid] = [v / peak for v in values]
    if not curves:
        return ""
    depth = max(len(c) for c in curves.values())
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    high = 1.0
    dx = (WIDTH - LEFT - RIGHT) / max(1, depth - 1)
    dy = (height - TOP - BOTTOM) / high
    parts = []
    for tick in ticks:
        y = height - BOTTOM - tick * dy
        parts.append(f'<line class="grid" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{LEFT - 6}" y="{y + 3.5:.1f}" text-anchor="end">{format_number(tick)}</text>')
    parts.extend(
        f'<text class="tick" x="{LEFT + plane * dx:.1f}" y="{height - 7}" text-anchor="middle">{plane}</text>'
        for plane in range(0, depth, 10)
    )
    parts.append(f'<text class="tick" x="{WIDTH - RIGHT}" y="{height - 7}" text-anchor="end">plane</text>')
    marked = set(highlight)

    def path(curve: Sequence[float]) -> str:
        return " ".join(f"{LEFT + i * dx:.1f},{height - BOTTOM - min(v, high) * dy:.1f}" for i, v in enumerate(curve))

    for sid in sorted(curves, key=lambda s: s in marked):
        css = "profile flag" if sid in marked else "profile"
        tip = f"z{sid:02d}"
        parts.append(
            f'<polyline class="{css}" points="{path(curves[sid])}" data-tip="{tip}" data-slice="{sid}">'
            f"<title>{tip}</title></polyline>"
        )
    if reference:
        peak = max((float(v) for v in reference), default=0.0)
        if peak > 0:
            parts.append(f'<polyline class="profile ref" points="{path([float(v) / peak for v in reference])}"/>')
    return _svg(parts, height, label)


def bar_rows(rows: Sequence[tuple[str, float, str, str]]) -> str:
    """Draw horizontal bars as HTML: one row per ``(name, value, value as text, note)``."""
    if not rows:
        return ""
    top = max(value for _, value, _, _ in rows) or 1.0
    out = ['<div class="bars">']
    for name, value, text, note in rows:
        share = 100.0 * value / top
        out.append(
            f'<div class="bar-row"><span class="bar-name">{escape(name)}</span>'
            f'<span class="bar-track"><span class="bar-fill" style="width:{share:.1f}%"></span></span>'
            f'<span class="bar-value">{escape(text)}</span>'
            f'<span class="bar-note">{escape(note)}</span></div>'
        )
    out.append("</div>")
    return "".join(out)
