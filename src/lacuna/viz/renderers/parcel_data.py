"""Renderers for ParcelData containers.

- "table": self-contained HTML table with CSS value bars. Always available.
"""

from __future__ import annotations

import html
import math

from lacuna.core.data_types import ParcelData
from lacuna.viz.registry import register
from lacuna.viz.style import Style


@register(ParcelData, "table")
def render_table(
    container: ParcelData,
    style: Style,
    *,
    semantic: str = "load",
    top_n: int | None = None,
) -> str:
    """Sortable-friendly HTML table with inline CSS value bars.

    For "stat" semantics (signed values), rows rank by magnitude
    (``abs(value)``) so a large negative statistic outranks a small
    positive one; other semantics rank by raw value. Non-finite values
    (NaN) sort last and render a zero-width bar instead of poisoning the
    peak computation.
    """

    def sort_key(kv: tuple[str, float]) -> float:
        value = kv[1]
        if not math.isfinite(value):
            return float("-inf")
        return abs(value) if semantic == "stat" else value

    items = sorted(container.data.items(), key=sort_key, reverse=True)
    if top_n:
        items = items[:top_n]
    peak = max((abs(v) for _, v in items if math.isfinite(v)), default=1.0) or 1.0
    rows = []
    for region, value in items:
        finite = math.isfinite(value)
        width = (abs(value) / peak * 100.0) if finite else 0.0
        neg_class = " neg" if finite and value < 0 else ""
        rows.append(
            f"<tr><td>{html.escape(str(region))}</td>"
            f"<td class='num'>{value:.3f}</td>"
            f"<td class='bar'><div class='bar-fill{neg_class}' "
            f"style='width:{width:.1f}%'></div></td></tr>"
        )
    return (
        "<table class='parcel-table'>"
        "<thead><tr><th>region</th><th>value</th><th></th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
