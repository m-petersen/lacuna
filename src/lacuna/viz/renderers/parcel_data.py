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
    label_header: str = "region",
    rank: str | None = None,
) -> str:
    """Sortable-friendly HTML table with inline CSS value bars.

    Default ranking: for "stat" semantics (signed values), rows rank by
    magnitude (``abs(value)``) so a large negative statistic outranks a
    small positive one; other semantics rank by raw value. ``rank="value"``
    forces signed-value descending instead (a fingerprint reads top-coupled
    to bottom-coupled; a large negative belongs at the bottom). Non-finite
    values (NaN) sort last and render a zero-width bar instead of poisoning
    the peak computation. ``label_header`` names the label column ("region"
    for parcel atlases, "target" for reference-map fingerprints).
    """

    def sort_key(kv: tuple[str, float]) -> float:
        value = kv[1]
        if not math.isfinite(value):
            return float("-inf")
        if rank == "value":
            return value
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
        f"<thead><tr><th>{html.escape(label_header)}</th><th>value</th><th></th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
