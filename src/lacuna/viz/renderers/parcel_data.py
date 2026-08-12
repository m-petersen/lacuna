"""Renderers for ParcelData containers.

- "table":   self-contained HTML table with CSS value bars. Always available.
- "surface": yabplot cortical/subcortical parcel surface (dict-by-name).
             Needs viz extra + a mapped atlas; RendererUnavailable otherwise.
"""

from __future__ import annotations

import html
import math
from pathlib import Path

from lacuna.core.data_types import ParcelData
from lacuna.viz import atlas_bridge
from lacuna.viz.errors import RendererUnavailable
from lacuna.viz.registry import register
from lacuna.viz.style import Style, semantic_cmap, value_range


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


@register(ParcelData, "surface")
def render_surface(
    container: ParcelData,
    style: Style,
    *,
    output_path: str | Path,
    atlas_name: str,
    semantic: str = "load",
) -> Path:
    """yabplot parcel surface routed by atlas category. Degrades via
    RendererUnavailable (UnsupportedAtlas is a subclass)."""
    import numpy as np

    mapping = atlas_bridge.resolve(atlas_name)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yabplot as yab
    except ImportError as e:
        raise RendererUnavailable(
            "yabplot is not installed — install the viz extra: pip install 'lacuna[viz]'"
        ) from e

    data = {mapping.transform(k): v for k, v in container.data.items()}
    values = np.array(list(container.data.values()), dtype=float)
    lo, hi = value_range(values, signed=semantic == "stat")
    plot_fn = yab.plot_cortical if mapping.category == "cortical" else yab.plot_subcortical
    try:
        plot_fn(
            data=data,
            atlas=mapping.yabplot_atlas,
            cmap=semantic_cmap(semantic),
            vminmax=[lo, hi],
            views=list(style.surface_views),
            display_type="matplotlib",
            export_path=str(output_path),
        )
    except Exception as e:
        raise RendererUnavailable(f"yabplot parcel rendering failed ({e})") from e
    if not output_path.is_file():
        raise RendererUnavailable("yabplot did not write the expected figure")
    return output_path
