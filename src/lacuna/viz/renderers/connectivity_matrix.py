"""Renderers for ConnectivityMatrix containers.

- "heatmap":      matplotlib heatmap with region tick labels. Always available.
- "connectome3d": yabplot 3-D connectome (mapped atlases only), degrading
                  via RendererUnavailable like the parcel surfaces.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lacuna.core.data_types import ConnectivityMatrix
from lacuna.viz.errors import RendererUnavailable
from lacuna.viz.registry import register
from lacuna.viz.style import Style, semantic_cmap, value_range


@register(ConnectivityMatrix, "heatmap")
def render_heatmap(
    container: ConnectivityMatrix,
    style: Style,
    *,
    output_path: str | Path,
    semantic: str = "stat",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(container.matrix, dtype=float)
    lo, hi = value_range(matrix, signed=semantic == "stat")
    fig, ax = plt.subplots(figsize=(6, 5), dpi=style.dpi)
    im = ax.imshow(matrix, cmap=semantic_cmap(semantic), vmin=lo, vmax=hi)
    labels = container.region_labels
    if labels is not None and len(labels) <= 30:
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
        ax.set_yticks(range(len(labels)), labels, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(container.name)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


@register(ConnectivityMatrix, "connectome3d")
def render_connectome3d(
    container: ConnectivityMatrix,
    style: Style,
    *,
    output_path: str | Path,
    atlas_name: str,
) -> Path:
    from lacuna.viz import atlas_bridge

    mapping = atlas_bridge.resolve(atlas_name)
    output_path = Path(output_path)
    try:
        import yabplot as yab
    except ImportError as e:
        raise RendererUnavailable(
            "yabplot is not installed — install the viz extra: pip install 'lacuna[viz]'"
        ) from e
    output_path.parent.mkdir(parents=True, exist_ok=True)

    matrix_values = np.asarray(container.matrix, dtype=float)
    if container.region_labels is not None:
        # Label the matrix with yabplot's region vocabulary so yabplot can
        # reindex to its own canonical atlas order, regardless of the order
        # lacuna's region_labels happen to be in.
        import pandas as pd

        labels = [mapping.transform(label) for label in container.region_labels]
        matrix_arg = pd.DataFrame(matrix_values, index=labels, columns=labels)
    else:
        matrix_arg = matrix_values

    try:
        yab.plot_connectome(
            matrix=matrix_arg,
            atlas=mapping.yabplot_atlas,
            views=list(style.surface_views),
            display_type="matplotlib",
            export_path=str(output_path),
            edge_threshold="95%",
            node_color="strength",
        )
    except Exception as e:
        raise RendererUnavailable(f"yabplot connectome rendering failed ({e})") from e
    if not output_path.is_file():
        raise RendererUnavailable("yabplot did not write the expected figure")
    return output_path
