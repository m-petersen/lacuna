"""Renderers for ConnectivityMatrix containers.

- "heatmap": matplotlib heatmap with region tick labels. Always available.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lacuna.core.data_types import ConnectivityMatrix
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
