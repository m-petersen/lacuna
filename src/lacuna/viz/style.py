"""The homogeneity layer: one Style object every renderer receives.

Semantic colormaps (what the data MEANS picks the colors), a fixed view
grammar, and shared conventions — so yabplot, nilearn, and niivue output
read as one instrument.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# what the data means -> colormap. Keys are semantics, not analyses.
# "binary" and "lesion" map to sentinel names: matplotlib has no built-in
# equivalents, so the voxel renderer builds the actual colormap objects
# from these names ("lacuna_binary": dark-gray "#404040" -> white;
# "lacuna_lesion": constant light red "#ff8a80" drawn over the MNI
# template).
_SEMANTIC_CMAPS = {
    "stat": "RdBu_r",  # signed statistics: t, Z, effect size, correlation
    "load": "YlOrRd",  # non-negative loads: disconnection %, overlap %, TDI
    "pvalue": "magma",  # significance maps, shown as 1-p (bright = significant)
    "binary": "lacuna_binary",  # generic binary maps
    "lesion": "lacuna_lesion",  # lesion masks: light red on anatomy
}


@dataclass(frozen=True)
class Style:
    """Shared rendering conventions for every lacuna figure."""

    theme: str = "light"  # "light" | "dark"
    surface_views: tuple[str, ...] = (
        "left_lateral",
        "left_medial",
        "right_lateral",
        "right_medial",
    )
    slice_display_mode: str = "z"  # nilearn display_mode for mosaics
    slice_cuts: int = 7  # number of slices in a mosaic
    dpi: int = 150
    extra: dict = field(default_factory=dict)


def semantic_cmap(semantic: str) -> str:
    """Colormap for a data semantic ('stat', 'load', 'pvalue', 'binary', 'lesion')."""
    return _SEMANTIC_CMAPS[semantic]


def value_range(values: np.ndarray, *, signed: bool) -> tuple[float, float]:
    """Display range: symmetric around 0 for signed data, [0, max] otherwise."""
    finite = np.asarray(values)[np.isfinite(values)]
    peak = float(np.max(np.abs(finite))) if finite.size else 0.0
    if peak == 0.0:
        return (-1.0, 1.0) if signed else (0.0, 1.0)
    return (-peak, peak) if signed else (0.0, peak)
