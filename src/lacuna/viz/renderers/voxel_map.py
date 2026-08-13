"""Renderers for VoxelMap containers.

- "slices":    nilearn 2-D mosaic (the radiological view). Static PNG.
- "surface3d": yabplot 3-D voxel/projection render. Static PNG. Needs
               the viz extra + offscreen GL; raises RendererUnavailable
               otherwise.
- "niivue":    pure config dict for an embedded interactive viewer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lacuna.core.data_types import VoxelMap
from lacuna.viz.errors import RendererUnavailable
from lacuna.viz.registry import register
from lacuna.viz.style import Style, semantic_cmap, value_range

# niivue ships its own colormap vocabulary (verified by inspecting the
# `cmaps` object literal in src/lacuna/viz/report/assets/niivue.umd.js),
# distinct from matplotlib's. "blue2red" is the closest available
# diverging blue/red map to RdBu_r (it does run blue -> ... -> red,
# unlike "winter" which is a blue-only sequential map that never
# reaches red). "redyell" (red -> orange -> yellow) is the closest
# sequential match to YlOrRd's hue family, unlike "warm" which only
# spans orange -> yellow and never reaches red. "magma" exists in the
# vendored bundle and matches the matplotlib pvalue family (magma_r),
# keeping significance maps visually distinct from load maps. Binary
# masks use "gray" (black -> white).
_NIIVUE_CMAPS = {
    "stat": "blue2red",
    "pvalue": "magma",
    "binary": "gray",
}
_NIIVUE_CMAP_DEFAULT = "redyell"


def _signed(semantic: str) -> bool:
    return semantic == "stat"


@register(VoxelMap, "slices")
def render_slices(
    container: VoxelMap,
    style: Style,
    *,
    output_path: str | Path,
    semantic: str = "stat",
    threshold: float | None = None,
    title: str | None = None,
) -> Path:
    """nilearn slice mosaic; always available (matplotlib Agg)."""
    import matplotlib

    matplotlib.use("Agg")
    from nilearn import plotting

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(container.data.dataobj)
    lo, hi = value_range(data, signed=_signed(semantic))
    cmap = semantic_cmap(semantic)
    vmin = None
    if cmap == "lacuna_binary":
        # binary masks: custom dark-gray -> white map (matplotlib has no
        # built-in equivalent; semantic_cmap returns a sentinel name) with
        # a fixed 0..1 range so the mask always reads as white on the
        # anatomical background.
        from matplotlib.colors import LinearSegmentedColormap

        cmap = LinearSegmentedColormap.from_list("lacuna_binary", ["#404040", "#FFFFFF"])
        vmin, hi = 0.0, 1.0
    # nilearn's colorbar tick formatter (get_cbar_ticks) runs its rounding
    # lambda through np.vectorize, whose otype-probing machinery spuriously
    # raises an "invalid value encountered" FPE flag on this numpy version
    # even though the values involved are all finite (reproduced with a
    # bare np.vectorize call on plain tick arrays). errstate(invalid=
    # "ignore") scopes the suppression to that FPE class only, around the
    # exact call that triggers it.
    with np.errstate(invalid="ignore"):
        display = plotting.plot_stat_map(
            container.data,
            display_mode=style.slice_display_mode,
            cut_coords=style.slice_cuts,
            cmap=cmap,
            vmin=vmin,
            vmax=hi,
            threshold=threshold,
            colorbar=True,
            # no title by default: in reports the HTML section heading
            # already names the map, and nilearn's title bar duplicates it
            title=title,
            black_bg=style.theme == "dark",
            annotate=True,
        )
        display.savefig(str(output_path), dpi=style.dpi)
    display.close()
    return output_path


@register(VoxelMap, "surface3d")
def render_surface3d(
    container: VoxelMap,
    style: Style,
    *,
    output_path: str | Path,
    semantic: str = "stat",
) -> Path:
    """yabplot 3-D render of the volume. Degrades via RendererUnavailable."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yabplot as yab
    except ImportError as e:
        raise RendererUnavailable(
            "yabplot is not installed — install the viz extra: pip install 'lacuna[viz]'"
        ) from e

    import tempfile

    import nibabel as nib

    data = np.asarray(container.data.dataobj)
    lo, hi = value_range(data, signed=_signed(semantic))
    try:
        # yabplot's voxelwise plot reads from a NIfTI path
        with tempfile.TemporaryDirectory() as tmp:
            nii_path = Path(tmp) / "map.nii.gz"
            nib.save(container.data, nii_path)
            yab.plot_voxelwise(
                str(nii_path),
                threshold="95%",
                cmap=semantic_cmap(semantic),
                vminmax=[lo, hi],
                views=list(style.surface_views),
                display_type="matplotlib",
                export_path=str(output_path),
            )
    except RendererUnavailable:
        raise
    except Exception as e:  # PyVista/GL failures on headless boxes land here
        raise RendererUnavailable(f"yabplot rendering failed ({e})") from e
    if not output_path.is_file():
        raise RendererUnavailable("yabplot did not write the expected figure")
    return output_path


@register(VoxelMap, "niivue")
def render_niivue(
    container: VoxelMap,
    style: Style,
    *,
    data_ref: str,
    semantic: str = "stat",
) -> dict:
    """Config for an embedded niivue viewer. Pure — writes nothing.

    ``data_ref`` is the URL the report will use (relative path or data
    URI when bundling).
    """
    data = np.asarray(container.data.dataobj)
    lo, hi = value_range(data, signed=_signed(semantic))
    return {
        "volumes": [
            {
                "url": data_ref,
                "name": container.name,
                "colormap": _NIIVUE_CMAPS.get(semantic, _NIIVUE_CMAP_DEFAULT),
                "cal_min": lo,
                "cal_max": hi,
                "opacity": 1.0,
            }
        ],
        "semantic": semantic,
    }
