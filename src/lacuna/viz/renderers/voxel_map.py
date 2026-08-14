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

# niivue ships its own colormap vocabulary (verified by executing the
# vendored src/lacuna/viz/report/assets/niivue.umd.js and listing
# `cmapper.colormaps()`), distinct from matplotlib's. Overlays sit on an
# MNI T1 underlay, so exact-zero voxels must be transparent: every
# niivue colormap LUT ramps its alpha channel from 0 at index 0, and
# values at/below cal_min map to LUT index 0 — i.e. a cal_min epsilon
# makes zeros fully transparent. That rules out "blue2red" with a
# symmetric cal range for signed stats (zero would map to the LUT
# midpoint and paint an opaque haze over the whole grid); instead signed
# maps use "redyell" for positives plus colormapNegative "blue2cyan"
# for negatives (niivue's idiomatic diverging display, hue-compatible
# with matplotlib's RdBu_r: warm = positive, cool = negative).
# Non-negative "load" maps (disconnection %, overlap, TDI) pair with
# matplotlib's "Reds" in the static figures; the vendored 0.45 bundle
# ships no white-to-red ramp (candidates checked by executing the
# bundle and dumping cmapper's control points: "afni_reds_inv" starts
# yellow, "hot"/"hotiron" pass through yellow/white), so panels use
# "red" — the single-hue black->red intensity ramp. Its dark low end is
# invisible anyway: alpha ramps from 0 at LUT index 0, so low values
# fade to transparent over the T1 and only the red hue family reads,
# matching the Reds slices. Significance maps are displayed on the
# SIGNIFICANCE scale (1−p, derived by the report builder), so forward
# "magma" (bundled in niivue 0.45; bright at HIGH values) is exactly
# right: bright = high 1−p = significant, matching the static "magma"
# slice figures. Generic binary maps use "gray" (black -> white);
# lesion masks use "red" at reduced opacity (light-red highlight on
# the anatomy).
_NIIVUE_CMAPS = {
    "stat": "redyell",
    "load": "red",
    "pvalue": "magma",
    "binary": "gray",
    "lesion": "red",
}
_NIIVUE_CMAP_DEFAULT = "redyell"
_NIIVUE_STAT_NEGATIVE_CMAP = "blue2cyan"

# below/at this value a voxel maps to LUT index 0 (alpha 0) in niivue,
# and nilearn hides it via `threshold` — exact zeros become transparent
# so the MNI template shows through. For p-maps this also hides p == 0
# exactly, which is negligible (out-of-brain voxels are 0 anyway and an
# in-brain p of exactly 0.0 cannot occur with permutation counts).
_ZERO_EPSILON = 1e-6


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
    bg_img=None,
) -> Path:
    """nilearn slice mosaic; always available (matplotlib Agg).

    ``bg_img`` (path or image) is the anatomical background; the report
    builder passes the SAME cached MNI152 T1 that backs the niivue
    underlay so both views provably share one source. When None,
    ``plot_stat_map`` falls back to its own MNI152 default (same
    template family). ``threshold`` defaults to a tiny epsilon so
    exact-zero voxels are transparent and the anatomy shows through.
    Pass an explicit ``threshold`` to override.
    """
    import matplotlib

    matplotlib.use("Agg")
    from nilearn import plotting

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if threshold is None:
        threshold = _ZERO_EPSILON
    data = np.asarray(container.data.dataobj)
    lo, hi = value_range(data, signed=_signed(semantic))
    cmap = semantic_cmap(semantic)
    vmin = None
    colorbar = True
    if cmap == "lacuna_binary":
        # binary masks: custom dark-gray -> white map (matplotlib has no
        # built-in equivalent; semantic_cmap returns a sentinel name) with
        # a fixed 0..1 range so the mask always reads as white on the
        # anatomical background.
        from matplotlib.colors import LinearSegmentedColormap

        cmap = LinearSegmentedColormap.from_list("lacuna_binary", ["#404040", "#FFFFFF"])
        vmin, hi = 0.0, 1.0
    elif cmap == "lacuna_lesion":
        # lesion masks: constant light red on the MNI template (the
        # epsilon threshold keeps 0 transparent, so only the lesion is
        # tinted). A colorbar for a constant color is noise — off.
        from matplotlib.colors import LinearSegmentedColormap

        cmap = LinearSegmentedColormap.from_list("lacuna_lesion", ["#ff8a80", "#ff8a80"])
        vmin, hi = 0.0, 1.0
        colorbar = False
    # nilearn's colorbar tick formatter (get_cbar_ticks) runs its rounding
    # lambda through np.vectorize, whose otype-probing machinery spuriously
    # raises an "invalid value encountered" FPE flag on this numpy version
    # even though the values involved are all finite (reproduced with a
    # bare np.vectorize call on plain tick arrays). errstate(invalid=
    # "ignore") scopes the suppression to that FPE class only, around the
    # exact call that triggers it.
    # only forward bg_img when the caller supplied one — passing
    # bg_img=None to plot_stat_map means "no background at all", not
    # "use the default MNI152"
    bg_kwargs = {} if bg_img is None else {"bg_img": bg_img}
    with np.errstate(invalid="ignore"):
        display = plotting.plot_stat_map(
            container.data,
            display_mode=style.slice_display_mode,
            cut_coords=style.slice_cuts,
            cmap=cmap,
            vmin=vmin,
            vmax=hi,
            threshold=threshold,
            colorbar=colorbar,
            # no title by default: in reports the HTML section heading
            # already names the map, and nilearn's title bar duplicates it
            title=title,
            black_bg=style.theme == "dark",
            annotate=True,
            **bg_kwargs,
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
    bg_ref: str | None = None,
    cal_min: float | None = None,
    cal_max: float | None = None,
) -> dict:
    """Config for an embedded niivue viewer. Pure — writes nothing.

    ``data_ref`` is the URL the report will use (relative path or data
    URI when bundling). ``bg_ref``, if given, is the URL of an MNI T1
    anatomical underlay listed as the first (base) volume: grayscale,
    full opacity, no cal clipping. ``cal_min``/``cal_max`` override the
    computed color range (used by significance views, where the ramp
    must span [1−alpha, 1] rather than the data range).

    By default the overlay's ``cal_min`` is a tiny epsilon: niivue maps
    values at/below cal_min to colormap LUT index 0, whose alpha is 0 in
    every colormap the report uses — exact-zero voxels render fully
    transparent and the anatomy shows through (verified empirically in
    headless Firefox against the vendored bundle). Signed stat maps get
    ``colormapNegative`` so negative values stay visible (a symmetric
    cal range would instead paint zeros with the LUT midpoint).
    """
    data = np.asarray(container.data.dataobj)
    lo, hi = value_range(data, signed=_signed(semantic))
    overlay = {
        "url": data_ref,
        "name": container.name,
        "colormap": _NIIVUE_CMAPS.get(semantic, _NIIVUE_CMAP_DEFAULT),
        "cal_min": _ZERO_EPSILON if cal_min is None else cal_min,
        "cal_max": hi if cal_max is None else cal_max,
        # lesions read as a light tint over the anatomy; other overlays
        # stay near-opaque but let the template ghost through
        "opacity": 0.6 if semantic == "lesion" else 0.8,
    }
    if _signed(semantic):
        # negatives mirror the positive range: niivue defaults
        # cal_minNeg/cal_maxNeg to the negated cal range when unset
        overlay["colormapNegative"] = _NIIVUE_STAT_NEGATIVE_CMAP
    volumes = []
    if bg_ref:
        volumes.append(
            {
                "url": bg_ref,
                "name": "mni_t1_brain.nii.gz",
                "colormap": "gray",
                "opacity": 1.0,
            }
        )
    volumes.append(overlay)
    return {"volumes": volumes, "semantic": semantic}
