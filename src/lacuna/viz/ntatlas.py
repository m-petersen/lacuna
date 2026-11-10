"""Prepare-time HTML report for a neurotransmitter atlas.

One row per target showing the NT map, the functional network map, and the
structural network map side by side, grouped by NT system (alphabetical,
with targets alphabetical within each system; targets outside the bundled
collection's systems land in a trailing "Other" group). Written by
``lacuna prepare ntf`` into the atlas directory and served by
``lacuna view <ntatlas-dir>``.

The report is fully self-contained (images embedded as base64 PNGs): it can
be opened from disk, mailed around, or archived next to the atlas without
dangling file references.
"""

from __future__ import annotations

import base64
import functools
import io
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from lacuna.utils.progress import progress_bar

if TYPE_CHECKING:
    import numpy as np

NTATLAS_REPORT_FILENAME = "report.html"

#: The three panels of a target row: (column title, filename template,
#: hint shown when the file is not built yet, GM-mask for display?).
#:
#: ONLY the raw NT map is masked, and only for display -- the analysis reads
#: the file untouched. A tracer map is a gray-matter measurement, so its
#: CSF/ventricle fringe is spill-in that clutters the picture without
#: carrying signal (it is 19% of the map's support but 0.1% of its positive
#: mass). The functional network map is a whole-brain correlation map and the
#: structural one is white-matter track density: masking either to gray
#: matter would hide the tissue those lenses actually score.
#:
#: The mask is nilearn's MNI152 gray-matter mask, which comes from the
#: ICBM152-2009 template and is resampled onto this MNI152NLin6Asym grid --
#: so its boundary is approximate. Acceptable for cropping a display fringe;
#: it must never be used to restrict an analysis.
_PANELS = (
    ("NT map (z-scored; focal lens input; GM-masked for display)", "{target}.nii.gz", None, True),
    (
        "Functional network map (mean voxel correlation)",
        "target-{target}_lens-functional_networkmap.nii.gz",
        "lacuna prepare ntf --func-connectome-path ...",
        False,
    ),
    (
        "Structural network map (weighted track density; raw endpoint products)",
        "target-{target}_lens-structural_networkmap.nii.gz",
        "lacuna prepare ntf --struct-connectome-path ... (needs MRtrix3)",
        False,
    ),
)


_STYLE = """
body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 1400px;
       color: #222; }
h1 { font-size: 1.5rem; } h2 { font-size: 1.2rem; margin-top: 2.5rem;
     border-bottom: 1px solid #ccc; padding-bottom: .3rem; }
.target { margin: 1.2rem 0; }
.target h3 { font-size: 1rem; margin: 0 0 .1rem 0; }
.target .source { font-size: .78rem; color: #777; margin: 0 0 .4rem 0; }
.row { display: flex; gap: 12px; flex-wrap: wrap; }
.panel { flex: 1 1 380px; max-width: 460px; }
.panel .caption { font-size: .8rem; color: #555; margin-bottom: .2rem; }
.panel img { width: 100%; border: 1px solid #ddd; border-radius: 4px; }
.missing { display: flex; align-items: center; justify-content: center;
           min-height: 120px; border: 1px dashed #bbb; border-radius: 4px;
           color: #888; font-size: .8rem; text-align: center; padding: .5rem; }
"""


def _target_systems() -> dict[str, str]:
    """``{target: system}`` from the bundled collection's system grouping."""
    from lacuna.data.ntatlas import load_collection, parse_target

    lookup: dict[str, str] = {}
    for system, map_ids in load_collection()["systems"].items():
        for map_id in map_ids:
            lookup[parse_target(map_id)] = system
    return lookup


def _source_line(map_id: str | None) -> str:
    """Human-readable per-map attribution from a NiSpace map id.

    ``target-D1_tracer-sch23390_n-13_dx-hc_pub-kaller2017`` ->
    ``tracer sch23390 &middot; n = 13 &middot; kaller2017``. Unknown keys
    pass through as ``key value``; no map id -> empty string.
    """
    if not map_id:
        return ""
    parts = []
    for chunk in map_id.split("_"):
        key, _, value = chunk.partition("-")
        if key == "target" or not value:
            continue
        if key == "tracer":
            parts.append(f"tracer {value}")
        elif key == "n":
            parts.append(f"n = {value}")
        elif key == "dx":
            parts.append({"hc": "healthy controls"}.get(value, value))
        elif key == "pub":
            parts.append(value)
        else:
            parts.append(f"{key} {value}")
    return " &middot; ".join(parts)


#: Resampled GM masks by grid. Every target in an atlas shares one grid, so
#: without this the mask is rebuilt once per panel -- 0.62 s x 22 targets.
_GM_MASK_CACHE: dict[tuple, np.ndarray] = {}


def _gm_mask_on_grid(img):
    """The MNI gray-matter mask resampled onto *img*'s grid, cached."""
    import numpy as np
    from nilearn.datasets import load_mni152_gm_mask
    from nilearn.image import resample_to_img

    key = (img.shape, img.affine.tobytes())
    cached = _GM_MASK_CACHE.get(key)
    if cached is None:
        mask = resample_to_img(
            load_mni152_gm_mask(resolution=2),
            img,
            interpolation="nearest",
            force_resample=True,
            copy_header=True,
        )
        cached = np.asarray(mask.dataobj) > 0
        _GM_MASK_CACHE[key] = cached
    return cached


def _gm_mask_for(img):
    """The MNI gray-matter mask on *img*'s grid, or None if it would blank it.

    DISPLAY ONLY, and only for the raw tracer maps -- see ``_PANELS`` for why
    the network maps must not be masked, and for the template caveat.
    """
    import numpy as np

    mask_data = _gm_mask_on_grid(img)
    if not (mask_data & (np.asarray(img.dataobj) != 0)).any():
        return None
    return mask_data


def _diversity_section(atlas_dir: Path) -> list[str]:
    """The diversity map, rendered once at the END of the report.

    Written by ``lacuna prepare ntf --func-connectome-path`` but absent from
    ``_PANELS``, which is a per-target grid -- so before this it existed on
    disk and nowhere else a reader would look. It closes the report rather
    than opening it: the per-target maps are what the atlas IS, this is a
    derived summary of them.
    """
    from lacuna.reference.products import diversity_map_path

    captions = {
        "focal": "Diversity of the raw NT maps",
        "functional": "Diversity of the functional network maps",
        "structural": "Diversity of the structural network maps",
    }
    panels = [
        (captions[lens], diversity_map_path(atlas_dir, lens))
        for lens in ("focal", "functional", "structural")
        if diversity_map_path(atlas_dir, lens).exists()
    ]
    if not panels:
        return []
    parts = [
        "<h2>Atlas-level</h2>",
        "<div class='target'>",
        "<p class='source'>Effective number of co-present targets per voxel, one map "
        "per lens.</p>",
        "<div class='row'>",
    ]
    for caption, path in panels:
        png = _render_panel_png(path)
        parts += [
            f"<div class='panel'><div class='caption'>{caption}</div>",
            f"<img src='data:image/png;base64,{png}' alt='{caption}'/>",
            "</div>",
        ]
    parts += ["</div></div>"]
    return parts


def _render_panel_png(nifti_path: Path, gm_mask: bool = False) -> str:
    """One map as a base64 PNG (ortho stat-map view on the MNI background)."""
    import warnings

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np

    img = nib.load(nifti_path)
    # Plotting-internal warnings (e.g. NaN edges from resampling onto the
    # MNI background) are cosmetic; a report render must not crash prepare.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from nilearn.plotting import plot_stat_map

        if gm_mask:
            mask_data = _gm_mask_for(img)
            if mask_data is not None:
                masked = np.asarray(img.dataobj).copy()
                masked[~mask_data] = 0
                img = nib.Nifti1Image(masked, img.affine)
        data = np.asarray(img.dataobj)
        finite = data[np.isfinite(data)]
        # A map with no negative values is not diverging, so it must not be
        # drawn on a red-blue scale: half the colorbar would stand for values
        # that cannot occur, and zero would read as a meaningful midpoint.
        # The diversity map runs 1..n_targets; signed maps keep the diverging
        # scale, where the sign IS the information.
        signed = bool(finite.size) and bool((finite < 0).any())
        # robust vmax: nilearn's default (the map's max) lets a few extreme
        # voxels wash out the contrast, notably in the track-density
        # structural network maps
        _vmin, vmax = _robust_vlim([data], symmetric=signed)
        kwargs = {"vmax": vmax}
        if not signed:
            kwargs["cmap"] = "viridis"
            kwargs["vmin"] = float(finite.min()) if finite.size else 0.0
        display = plot_stat_map(
            img,
            display_mode="ortho",
            colorbar=True,
            annotate=False,
            draw_cross=False,
            **kwargs,
        )
        buffer = io.BytesIO()
        # Save via the matplotlib figure: nilearn >= 0.13's display.savefig
        # wraps its target in Path(), which rejects an in-memory buffer.
        figure = display.frame_axes.figure
        figure.savefig(buffer, format="png", dpi=90, facecolor=figure.get_facecolor())
        display.close()
    plt.close("all")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def build_ntatlas_report(atlas_dir: str | Path, output_path: str | Path | None = None) -> Path:
    """Render the atlas report and return its path.

    Panels whose input file does not exist (products not built yet) render a
    placeholder with the command that would build them, so a maps-only atlas
    still gets a useful report.
    """
    from lacuna.reference.store import load_set

    atlas_dir = Path(atlas_dir)
    output_path = Path(output_path) if output_path else atlas_dir / NTATLAS_REPORT_FILENAME

    refset = load_set(atlas_dir)
    systems = _target_systems()
    map_ids = refset.metadata.get("target_to_map_id") or {}

    # {system: [targets]}, systems alphabetical with "Other" last, targets
    # alphabetical within each system.
    grouped: dict[str, list[str]] = {}
    for target in refset.targets:
        grouped.setdefault(systems.get(target, "Other"), []).append(target)
    ordered_systems = sorted(grouped, key=lambda s: (s == "Other", s))

    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>NT atlas '{refset.name}'</title><style>{_STYLE}</style></head><body>",
        f"<h1>Neurotransmitter atlas '{refset.name}'</h1>",
        f"<p>{len(refset.targets)} targets &middot; space {refset.space} &middot; "
        f"{atlas_dir}</p>",
    ]

    rows = [(system, target) for system in ordered_systems for target in sorted(grouped[system])]
    row_iter = progress_bar(rows, desc="Atlas report", unit="target", total=len(rows))
    current_system = None
    for system, target in row_iter:
        if system != current_system:
            parts.append(f"<h2>{system}</h2>")
            current_system = system
        parts.append(f"<div class='target'><h3>{target}</h3>")
        source = _source_line(map_ids.get(target))
        if source:
            parts.append(f"<p class='source'>{source}</p>")
        parts.append("<div class='row'>")
        for caption, template, hint, gm_mask in _PANELS:
            nifti_path = atlas_dir / template.format(target=target)
            parts.append(f"<div class='panel'><div class='caption'>{caption}</div>")
            if nifti_path.exists():
                png = _render_panel_png(nifti_path, gm_mask=gm_mask)
                parts.append(f"<img src='data:image/png;base64,{png}' alt='{caption}'/>")
            else:
                parts.append(f"<div class='missing'>not built &mdash; {hint}</div>")
            parts.append("</div>")
        parts.append("</div></div>")

    parts.extend(_diversity_section(atlas_dir))
    parts.append("</body></html>")
    output_path.write_text("\n".join(parts))
    return output_path


# ----------------------------------------------------------------------
# Fingerprint radar (used by `lacuna report` for run-ntf outputs)
# ----------------------------------------------------------------------

#: One color per NT system (Okabe-Ito-derived, dark enough for text on
#: white). 'Other' is the neutral fallback for targets outside the bundled
#: collection's systems.
SYSTEM_COLORS = {
    "Acetylcholine": "#E69F00",
    "Dopamine": "#D55E00",
    "Endocannabinoids": "#009E73",
    "GABA": "#56B4E9",
    "Glutamate": "#0072B2",
    "Histamine": "#CC79A7",
    "Noradrenaline": "#B8860B",
    "Opioids": "#7B52AE",
    "Serotonin": "#C2185B",
    "Other": "#7F7F7F",
}


def fingerprint_axis_order(targets, strategy: str = "nt-system") -> list[str]:
    """Targets ordered per the pipeline's axis strategy.

    ``"nt-system"`` groups by neurotransmitter system (alphabetical, 'Other'
    last), then name -- this is ntf's ordering and the default, unchanged
    from before ``strategy`` existed. Any other value, including an unknown
    one, sorts plainly by name: a plot is not worth crashing a report over
    a bad strategy name, and gene-set targets (tf) have no NT system to
    group by in the first place.
    """
    if strategy == "nt-system":
        systems = _target_systems()

        def key(target: str):
            system = systems.get(target, "Other")
            return (system == "Other", system, target)

        return sorted(targets, key=key)
    return sorted(targets)


def _axis_colors(targets, strategy: str) -> dict[str, str]:
    """One display color per target, per axis strategy.

    ``"nt-system"`` colors by neurotransmitter system (today's ntf
    behavior). Any other strategy has no grouping to communicate, so every
    target gets the same neutral color -- the same one ``"nt-system"``
    already uses for targets outside its systems.
    """
    if strategy == "nt-system":
        systems = _target_systems()
        return {
            target: SYSTEM_COLORS.get(systems.get(target, "Other"), SYSTEM_COLORS["Other"])
            for target in targets
        }
    return dict.fromkeys(targets, SYSTEM_COLORS["Other"])


def render_fingerprint_radar(
    values, *, title: str, output_path: Path, strategy: str = "nt-system"
) -> Path:
    """One fingerprint as a radar PNG: axes ordered and colored per
    ``strategy``, values as a filled outline with per-target markers.

    ``strategy="nt-system"`` (ntf's, and the default) groups and colors
    axes by neurotransmitter system, with a legend naming the systems
    present. Any other strategy (``"alphabetical"``, tf's) sorts by name
    and uses a single neutral color for every axis -- there is no grouping
    to communicate, so no legend is drawn either.

    NaN values (e.g. a focal lens outside the set's support, or a structural
    lens with no intersecting streamlines) break the outline and get no
    marker, leaving a visible gap rather than a fabricated 0.
    """
    import warnings as _warnings

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    systems = _target_systems()
    targets = fingerprint_axis_order(values, strategy=strategy)
    colors = _axis_colors(targets, strategy)
    data = np.array([float(values[t]) for t in targets])
    n = len(targets)
    # Plain increasing angles: with theta zero at N and direction -1 below,
    # axis 0 (the alphabetically first system's first target) sits at the
    # top and the order runs clockwise.
    angles = np.arange(n) * 2 * np.pi / n

    finite = data[np.isfinite(data)]
    lo = min(0.0, float(finite.min())) if finite.size else 0.0
    hi = max(0.0, float(finite.max())) if finite.size else 1.0
    pad = 0.12 * (hi - lo or 1.0)

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        fig, ax = plt.subplots(figsize=(6.6, 5.4), subplot_kw={"projection": "polar"})
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        closed = np.append(data, data[0])
        theta = np.append(angles, angles[0])
        ax.plot(theta, closed, color="#2F3B4C", linewidth=1.6, zorder=3)
        ax.fill(theta, np.nan_to_num(closed, nan=lo - pad), color="#2F3B4C", alpha=0.10, zorder=1)

        for angle, value, target in zip(angles, data, targets, strict=True):
            if np.isfinite(value):
                ax.plot(angle, value, "o", markersize=5.5, color=colors[target], zorder=4)

        # zero reference ring when the profile crosses zero
        if lo < 0.0 < hi:
            ring = np.linspace(0, 2 * np.pi, 120)
            ax.plot(
                ring, np.zeros_like(ring), color="#AAAAAA", linewidth=0.8, linestyle="--", zorder=2
            )

        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks(angles)
        ax.set_xticklabels(targets, fontsize=8)
        for label, target in zip(ax.get_xticklabels(), targets, strict=True):
            label.set_color(colors[target])
        ax.tick_params(axis="y", labelsize=7, colors="#888888")
        ax.set_yticks(np.linspace(lo, hi, 4))
        ax.grid(color="#DDDDDD", linewidth=0.6)
        ax.spines["polar"].set_color("#CCCCCC")
        ax.set_title(title, fontsize=11, pad=18, color="#2F3B4C")

        if strategy == "nt-system":
            present = []
            for target in targets:
                system = systems.get(target, "Other")
                if system not in present:
                    present.append(system)
            from matplotlib.lines import Line2D

            handles = [
                Line2D([], [], marker="o", linestyle="", color=SYSTEM_COLORS[s], label=s)
                for s in present
            ]
            ax.legend(
                handles=handles,
                loc="center left",
                bbox_to_anchor=(1.12, 0.5),
                frameon=False,
                fontsize=8,
                handletextpad=0.4,
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return output_path


#: One color per lens for the overlap radar (extended cyclically for any
#: extra entries, e.g. the two structural aggregates).
LENS_COLORS = {
    "focal": "#D55E00",
    "structural": "#0072B2",
    "functional": "#009E73",
}
_LENS_FALLBACK_COLORS = ("#CC79A7", "#E69F00", "#56B4E9", "#7B52AE")


def _overlap_colors(labels) -> dict[str, str]:
    """One distinct color per overlap-radar entry.

    The first entry of a lens keeps the lens color; further variants of the
    same lens (e.g. 'structural (mean)' and 'structural (share)') and
    unknown lenses take fallback colors, so no two entries share a color.
    """
    fallback = iter(_LENS_FALLBACK_COLORS * 4)
    colors: dict[str, str] = {}
    used: set[str] = set()
    for label in labels:
        color = LENS_COLORS.get(label.split(" ")[0])
        if color is None or color in used:
            color = next(c for c in fallback if c not in used)
        colors[label] = color
        used.add(color)
    return colors


def render_fingerprint_overlap_radar(
    values_by_lens, *, title: str, output_path: Path, strategy: str = "nt-system"
) -> Path:
    """All lenses of one subject overlaid on a single radar.

    Cross-lens magnitudes are not comparable, so each lens's vector is
    z-scored within the subject before plotting (NaN-aware) -- the overlay
    compares SHAPES, exactly the quantity that is comparable across lenses.
    Axis ordering matches the per-lens radars (``strategy``, same default);
    per-target system markers are deliberately omitted here -- color
    distinguishes the lenses instead, so ``strategy`` only ever affects
    axis order here, never color.
    """
    import warnings as _warnings

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if len(values_by_lens) < 2:
        raise ValueError(f"Overlap radar needs at least two lenses, got {len(values_by_lens)}.")

    targets = fingerprint_axis_order(
        set().union(*(v.keys() for v in values_by_lens.values())), strategy=strategy
    )
    n = len(targets)
    angles = np.arange(n) * 2 * np.pi / n  # axis 0 at top, clockwise (see below)

    def zscored(values) -> np.ndarray:
        row = np.array([float(values.get(t, np.nan)) for t in targets])
        finite = row[np.isfinite(row)]
        if finite.size < 2 or finite.std() == 0:
            return row - (finite.mean() if finite.size else 0.0)
        return (row - finite.mean()) / finite.std()

    profiles = {lens: zscored(values) for lens, values in values_by_lens.items()}
    all_finite = np.concatenate([p[np.isfinite(p)] for p in profiles.values()])
    lo = min(0.0, float(all_finite.min())) if all_finite.size else -1.0
    hi = max(0.0, float(all_finite.max())) if all_finite.size else 1.0
    pad = 0.12 * (hi - lo or 1.0)

    colors = _overlap_colors(profiles)
    theta = np.append(angles, angles[0])

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        fig, ax = plt.subplots(figsize=(6.6, 5.4), subplot_kw={"projection": "polar"})
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        for lens, profile in profiles.items():
            color = colors[lens]
            closed = np.append(profile, profile[0])
            ax.plot(theta, closed, color=color, linewidth=1.7, label=lens, zorder=3)
            ax.fill(theta, np.nan_to_num(closed, nan=lo - pad), color=color, alpha=0.06, zorder=1)

        ring = np.linspace(0, 2 * np.pi, 120)
        ax.plot(ring, np.zeros_like(ring), color="#AAAAAA", linewidth=0.8, linestyle="--", zorder=2)

        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks(angles)
        ax.set_xticklabels(targets, fontsize=8, color="#444444")
        ax.tick_params(axis="y", labelsize=7, colors="#888888")
        ax.set_yticks(np.linspace(lo, hi, 4))
        ax.grid(color="#DDDDDD", linewidth=0.6)
        ax.spines["polar"].set_color("#CCCCCC")
        ax.set_title(
            f"{title}\n(each lens z-scored within subject)", fontsize=10.5, pad=18, color="#2F3B4C"
        )
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.12, 0.5),
            frameon=False,
            fontsize=8,
            handletextpad=0.6,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return output_path


#: Per-lens map family for the lesion facet: filename template within the
#: atlas directory + the facet's title fragment.
LENS_MAP_TEMPLATES = {
    "focal": ("{target}.nii.gz", "NT maps"),
    "functional": (
        "target-{target}_lens-functional_networkmap.nii.gz",
        "functional network maps",
    ),
    "structural": (
        "target-{target}_lens-structural_networkmap.nii.gz",
        "structural network maps",
    ),
}


@functools.lru_cache(maxsize=96)
def _map_array_cached(path: str, mtime: float):
    """Voxel array of one atlas map, cached across facet renders.

    A cohort report renders one facet stack per lens per subject, each
    reading the same ~22 maps; without caching a 20-subject report paid
    1300+ nibabel loads. Keyed by mtime so a rebuilt atlas is picked up.
    """
    import nibabel as nib
    import numpy as np

    return np.asarray(nib.load(path).dataobj)


def _map_array(path: Path):
    return _map_array_cached(str(path), path.stat().st_mtime)


def _robust_vlim(arrays, *, symmetric: bool) -> tuple[float, float]:
    """Color limits from the 98th percentile of the nonzero finite values.

    Scaling to the max lets a few extreme voxels compress everything else
    into the middle of the colormap; a robust percentile keeps the bulk of
    the map's range visible. Symmetric limits for signed (z-scored /
    correlation) maps, [0, v] for nonnegative density maps.
    """
    import numpy as np

    values = np.concatenate([np.ravel(a) for a in arrays]) if arrays else np.array([])
    values = values[np.isfinite(values) & (values != 0)]
    if symmetric:
        v = float(np.percentile(np.abs(values), 98)) if values.size else 0.0
        v = v or 1.0
        return (-v, v)
    positive = values[values > 0]
    v = float(np.percentile(positive, 98)) if positive.size else 0.0
    return (0.0, v or 1.0)


@dataclass
class LesionFacetStack:
    """A stack of per-slice facet PNGs for one lens.

    ``paths``/``z_indices``/``z_mm`` are index-aligned, ordered inferior to
    superior; ``default_index`` points at the slice with the largest lesion
    cross-section (what a static consumer should show).
    """

    paths: list[Path]
    z_indices: list[int]
    z_mm: list[float]
    default_index: int


def _facet_slice_indices(lesion, mid_k: int, n_slices: int) -> tuple[list[int], int]:
    """The z-indices to render and which of them is the default.

    The default is the slice with the MOST lesion voxels -- the center of
    mass can land between the foci of a multifocal lesion, on a slice
    where the lesion barely appears. Additional slices (``n_slices`` > 1)
    sample the lesion's z-extent at even percentiles (10th-90th),
    deduplicated, with the default always included.
    """
    import numpy as np

    zs = np.nonzero(lesion)[2]
    if zs.size == 0:
        return [mid_k], 0
    counts = np.bincount(zs)
    k_default = int(np.argmax(counts))
    ks = {k_default}
    if n_slices > 1:
        percentiles = np.linspace(10, 90, n_slices)
        ks.update(int(round(v)) for v in np.percentile(zs, percentiles))
    ordered = sorted(ks)
    return ordered, ordered.index(k_default)


def render_lesion_overlap_facet(
    atlas_dir: str | Path,
    lesion_path: str | Path,
    *,
    output_path: Path,
    lens: str = "focal",
    n_slices: int = 1,
) -> LesionFacetStack:
    """Small-multiples axial view: the lesion outlined on one lens's maps.

    One shared axial slice across all targets, ordered like the radars
    (NT system, then alphabet), each panel just the map plus the lesion
    contour and a system-colored target label -- minimal annotation by
    design. Per lens, the maps are the ones that lens actually reads: the
    z-scored NT maps for focal, the functional network maps for
    functional, the structural network maps for structural. It answers
    the question a fingerprint reader has first: WHICH of this lens's
    territories does the lesion actually sit in?

    ``n_slices`` > 1 renders a stack of facets sampling the lesion's
    z-extent (see :func:`_facet_slice_indices`); the single-slice call
    keeps the exact ``output_path`` filename, additional slices get a
    ``_z<k>`` filename suffix. Color limits are shared across slices AND
    targets, so sliding through the stack never rescales the colormap.

    Raises FileNotFoundError when the lens's maps are not in the atlas
    (network maps not built yet).
    """
    import warnings as _warnings

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    from nilearn.image import resample_to_img

    from lacuna.reference.store import load_set

    atlas_dir = Path(atlas_dir)
    refset = load_set(atlas_dir)
    systems = _target_systems()
    targets = fingerprint_axis_order(refset.targets)
    del refset

    template, _title_maps = LENS_MAP_TEMPLATES[lens]
    map_paths = {t: atlas_dir / template.format(target=t) for t in targets}
    missing = [t for t, mp in map_paths.items() if not mp.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} {lens} map(s) missing from {atlas_dir} "
            f"(e.g. {map_paths[missing[0]].name}); build them with "
            "'lacuna prepare ntf'."
        )
    map_imgs = {t: nib.load(mp) for t, mp in map_paths.items()}

    reference_img = map_imgs[targets[0]]
    lesion_img = nib.load(lesion_path)
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        lesion_on_grid = resample_to_img(
            lesion_img, reference_img, interpolation="nearest", force_resample=True
        )
    lesion = np.asarray(lesion_on_grid.dataobj) > 0
    ks, default_index = _facet_slice_indices(lesion, reference_img.shape[2] // 2, n_slices)

    map_data = {t: _map_array(map_paths[t]) for t in targets}
    # structural network maps are nonnegative track densities → a
    # sequential colormap from 0; the z-scored NT maps and functional
    # correlation maps are signed → diverging, symmetric around 0.
    symmetric = lens != "structural"
    cmap = "RdBu_r" if symmetric else "inferno"
    vmin_all, vmax_all = _robust_vlim(
        [map_data[t][:, :, k] for t in targets for k in ks], symmetric=symmetric
    )

    n = len(targets)
    ncols = 6
    nrows = -(-n // ncols)
    paths: list[Path] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for k in ks:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            fig, axes = plt.subplots(nrows, ncols, figsize=(1.55 * ncols, 1.8 * nrows))
            for ax, target in zip(np.ravel(axes), targets, strict=False):
                data = map_data[target][:, :, k].T
                masked = np.ma.masked_where(data == 0, data)
                ax.imshow(masked, origin="lower", cmap=cmap, vmin=vmin_all, vmax=vmax_all)
                ax.contour(lesion[:, :, k].T, levels=[0.5], colors="#00E5CC", linewidths=1.1)
                color = SYSTEM_COLORS.get(systems.get(target, "Other"), SYSTEM_COLORS["Other"])
                # ax.text, not set_title: title auto-positioning recomputes
                # every axes' child bboxes on draw, which dominated the
                # render time of these 110-panel figures.
                ax.text(
                    0.5,
                    1.02,
                    target,
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=color,
                )
                ax.set_axis_off()
            for ax in np.ravel(axes)[n:]:
                ax.set_axis_off()
            fig.suptitle(
                f"lesion (outline) on the {_title_maps}",
                fontsize=9,
                color="#555555",
            )
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            if len(ks) == 1:
                slice_path = output_path
            else:
                slice_path = output_path.with_name(
                    f"{output_path.name[: -len('.png')]}_z{k:03d}.png"
                    if output_path.name.endswith(".png")
                    else f"{output_path.name}_z{k:03d}"
                )
            fig.savefig(slice_path, dpi=150, facecolor="white")
            plt.close(fig)
        paths.append(slice_path)

    affine = reference_img.affine
    z_mm = [float(affine[2, 2] * k + affine[2, 3]) for k in ks]
    return LesionFacetStack(paths=paths, z_indices=ks, z_mm=z_mm, default_index=default_index)
