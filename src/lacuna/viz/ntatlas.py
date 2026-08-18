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
import io
from pathlib import Path

from lacuna.utils.progress import progress_bar

NTATLAS_REPORT_FILENAME = "report.html"

#: The three panels of a target row: (column title, filename template,
#: hint shown when the file is not built yet, GM-mask for display?).
#: The NT map and the functional network map are gray-matter signals, so
#: CSF/ventricle spill-in is masked out FOR DISPLAY ONLY (the analysis is
#: untouched); the structural network map is white-matter track density and
#: must not be GM-masked.
_PANELS = (
    ("NT map (z-scored; focal lens input; GM-masked for display)", "{target}.nii.gz", None, True),
    (
        "Functional network map (mean voxel correlation; GM-masked for display)",
        "target-{target}_lens-functional_networkmap.nii.gz",
        "lacuna prepare ntf --func-connectome-path ...",
        True,
    ),
    (
        "Structural network map (track density from endpoint-product weights)",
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


def _gm_mask_for(img):
    """The MNI GM mask on *img*'s grid, or None when masking would blank it.

    Display-only: GM masking removes CSF/ventricle spill-in from the
    gray-matter panels. When the intersection is empty (e.g. a tiny test
    volume off the GM), fall back to no mask rather than an empty plot.
    """
    import numpy as np
    from nilearn.datasets import load_mni152_gm_mask
    from nilearn.image import resample_to_img

    mask = resample_to_img(
        load_mni152_gm_mask(resolution=2), img, interpolation="nearest", force_resample=True
    )
    mask_data = np.asarray(mask.dataobj) > 0
    if not (mask_data & (np.asarray(img.dataobj) != 0)).any():
        return None
    return mask_data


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


def _render_panel_png(nifti_path: Path, gm_mask: bool) -> str:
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
                data = np.asarray(img.dataobj).copy()
                data[~mask_data] = 0
                img = nib.Nifti1Image(data, img.affine)
        display = plot_stat_map(
            img, display_mode="ortho", colorbar=True, annotate=False, draw_cross=False
        )
        buffer = io.BytesIO()
        display.savefig(buffer, dpi=90)
        display.close()
    plt.close("all")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def build_ntatlas_report(atlas_dir: str | Path, output_path: str | Path | None = None) -> Path:
    """Render the atlas report and return its path.

    Panels whose input file does not exist (products not built yet) render a
    placeholder with the command that would build them, so a maps-only atlas
    still gets a useful report.
    """
    from lacuna.refmaps.store import load_set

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


def fingerprint_axis_order(targets) -> list[str]:
    """Targets ordered by NT system (alphabetical, 'Other' last), then name."""
    systems = _target_systems()

    def key(target: str):
        system = systems.get(target, "Other")
        return (system == "Other", system, target)

    return sorted(targets, key=key)


def render_fingerprint_radar(values, *, title: str, output_path: Path) -> Path:
    """One fingerprint as a radar PNG: axes ordered by NT system, colored per
    system, values as a filled outline with per-target markers.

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
    targets = fingerprint_axis_order(values)
    data = np.array([float(values[t]) for t in targets])
    n = len(targets)
    angles = np.pi / 2 - np.arange(n) * 2 * np.pi / n  # clockwise from top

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
                color = SYSTEM_COLORS.get(systems.get(target, "Other"), SYSTEM_COLORS["Other"])
                ax.plot(angle, value, "o", markersize=5.5, color=color, zorder=4)

        # zero reference ring when the profile crosses zero
        if lo < 0.0 < hi:
            ring = np.linspace(0, 2 * np.pi, 120)
            ax.plot(
                ring, np.zeros_like(ring), color="#AAAAAA", linewidth=0.8, linestyle="--", zorder=2
            )

        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks((np.pi / 2 - np.arange(n) * 2 * np.pi / n) % (2 * np.pi))
        ax.set_xticklabels(targets, fontsize=8)
        for label, target in zip(ax.get_xticklabels(), targets, strict=True):
            label.set_color(SYSTEM_COLORS.get(systems.get(target, "Other"), SYSTEM_COLORS["Other"]))
        ax.tick_params(axis="y", labelsize=7, colors="#888888")
        ax.set_yticks(np.linspace(lo, hi, 4))
        ax.grid(color="#DDDDDD", linewidth=0.6)
        ax.spines["polar"].set_color("#CCCCCC")
        ax.set_title(title, fontsize=11, pad=18, color="#2F3B4C")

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
