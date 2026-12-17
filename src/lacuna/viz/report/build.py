"""Build HTML reports from discovered lacuna outputs.

Per-subject pages show the lesion mask and every discovered feature
(voxel maps as slice mosaics + an interactive niivue panel; parcel
outputs as a full HTML table folded into a collapsed, scrollable
<details> element). A cohort index
links every subject page. Every renderer call goes through
``_safe_render`` so a missing backend, an unmapped atlas, or an
unexpected renderer bug degrades to an inline error card instead of
crashing the whole report.

Statistics group pages (per scaffold discovered by
``discover_report_inputs``) and ``--bundle`` (self-contained,
single-file reports with data embedded as base64) are implemented in
``_build_group_page`` / the bundle branches below.
"""

from __future__ import annotations

import base64
import functools
import html
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import jinja2

import lacuna.viz.renderers  # noqa: F401  (triggers renderer registration)
from lacuna.core.data_types import ParcelData, VoxelMap
from lacuna.reference.pipelines import is_profiling
from lacuna.utils.progress import progress_bar
from lacuna.viz.errors import RendererUnavailable
from lacuna.viz.registry import render
from lacuna.viz.report.discovery import ReportInputs, discover_report_inputs
from lacuna.viz.style import Style

_ASSETS = Path(__file__).parent / "assets"

# subject-level p-value maps are displayed as significance (1-p),
# thresholded at this alpha: sig = 1-p where 0 < p <= alpha, else 0
_PVALUE_ALPHA = 0.05

# canonical analysis order on subject pages (lesion section always
# first). Registered profile pipelines (ntp, tf, ...) sort as a group
# right after the fixed analyses, alphabetically among themselves, so a
# new pipeline needs no edit here; anything else unrecognized sorts last.
_ANALYSIS_ORDER = ("fd", "fnm", "snm", "afnm")


def _analysis_sort_key(analysis: str) -> tuple:
    try:
        return (0, _ANALYSIS_ORDER.index(analysis), "")
    except ValueError:
        if is_profiling(analysis):
            return (1, 0, analysis)
        return (2, 0, analysis)


def _feature_sort_key(feature) -> tuple:
    # within one analysis: volume (voxel map) sections before tabular
    # (parcel) sections, then by element space (so all measures of one
    # atlas / reference-map set sit together, matching the "<space> —
    # <measure>" heading), then by measure
    return (
        0 if feature.kind == "voxel" else 1,
        feature.atlas or "",
        feature.token,
        feature.desc or "",
    )


def _feature_id(feature) -> str:
    """Filename/label-safe id unique within one analysis.

    The measure alone is not unique: the same measure (e.g. fd
    ``damagepct``) can exist for several atlases, which would collide in
    asset filenames and render-slot labels, so the element space is
    folded in whenever there is one — and so is the desc when it names a
    distinct variant of the measure (the ntp structural mean/share files
    would otherwise collide in radar paths), and the reference-map
    source of a multi-source ntp run.
    """
    if feature.atlas and feature.atlas != feature.token:
        base = f"{feature.atlas}-{feature.token}"
    else:
        base = feature.token
    if feature.desc and feature.desc != feature.token:
        base = f"{base}-{feature.desc}"
    if feature.source:
        # ntp --source both: one profile per lens per source
        base = f"{feature.source}-{base}"
    return base


@dataclass
class ReportResult:
    """What a ``build_reports`` call produced."""

    output_dir: Path
    pages: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _logo_data_uri() -> str:
    """The packaged lacuna logo as a self-contained data URI (~10 KB), so
    every page — bundled or not — can brand the header without an extra
    asset file."""
    svg = (_ASSETS / "logo.svg").read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(svg).decode("ascii")


def _env() -> jinja2.Environment:
    env = jinja2.Environment(
        loader=jinja2.PackageLoader("lacuna.viz.report", "templates"),
        autoescape=jinja2.select_autoescape(["html"]),
    )
    env.globals["logo_src"] = _logo_data_uri()
    return env


def _safe_render(warnings: list[str], slot: str, fn, *args, **kwargs):
    """Run a renderer; on failure return an error-card dict instead of raising."""
    try:
        return {"ok": True, "value": fn(*args, **kwargs)}
    except RendererUnavailable as e:
        warnings.append(f"{slot}: {e}")
        return {"ok": False, "error": str(e)}
    except Exception as e:  # a renderer bug must not kill the report
        warnings.append(f"{slot}: unexpected renderer error: {e}")
        return {"ok": False, "error": f"unexpected renderer error: {e}"}


def _error_card(message: str) -> str:
    return f'<div class="degraded">Error: {html.escape(str(message))}</div>'


def _to_src(path: Path, reports_dir: Path, bundle: bool) -> str:
    """Where an ``<img>`` tag should point: a data URI when bundling,
    otherwise a path relative to ``reports_dir``."""
    if bundle:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    return os.path.relpath(path, reports_dir).replace(os.sep, "/")


def _static_figure(
    container,
    kind: str,
    semantic: str,
    *,
    warnings: list[str],
    slot: str,
    style: Style,
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
    rel_dir: str,
    filename: str,
    **kwargs,
) -> dict:
    """Render a static PNG (slices/surface/heatmap) via ``_safe_render``.

    Returns ``{"ok": True, "src": ...}`` (relative path or data URI) or
    ``{"ok": False, "error": ...}``.
    """
    out_path = image_root / rel_dir / filename
    result = _safe_render(
        warnings,
        slot,
        render,
        container,
        kind,
        style,
        output_path=out_path,
        semantic=semantic,
        **kwargs,
    )
    if not result["ok"]:
        return {"ok": False, "error": result["error"]}
    return {"ok": True, "src": _to_src(result["value"], reports_dir, bundle)}


def _img_html(fig: dict, alt: str) -> str:
    if fig["ok"]:
        return f'<img src="{html.escape(fig["src"])}" alt="{html.escape(alt)}">'
    return _error_card(fig["error"])


# report-asset name of the shared underlay. "_brain" distinguishes the
# skull-stripped template from the "mni_t1.nii.gz" that pre-skull-strip
# builds left in reports/assets/ — new configs reference the new name,
# so a stale skull-on copy can never be picked up again.
_MNI_T1_FILENAME = "mni_t1_brain.nii.gz"
_MNI_T1_STALE_FILENAME = "mni_t1.nii.gz"


@functools.lru_cache(maxsize=1)
def _mni_t1_source() -> Path | None:
    """Local path of THE MNI T1 template — the one brain every view uses.

    nilearn's wheel-bundled MNI152 template (offline; nilearn is a core
    report dependency) at 2 mm, skull-stripped with nilearn's matching
    whole-brain mask (``load_mni152_brain_mask`` — also offline, it is
    derived by thresholding the same bundled template) and saved once to
    ``~/.cache/lacuna/viz/mni152_t1_2mm_brain.nii.gz``. The raw template
    includes the skull, which niivue would render as-is; the static
    slices only ever LOOKED stripped because of nilearn's display
    processing. The same masked file backs the niivue underlay AND is
    passed as ``bg_img`` to the nilearn slice mosaics, so both views
    provably share one source. lacuna deliberately does not read a
    TemplateFlow cache here — that made the underlay machine-dependent.

    Returns None on failure — callers must degrade gracefully.
    """
    try:
        import nibabel as nib
        import numpy as np
        from nilearn.datasets import load_mni152_brain_mask, load_mni152_template

        cache_dir = (
            Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "lacuna" / "viz"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        dest = cache_dir / "mni152_t1_2mm_brain.nii.gz"
        if not dest.is_file():
            template = load_mni152_template(resolution=2)
            mask = load_mni152_brain_mask(resolution=2)  # same 2 mm grid
            data = np.asarray(template.dataobj, dtype="float32")
            data *= np.asarray(mask.dataobj) > 0
            nib.Nifti1Image(data, template.affine).to_filename(dest)
        return dest
    except Exception:
        return None


def _mni_underlay_ref(
    assets_dir: Path, bundle: bool, warnings: list[str], overwrite: bool = False
) -> str | None:
    """URL for the MNI T1 underlay volume, or None (with a warning).

    Reference mode: the template is copied into
    ``reports/assets/mni_t1_brain.nii.gz`` — unconditionally on every
    build (it is ~225 KB; skipping the copy when the file existed is
    exactly how pre-skull-strip trees kept serving a stale skull-on
    template forever). With ``overwrite`` a leftover ``mni_t1.nii.gz``
    from those old builds is deleted too (without overwrite it stays,
    because kept old pages still reference it). Bundle mode: base64
    data URI (computed once, reused by every panel — adds a few MB per
    page, acceptable for a self-contained file).
    """
    source = _mni_t1_source()
    if source is None:
        warnings.append(
            "MNI T1 template unavailable (nilearn's bundled MNI152 template could "
            "not be loaded) — niivue panels render without an anatomical underlay"
        )
        return None
    if bundle:
        encoded = base64.b64encode(source.read_bytes()).decode("ascii")
        return f"data:application/octet-stream;base64,{encoded}"
    assets_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, assets_dir / _MNI_T1_FILENAME)
    if overwrite:
        (assets_dir / _MNI_T1_STALE_FILENAME).unlink(missing_ok=True)
    return f"assets/{_MNI_T1_FILENAME}"


def _niivue_panel(
    container,
    semantic: str,
    *,
    warnings: list[str],
    slot: str,
    style: Style,
    source_file: Path,
    reports_dir: Path,
    bundle: bool,
    mni_ref: str | None = None,
    cal_min: float | None = None,
    cal_max: float | None = None,
) -> str:
    """Build a ``.nv-panel`` div with the niivue config as JSON.

    Uses a single-quoted HTML attribute so the JSON's own double quotes
    do not need escaping (only literal ``'`` in the JSON is escaped).
    ``mni_ref`` is the (shared) URL of the MNI T1 underlay, listed as
    the first volume so the map overlays real anatomy.
    """
    if bundle:
        encoded = base64.b64encode(Path(source_file).read_bytes()).decode("ascii")
        data_ref = f"data:application/octet-stream;base64,{encoded}"
    else:
        data_ref = os.path.relpath(source_file, reports_dir).replace(os.sep, "/")

    result = _safe_render(
        warnings,
        slot,
        render,
        container,
        "niivue",
        style,
        data_ref=data_ref,
        semantic=semantic,
        bg_ref=mni_ref,
        cal_min=cal_min,
        cal_max=cal_max,
    )
    if not result["ok"]:
        return _error_card(result["error"])
    return _nv_panel_div(result["value"])


def _nv_panel_div(config: dict) -> str:
    """Serialize a niivue config dict into its ``.nv-panel`` HTML div."""
    # niivue 0.45 sniffs the volume format from getFileExt(name || url) —
    # the NAME wins over the URL, and an extensionless name makes its
    # regex capture undefined and loadVolumes throw. So every volume name
    # needs the .nii.gz suffix in BOTH modes, not just for data URIs.
    for volume in config.get("volumes", []):
        name = volume.get("name") or "volume"
        if not name.endswith(".nii.gz"):
            volume["name"] = f"{name}.nii.gz"

    # Escape & before ' — escaping ' first would re-escape the literal
    # "&" inside "&#39;" into "&amp;#39;", corrupting the entity. Browsers
    # also decode legacy semicolon-less entities inside attribute values,
    # so any literal "&" in a URL must be escaped regardless.
    config_json = json.dumps(config).replace("&", "&amp;").replace("'", "&#39;")
    return (
        f"<div class=\"nv-panel\" data-nv-config='{config_json}'>"
        "<canvas></canvas>"
        '<p class="nv-fallback" hidden>Interactive view unavailable when opened directly '
        "from disk — serve the derivatives root (e.g. lacuna view &lt;derivatives root&gt;, "
        "or python -m http.server) or regenerate with --bundle.</p></div>"
    )


def _is_subject_pvalue_desc(desc: str | None) -> bool:
    """True for subject-level p-value maps (FNM descs "pmap"/"pfdrmap"/
    "pfdrthresholdmap", generic "pval..."), which store raw p and need
    the 1-p significance derivation. mrclusterstats "1mpvalue" maps are
    already 1-p and are excluded."""
    desc_lower = (desc or "").lower()
    if "1mp" in desc_lower:
        return False
    return any(token in desc_lower for token in ("pval", "pmap", "pfdr"))


def _derive_significance(container: VoxelMap, out_path: Path) -> VoxelMap:
    """Derive the significance display volume from a raw p-value map.

    ``sig = 1 - p`` where ``0 < p <= _PVALUE_ALPHA``, 0 elsewhere —
    significant voxels ramp toward 1 (bright under "magma"), everything
    non-significant is exactly 0 (transparent). Written to ``out_path``
    (the report renders THIS volume, never the raw p-map, in both the
    slices and the niivue panel).
    """
    import nibabel as nib
    import numpy as np

    p = np.asarray(container.data.dataobj, dtype="float32")
    sig = np.where((p > 0) & (p <= _PVALUE_ALPHA), 1.0 - p, 0.0).astype("float32")
    img = nib.Nifti1Image(sig, container.data.affine)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, out_path)
    return VoxelMap(
        name=f"{container.name}-sig",
        data=img,
        space=container.space,
        resolution=container.resolution,
    )


def _voxel_semantic(desc: str | None) -> str:
    """Colormap semantic for a voxel map based on its ``desc``/feature
    token. Significance maps (FNM writes descs "pmap"/"pfdrmap"/
    "pfdrthresholdmap"; mrclusterstats writes "1mpvalue") get the
    sequential "pvalue" semantic — checked first so a p-map never falls
    through to the diverging red/blue stat colors. Non-negative maps
    (disconnection percentages, overlap, TDI) get the sequential "load"
    semantic; everything else (t/Z-stats, effect sizes, ...) gets the
    diverging "stat" semantic."""
    desc_lower = (desc or "").lower()
    if any(token in desc_lower for token in ("pval", "pmap", "pfdr", "1mp")):
        return "pvalue"
    if any(token in desc_lower for token in ("disconnection", "tdi", "overlap", "pct")):
        return "load"
    return "stat"


def _load_voxel_map(path: Path, name: str, space: str) -> VoxelMap:
    import nibabel as nib

    img = nib.load(str(path))
    return VoxelMap(name=name, data=img, space=space, resolution=float(img.header.get_zooms()[0]))


#: The fixed axial levels of the lesion section's second view (MNI z, mm).
#: The default mosaic lets nilearn place its cuts on THIS subject's lesion,
#: which is the right answer for one page and the wrong one for a cohort:
#: no two subjects' figures show the same anatomy, so lesions cannot be
#: compared by eye across pages. These seven levels are the same for every
#: subject and span the whole brain -- z = -60 sits at the brainstem and
#: cerebellum, z = 60 at the high convexity, and the 20 mm spacing puts a
#: cut on z = 0 (the AC-PC plane) rather than straddling it.
STANDARD_Z_CUTS = [-60, -40, -20, 0, 20, 40, 60]


def _slice_toggle_html(lesion_fig: dict, standard_fig: dict, subject_name: str) -> str:
    """The two slice mosaics behind one toggle, lesion-centred first.

    The lesion-centred view answers "where is THIS lesion" and stays the
    default; the fixed view answers "how does it sit relative to every
    other subject's" and is one click away. Without JS the controls stay
    hidden and the default view renders as a plain figure, exactly as
    before this second view existed.
    """
    if not lesion_fig["ok"]:
        # nothing to toggle between: report the failure as the section did
        # before, and drop the standard view rather than show it alone
        # under a control that cannot switch back.
        return _img_html(lesion_fig, "lesion mask")
    views = [("lesion", lesion_fig, "lesion-centred slices")]
    if standard_fig["ok"]:
        views.append(("standard", standard_fig, "standard slices"))
    parts = ['<div class="slice-toggle">']
    if len(views) > 1:
        parts.append('<div class="slice-toggle-controls" hidden>')
        for i, (view, _fig, label) in enumerate(views):
            active = " is-active" if i == 0 else ""
            parts.append(
                f'<button type="button" class="slice-toggle-btn{active}" '
                f'data-view="{view}">{html.escape(label)}</button>'
            )
        parts.append("</div>")
    for i, (view, fig, label) in enumerate(views):
        hidden = "" if i == 0 else " hidden"
        alt = f"{subject_name} lesion mask, {label}"
        parts.append(
            f'<img src="{html.escape(fig["src"])}" alt="{html.escape(alt)}" '
            f'data-view="{view}"{hidden}>'
        )
    parts.append("</div>")
    return "".join(parts)


def _lesion_section(
    subject_name: str,
    lesion_mask: Path,
    style: Style,
    warnings: list[str],
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
    mni_ref: str | None,
    bg_img: Path | None,
    root: Path,
) -> tuple[dict, str | None]:
    from lacuna.io.bids import _parse_bids_filename

    slot = f"{subject_name}: lesion"
    entities = _parse_bids_filename(lesion_mask.name)
    load_result = _safe_render(
        warnings,
        f"{slot} load",
        _load_voxel_map,
        lesion_mask,
        "lesion",
        entities.get("space", "unknown"),
    )
    if not load_result["ok"]:
        return {"heading": "Lesion", "body_html": _error_card(load_result["error"])}, None
    container = load_result["value"]

    fig = _static_figure(
        container,
        "slices",
        "lesion",
        warnings=warnings,
        slot=f"{slot} slices",
        style=style,
        image_root=image_root,
        reports_dir=reports_dir,
        bundle=bundle,
        rel_dir=subject_name,
        filename="lesion.png",
        bg_img=bg_img,
    )
    standard_fig = _static_figure(
        container,
        "slices",
        "lesion",
        warnings=warnings,
        slot=f"{slot} standard slices",
        style=style,
        image_root=image_root,
        reports_dir=reports_dir,
        bundle=bundle,
        rel_dir=subject_name,
        filename="lesion_standard.png",
        bg_img=bg_img,
        cut_coords=STANDARD_Z_CUTS,
    )
    body = _slice_toggle_html(fig, standard_fig, subject_name)

    # niivue needs a URL servable from reports_dir (e.g. by `lacuna view`,
    # rooted at the derivatives dir/report root). A mask discovered under
    # `root` already lives there and gets a plain relative reference; one
    # recovered from --bids-dir can be anywhere on disk, so in reference
    # mode it is copied into reports/assets/<subject>/ first — same
    # directory `image_root` already points at for this subject's static
    # figures. Bundle mode reads the bytes directly regardless of
    # location, so no copy is needed there.
    niivue_source = lesion_mask
    if not bundle:
        try:
            under_root = lesion_mask.resolve().is_relative_to(root.resolve())
        except (OSError, ValueError):
            under_root = False
        if not under_root:
            dest = image_root / subject_name / "lesion_mask.nii.gz"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(lesion_mask, dest)
            niivue_source = dest

    body += _niivue_panel(
        container,
        "lesion",
        warnings=warnings,
        slot=f"{slot} niivue",
        style=style,
        source_file=niivue_source,
        reports_dir=reports_dir,
        bundle=bundle,
        mni_ref=mni_ref,
    )
    thumb = fig["src"] if fig["ok"] else None
    return {"heading": "Lesion", "body_html": body}, thumb


def _read_tsv(path: Path):
    import pandas as pd

    return pd.read_csv(path, sep="\t")


def _load_parcel_data(path: Path, name: str, token: str) -> ParcelData:
    import pandas as pd

    df = pd.read_csv(path, sep="\t")
    missing = [col for col in ("element", "value") if col not in df.columns]
    if missing:
        found = ", ".join(df.columns)
        raise ValueError(
            f"{path.name} has no {missing[0]!r} column (found: {found}). "
            "This file was written by an older lacuna; re-run the analysis "
            "(e.g. 'lacuna run ntp') to regenerate it."
        )
    data = dict(zip(df["element"], df["value"], strict=True))
    return ParcelData(name=name, data=data, parcel_names=[token], aggregation_method="percent")


def _load_connectivity_matrix(path: Path, name: str):
    """Load an SNM ``*_connmatrix.tsv`` into a ``ConnectivityMatrix``.

    The TSV is exactly what ``export_connectivity_matrix`` writes: region
    labels as both the index column and the header row. Region labels
    prefer the JSON sidecar's ``RegionLabels`` (authoritative order),
    falling back to the TSV header.
    """
    import pandas as pd

    from lacuna.core.data_types import ConnectivityMatrix

    df = pd.read_csv(path, sep="\t", index_col=0)
    matrix = df.to_numpy(dtype=float)
    labels = [str(c) for c in df.columns]

    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        try:
            meta = json.loads(sidecar.read_text())
        except (json.JSONDecodeError, OSError):
            meta = {}
        region_labels = meta.get("RegionLabels")
        if isinstance(region_labels, list) and len(region_labels) == matrix.shape[0]:
            labels = [str(label) for label in region_labels]

    return ConnectivityMatrix(
        name=name, matrix=matrix, region_labels=labels, matrix_type="structural"
    )


def _connectivity_matrix_section(
    subject_name: str,
    info,
    style: Style,
    warnings: list[str],
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
) -> dict:
    """Section for one per-subject connectivity-matrix TSV.

    Renders the heatmap (SNM matrices are non-negative, so the
    sequential "load" semantic), folded into a collapsed ``<details>``
    like the ROI tables.
    """
    desc = info.desc or "connectivity"
    heading = f"{desc} ({info.atlas})"
    slot = f"{subject_name}: {info.analysis}-{desc}-{info.atlas}"
    semantic = "load" if info.analysis == "snm" else "stat"

    load_result = _safe_render(warnings, f"{slot} load", _load_connectivity_matrix, info.path, desc)
    if not load_result["ok"]:
        return {"heading": heading, "body_html": _error_card(load_result["error"])}
    container = load_result["value"]

    base = f"{info.analysis}-{desc}-{info.atlas}"
    fig = _static_figure(
        container,
        "heatmap",
        semantic,
        warnings=warnings,
        slot=f"{slot} heatmap",
        style=style,
        image_root=image_root,
        reports_dir=reports_dir,
        bundle=bundle,
        rel_dir=subject_name,
        filename=f"{base}_heatmap.png",
    )
    inner = _img_html(fig, heading)

    if not bundle:
        href = os.path.relpath(info.path, reports_dir).replace(os.sep, "/")
        inner += (
            f'<p class="table-note">full matrix in <a href="{html.escape(href)}">the TSV</a></p>'
        )

    # collapsed by default, exactly like the ROI table folds: matrices
    # are reference material, not the page's headline figures
    n_regions = container.matrix.shape[0]
    summary = f"{desc} matrix — {info.atlas} ({n_regions}×{n_regions})"
    body = (
        '<details class="roi-fold">'
        f"<summary>{html.escape(summary)}</summary>"
        f"{inner}</details>"
    )
    return {"heading": heading, "body_html": body}


# .tck files above this size are not offered as interactive panels — the
# browser would have to download and parse the whole file before anything
# draws, which reads as a hung page
_TCK_MAX_BYTES = 80 * 1024 * 1024


def _tractogram_section(
    subject_name: str,
    info,
    style: Style,
    warnings: list[str],
    reports_dir: Path,
    bundle: bool,
    mni_ref: str | None,
) -> dict:
    """Interactive niivue panel for one per-subject ``.tck`` tractogram.

    The panel loads the MNI T1 underlay as a volume and the tractogram as
    a niivue mesh (the vendored 0.45 bundle ships a TCK mesh loader).
    Bundle mode skips the panel with a note — embedding tens of MB of
    streamlines as base64 would explode the single-file report. Files
    over ``_TCK_MAX_BYTES`` also degrade to a note.
    """
    from lacuna.core.data_types import Tractogram

    desc = info.desc or "tractogram"
    heading = desc
    slot = f"{subject_name}: {info.analysis}-{desc}"

    if bundle:
        return {
            "heading": heading,
            "body_html": (
                '<p class="map-note">tractogram panels are reference-mode only — '
                "embedding .tck data in a bundle is impractical; rebuild without "
                "--bundle and serve with lacuna view</p>"
            ),
        }

    size_bytes = info.path.stat().st_size
    if size_bytes > _TCK_MAX_BYTES:
        size_mb = size_bytes / (1024 * 1024)
        return {
            "heading": heading,
            "body_html": (
                f'<p class="map-note">tractogram too large for interactive display '
                f"({size_mb:.0f} MB)</p>"
            ),
        }

    container = Tractogram(name=f"{info.analysis}-{desc}", tractogram_path=info.path)
    data_ref = os.path.relpath(info.path, reports_dir).replace(os.sep, "/")
    result = _safe_render(
        warnings,
        f"{slot} niivue",
        render,
        container,
        "niivue",
        style,
        data_ref=data_ref,
        bg_ref=mni_ref,
    )
    if not result["ok"]:
        return {"heading": heading, "body_html": _error_card(result["error"])}
    return {"heading": heading, "body_html": _nv_panel_div(result["value"])}


def _feature_section(
    subject_name: str,
    feature,
    style: Style,
    warnings: list[str],
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
    mni_ref: str | None,
    bg_img: Path | None,
    desc_qualifier: str | None = None,
) -> tuple[dict, str | None]:
    path, entities = feature.files[subject_name][0]
    # the analysis name lives in the parent <h2>; the section heading is
    # the measure (feature.token), qualified by the element space it is
    # defined on. Several measures share one atlas / reference-map set
    # (fd writes damagepct AND damagebin per atlas; ntp writes one row
    # per lens per set), so both parts are needed or sibling sections
    # would read as identical, unlabeled headers — e.g.
    # "gsp1000 — functional", "schaefer2018parcels400networks17 — damagepct".
    heading = feature.token
    if feature.atlas and feature.atlas != feature.token:
        heading = f"{feature.atlas} — {feature.token}"
    if desc_qualifier:
        heading = f"{heading} ({desc_qualifier})"
    slot = f"{subject_name}: {feature.analysis}-{_feature_id(feature)}"
    thumb: str | None = None

    if feature.kind == "voxel":
        load_result = _safe_render(
            warnings,
            f"{slot} load",
            _load_voxel_map,
            path,
            f"{feature.analysis}-{feature.token}",
            entities.get("space", "unknown"),
        )
        if not load_result["ok"]:
            return {"heading": heading, "body_html": _error_card(load_result["error"])}, None
        container = load_result["value"]
        semantic = _voxel_semantic(feature.desc)

        caption = None
        source_file = path
        cal_overrides: dict = {}
        if semantic == "pvalue" and _is_subject_pvalue_desc(feature.desc):
            # raw p-maps are unreadable directly (significant = near-0 =
            # dark, non-significant values paint a veil). Derive the
            # significance view: sig = 1-p where p <= alpha, else 0 —
            # BOTH the slices and the niivue panel render the derived
            # volume.
            sig_path = image_root / subject_name / f"{feature.token}_sig.nii.gz"
            sig_result = _safe_render(
                warnings, f"{slot} significance", _derive_significance, container, sig_path
            )
            if not sig_result["ok"]:
                return {"heading": heading, "body_html": _error_card(sig_result["error"])}, None
            container = sig_result["value"]
            source_file = sig_path
            caption = f"significance (1−p), thresholded at p ≤ {_PVALUE_ALPHA:g}"
            # the color ramp spans the significant range only
            cal_overrides = {"cal_min": 1.0 - _PVALUE_ALPHA, "cal_max": 1.0}

        fig = _static_figure(
            container,
            "slices",
            semantic,
            warnings=warnings,
            slot=f"{slot} slices",
            style=style,
            image_root=image_root,
            reports_dir=reports_dir,
            bundle=bundle,
            rel_dir=subject_name,
            filename=f"{feature.token}.png",
            bg_img=bg_img,
        )
        body = ""
        if caption:
            body += f'<p class="map-note">{html.escape(caption)}</p>'
        body += _img_html(fig, f"{feature.analysis} / {heading}")
        body += _niivue_panel(
            container,
            semantic,
            warnings=warnings,
            slot=f"{slot} niivue",
            style=style,
            source_file=source_file,
            reports_dir=reports_dir,
            bundle=bundle,
            mni_ref=mni_ref,
            **cal_overrides,
        )
        thumb = fig["src"] if fig["ok"] else None
    else:  # parcel: full table, folded into a collapsed <details>
        # NOTE on the ntp functional lens's extra t/sd columns: _load_parcel_data
        # only reads element/value (like every other parcel feature), so those
        # columns never reach this table. They are not lost — the "full data in
        # the TSV" link below points at the raw file, which has them — but they
        # are deliberately not rendered as extra table columns here: the
        # generic ParcelData "table" mark is element/value only, and every
        # other feature kind's per-subject table has that shape, so keeping
        # ntp consistent was judged more valuable than one-off richness.
        load_result = _safe_render(
            warnings,
            f"{slot} load",
            _load_parcel_data,
            path,
            f"{feature.analysis}-{_feature_id(feature)}",
            feature.atlas or feature.token,
        )
        if not load_result["ok"]:
            return {"heading": heading, "body_html": _error_card(load_result["error"])}, None
        container = load_result["value"]

        # any profile pipeline's parcel feature gets a radar figure
        # above the folded table; the radar also serves as the section
        # thumbnail on the index. Axis grouping/coloring follows the
        # pipeline's registered axis_strategy (nt-system for ntp,
        # alphabetical for tf's gene sets) -- the registry names the
        # strategy, render_profile_radar resolves it.
        radar_html = ""
        if is_profiling(feature.analysis):
            from lacuna.reference.pipelines import get_pipeline
            from lacuna.viz.ntatlas import render_profile_radar

            radar_path = (
                image_root / subject_name / f"{feature.analysis}_{_feature_id(feature)}_radar.png"
            )
            radar_result = _safe_render(
                warnings,
                f"{slot} radar",
                render_profile_radar,
                container.data,
                title=f"{heading} profile",
                output_path=radar_path,
                strategy=get_pipeline(feature.analysis).axis_strategy,
            )
            if radar_result["ok"]:
                fig = {"ok": True, "src": _to_src(radar_result["value"], reports_dir, bundle)}
                radar_html = _img_html(fig, f"{feature.analysis} / {heading} radar")
                thumb = fig["src"]

        # any profile pipeline's values are signed beta/t-like profiles
        # (can be negative), so they get the diverging "stat" semantic like
        # SNM's non-load parcel features; every other analysis's parcel
        # table is magnitude/percentage-like ("load").
        table_semantic = "stat" if is_profiling(feature.analysis) else "load"
        # a profile's rows are reference-map targets, not atlas
        # regions, and it reads top-coupled to bottom-coupled: rank by
        # signed value so a strong negative sits at the bottom, not the
        # top.
        table_kwargs = (
            {"label_header": "target", "rank": "value"} if is_profiling(feature.analysis) else {}
        )
        table_result = _safe_render(
            warnings,
            f"{slot} table",
            render,
            container,
            "table",
            style,
            semantic=table_semantic,
            **table_kwargs,
        )
        if not table_result["ok"]:
            body = radar_html + _error_card(table_result["error"])
        else:
            total = len(container.data)
            summary = f"{heading} — {total} elements"
            note = ""
            if not bundle:
                href = os.path.relpath(path, reports_dir).replace(os.sep, "/")
                note = (
                    f'<p class="table-note">full data in '
                    f'<a href="{html.escape(href)}">the TSV</a></p>'
                )
            body = radar_html + (
                '<details class="roi-fold">'
                f"<summary>{html.escape(summary)}</summary>"
                f'<div class="parcel-table-wrap">{table_result["value"]}</div>'
                f"{note}</details>"
            )

    return {"heading": heading, "body_html": body}, thumb


def _ntp_recorded_refset_dirs(subject_name: str, parcel_features) -> set[str]:
    """Every ``refset_dir`` the sidecars name, readable or not -- for error text."""
    found: set[str] = set()
    for feature in parcel_features:
        if subject_name not in feature.files:
            continue
        path, _entities = feature.files[subject_name][0]
        sidecar = Path(str(path)[: -len(".tsv")] + ".json")
        if not sidecar.exists():
            continue
        try:
            recorded = json.loads(sidecar.read_text()).get("Metadata", {}).get("refset_dir")
        except Exception:
            continue
        if recorded:
            found.add(str(recorded))
    return found


def _ntp_atlas_dir_from_sidecars(subject_name: str, parcel_features) -> Path | None:
    """The atlas location recorded in any ntp sidecar's ``refset_dir``."""
    for feature in parcel_features:
        if subject_name not in feature.files:
            continue
        path, _entities = feature.files[subject_name][0]
        sidecar = Path(str(path)[: -len(".tsv")] + ".json")
        if sidecar.exists():
            try:
                recorded = json.loads(sidecar.read_text()).get("Metadata", {}).get("refset_dir")
            except Exception:
                recorded = None
            if recorded and (Path(recorded) / "provenance.json").exists():
                return Path(recorded)
    return None


# facet headings say what the reader is literally looking at, per lens.
# "functional"/"structural" are domain-neutral and shared verbatim by any
# profile pipeline. "focal" names the target family literally, and that
# family differs by pipeline (ntp's raw NT maps vs. tf's gene-set
# expression maps), so its wording comes from the registry's per-pipeline
# map_noun rather than being hardcoded -- ntp keeps its exact existing
# text ("neurotransmitter maps") since that is also its map_noun.
_FACET_HEADINGS = {
    "functional": "lesion mask on functional network maps",
    "structural": "lesion mask on structural network maps",
}


def _facet_heading(lens: str, analysis: str) -> str:
    """Caption for one lens's lesion facet section, in that pipeline's own
    vocabulary for "focal" (see ``_FACET_HEADINGS`` above)."""
    if lens == "focal":
        from lacuna.reference.pipelines import get_pipeline

        return f"lesion mask on raw {get_pipeline(analysis).map_noun}"
    return _FACET_HEADINGS[lens]


def _ntp_lesion_facet_sections(
    subject_name: str,
    parcel_features,
    lesion_mask,
    warnings: list[str],
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
) -> dict[tuple[str | None, str], dict]:
    """One lens-specific lesion facet section per (source, lens), rendered once.

    Each lens's profile group also shows the lesion outlined on the
    maps THAT lens reads: the raw NT maps for focal, the functional
    network maps for functional, the structural network maps for
    structural (one shared facet even when the structural lens
    contributes both aggregates). Missing map families (network maps not
    built) skip silently -- the facet is context, not data. Each
    reference-map source (pet, mrna) draws from its own set directory.
    """
    if not parcel_features:
        return {}
    by_source: dict[str | None, list] = {}
    for feature in parcel_features:
        by_source.setdefault(feature.source, []).append(feature)
    if lesion_mask is not None and len(by_source) > 1:
        sections: dict[tuple[str | None, str], dict] = {}
        for group in by_source.values():
            sections.update(
                _ntp_lesion_facet_sections(
                    subject_name,
                    group,
                    lesion_mask,
                    warnings,
                    image_root,
                    reports_dir,
                    bundle,
                )
            )
        return sections
    # These three exits used to be silent. A missing MAP FAMILY is fine to skip
    # quietly -- the facet is context, not data -- but "no lesion mask" and "no
    # atlas" mean the reader gets a page with no facets at all and nothing
    # anywhere saying why. Name the reason.
    if lesion_mask is None:
        warnings.append(
            f"{subject_name}: no lesion mask in the derivatives, so the lesion-overlap "
            "facets are omitted. They need the mask 'lacuna run' copies next to the "
            "profiles; a run with --no-lesion-copy has none."
        )
        return {}
    atlas_dir = _ntp_atlas_dir_from_sidecars(subject_name, parcel_features)
    if atlas_dir is None:
        recorded = _ntp_recorded_refset_dirs(subject_name, parcel_features)
        if recorded:
            warnings.append(
                f"{subject_name}: the reference set recorded in the profile sidecars "
                f"is not readable, so the lesion-overlap facets are omitted. Tried: "
                f"{', '.join(sorted(recorded))} (each must contain provenance.json). "
                "Re-run 'lacuna run' if the atlas has moved."
            )
        else:
            warnings.append(
                f"{subject_name}: no 'refset_dir' recorded in the profile sidecars, so "
                "the lesion-overlap facets are omitted -- the report cannot tell which "
                "reference set to draw. Re-run 'lacuna run' to write sidecars that carry it."
            )
        return {}

    from lacuna.viz.ntatlas import LENS_MAP_TEMPLATES, render_lesion_overlap_facet

    analysis = parcel_features[0].analysis
    source = parcel_features[0].source
    prefix = f"{source}_" if source else ""
    sections: dict[tuple[str | None, str], dict] = {}
    for lens in dict.fromkeys(f.token for f in parcel_features if f.token in LENS_MAP_TEMPLATES):
        heading = _facet_heading(lens, analysis)
        slot = f"{subject_name}: ntp {prefix}{lens} lesion facet"
        out_path = image_root / subject_name / f"{analysis}_{prefix}{lens}_lesion_facet.png"
        result = _safe_render(
            warnings,
            slot,
            render_lesion_overlap_facet,
            atlas_dir,
            lesion_mask,
            output_path=out_path,
            lens=lens,
            n_slices=5,
        )
        if not result["ok"]:
            if "missing from" not in str(result["error"]):
                sections[(source, lens)] = {
                    "heading": "",
                    "body_html": _facet_fold(heading, _error_card(result["error"])),
                }
            continue
        sections[(source, lens)] = {
            "heading": "",
            "body_html": _facet_fold(
                heading,
                _facet_stack_html(
                    result["value"], f"{subject_name} lesion on {lens} maps", reports_dir, bundle
                ),
            ),
        }
    return sections


def _facet_fold(heading: str, inner_html: str) -> str:
    """The facet, folded away behind its own caption.

    A lens's facet is a 20-plus-panel figure and the reader's SECOND
    question (the profile above it is the first), so it opens on
    demand rather than pushing the next lens off the screen. Closed by
    default; the slice slider inside works unchanged once opened.
    """
    return (
        '<details class="facet-fold">'
        f"<summary>{html.escape(heading)}</summary>"
        f"{inner_html}</details>"
    )


def _facet_stack_html(stack, alt: str, reports_dir: Path, bundle: bool) -> str:
    """A slice-choosable facet: one <img> per rendered z-slice (only the
    default visible) plus a slider report.js unhides when there is more
    than one slice. Degrades to the static default image without JS."""
    parts = ['<div class="facet-stack">']
    for i, (path, z_mm) in enumerate(zip(stack.paths, stack.z_mm, strict=True)):
        fig = {"ok": True, "src": _to_src(path, reports_dir, bundle)}
        hidden = "" if i == stack.default_index else " hidden"
        parts.append(
            f'<img src="{html.escape(fig["src"])}" alt="{html.escape(alt)}" '
            f'data-zmm="{z_mm:g}"{hidden}/>'
        )
    if len(stack.paths) > 1:
        default_z = stack.z_mm[stack.default_index]
        parts.append(
            '<div class="facet-controls" hidden>'
            "<label><span>axial slice</span>"
            f'<input type="range" class="facet-slider" min="0" '
            f'max="{len(stack.paths) - 1}" step="1" value="{stack.default_index}"/>'
            "</label>"
            f'<span class="facet-zlabel">z = {default_z:g} mm</span>'
            "</div>"
        )
    parts.append("</div>")
    return "".join(parts)


# display names of the bundled ntatlas reference-map sources
_SOURCE_LABELS = {"pet": "PET", "mrna": "mRNA"}


def _ntp_desc_variants(parcel_features) -> dict[str, set]:
    """Distinct desc entities per lens token; a lens with more than one
    (structural under --structural-score both) gets desc-qualified
    headings and legend labels."""
    variants: dict[str, set] = {}
    for feature in parcel_features:
        variants.setdefault(feature.token, set()).add(feature.desc)
    return variants


def _ntp_analysis_groups(
    subject_name: str,
    parcel_features,
    parcel_sections: list[dict],
    lesion_mask,
    warnings: list[str],
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
) -> list[dict]:
    """ntp gets one <h2> group per lens variant (profile + that lens's
    folded lesion facet) instead of a single 'ntp' umbrella group. With
    several reference-map sources (run ntp --source both) each heading
    names its source."""
    facets = _ntp_lesion_facet_sections(
        subject_name, parcel_features, lesion_mask, warnings, image_root, reports_dir, bundle
    )
    several_sources = len({f.source for f in parcel_features}) > 1

    groups: list[dict] = []
    for feature, section in zip(parcel_features, parcel_sections, strict=True):
        # the section heading (already desc-qualified where needed) becomes
        # the group <h2>; the section itself needs no repeated <h3>
        heading = section.get("heading") or feature.token
        source = feature.source
        if several_sources and source:
            heading = f"{_SOURCE_LABELS.get(source, source)} — {heading}"
        group_sections = [dict(section, heading="")]
        facet = facets.get((source, feature.token))
        if facet is not None:
            group_sections.append(facet)
        groups.append({"heading": heading, "sections": group_sections})

    return groups


def _existing_subject_pages(reports_dir: Path) -> list[tuple[str, str]]:
    """Subject report pages already sitting in ``reports_dir`` from a
    previous run — ``[(subject_id, page_filename), ...]``. Used so a
    filtered/partial rebuild doesn't drop subjects it didn't touch this
    time from the index."""
    found = []
    for page in sorted(reports_dir.glob("sub-*_report*.html")):
        name = page.name
        if name.endswith("_report.bundle.html"):
            subject_id = name[: -len("_report.bundle.html")]
        elif name.endswith("_report.html"):
            subject_id = name[: -len("_report.html")]
        else:
            continue
        found.append((subject_id, name))
    return found


def _existing_thumbnail(assets_dir: Path, reports_dir: Path, subject_name: str) -> str | None:
    """Recover a thumbnail for a subject whose page was skipped on an
    incremental rebuild (``overwrite=False``) from previously rendered
    PNGs under ``reports/assets/<subject>/`` — prefers ``lesion.png``,
    else the first PNG in sorted order. Returns None if nothing was
    rendered for this subject before (e.g. bundle mode, which never
    keeps PNGs on disk)."""
    subject_dir = assets_dir / subject_name
    if not subject_dir.is_dir():
        return None
    lesion = subject_dir / "lesion.png"
    if lesion.is_file():
        return os.path.relpath(lesion, reports_dir).replace(os.sep, "/")
    pngs = sorted(subject_dir.glob("*.png"))
    if not pngs:
        return None
    return os.path.relpath(pngs[0], reports_dir).replace(os.sep, "/")


def _bundle_assets() -> dict[str, str]:
    return {
        "inline_css": (_ASSETS / "report.css").read_text(),
        "inline_niivue_js": (_ASSETS / "niivue.umd.js").read_text(),
        "inline_report_js": (_ASSETS / "report.js").read_text(),
    }


@dataclass
class _SubjectPage:
    """One rendered subject page, returned by :func:`_render_subject_page`."""

    subject: str
    page_name: str
    page_path: Path
    thumb: str | None
    warnings: list[str]
    rendered: bool


def _resolve_nprocs(nprocs: int, n_items: int) -> int:
    """Worker count for the subject loop: -1 means all CPUs, capped at the
    number of subjects (and at 1 when there is nothing to parallelize)."""
    import os

    if not nprocs or nprocs == 1 or n_items <= 1:
        return 1
    available = os.cpu_count() or 1
    requested = available if nprocs < 0 else nprocs
    return max(1, min(requested, available, n_items))


def _render_subject_page(
    subject_name: str,
    subj,
    *,
    style: Style,
    image_root: Path,
    reports_dir: Path,
    assets_dir: Path,
    bundle: bool,
    overwrite: bool,
    suffix: str,
    mni_ref: str | None,
    mni_bg: Path | None,
    root: Path,
    bundle_ctx: dict,
) -> _SubjectPage:
    """Render one subject's page and write it; pure w.r.t. other subjects.

    Extracted from :func:`build_reports`' loop so a cohort report can render
    subjects in parallel: every subject writes its own page and its own
    ``image_root/<subject>/`` assets, and returns what the caller needs to
    assemble the index (page name, thumbnail, warnings).
    """
    warnings: list[str] = []
    env = _env()
    page_name = f"{subject_name}_report{suffix}"
    page_path = reports_dir / page_name
    if page_path.exists() and not overwrite:
        warnings.append(
            f"{subject_name}: {page_name} already exists, skipped (--overwrite to rebuild)"
        )
        thumb = None if bundle else _existing_thumbnail(assets_dir, reports_dir, subject_name)
        return _SubjectPage(subject_name, page_name, page_path, thumb, warnings, False)

    sections: list[dict] = []
    thumb: str | None = None

    if subj.lesion_mask is not None:
        section, sec_thumb = _lesion_section(
            subject_name,
            subj.lesion_mask,
            style,
            warnings,
            image_root,
            reports_dir,
            bundle,
            mni_ref,
            mni_bg,
            root,
        )
        sections.append(section)
        thumb = thumb or sec_thumb

    # one <h2> group per analysis (canonical fd, fnm, snm, afnm
    # order; unknown analyses appended alphabetically). Section
    # order within an analysis: voxel-map (volume) sections,
    # then tractogram panels, then connectivity-matrix heatmaps
    # (tabular-ish), then parcel tables.
    by_analysis: dict[str, list] = {}
    for feature in subj.features:
        by_analysis.setdefault(feature.analysis, []).append(feature)
    matrices_by: dict[str, list] = {}
    for matrix_info in subj.connectivity_matrices:
        matrices_by.setdefault(matrix_info.analysis, []).append(matrix_info)
    tracts_by: dict[str, list] = {}
    for tract_info in subj.tractograms:
        tracts_by.setdefault(tract_info.analysis, []).append(tract_info)

    analysis_names = sorted(
        set(by_analysis) | set(matrices_by) | set(tracts_by), key=_analysis_sort_key
    )
    analysis_groups: list[dict] = []
    for analysis in analysis_names:
        features = sorted(by_analysis.get(analysis, []), key=_feature_sort_key)
        voxel_features = [f for f in features if f.kind == "voxel"]
        parcel_features = [f for f in features if f.kind != "voxel"]

        feature_sections: list[dict] = []
        for feature in voxel_features:
            section, sec_thumb = _feature_section(
                subject_name,
                feature,
                style,
                warnings,
                image_root,
                reports_dir,
                bundle,
                mni_ref,
                mni_bg,
            )
            feature_sections.append(section)
            thumb = thumb or sec_thumb
        for tract_info in sorted(tracts_by.get(analysis, []), key=lambda t: t.path.name):
            feature_sections.append(
                _tractogram_section(
                    subject_name,
                    tract_info,
                    style,
                    warnings,
                    reports_dir,
                    bundle,
                    mni_ref,
                )
            )
        for matrix_info in sorted(
            matrices_by.get(analysis, []), key=lambda m: (m.atlas, m.desc or "")
        ):
            feature_sections.append(
                _connectivity_matrix_section(
                    subject_name,
                    matrix_info,
                    style,
                    warnings,
                    image_root,
                    reports_dir,
                    bundle,
                )
            )
        # desc-variant grouping (a lens with several desc variants, e.g.
        # ntp's --structural-score both, gets desc-qualified headings) is
        # a property of the shared profile shape (lens + desc), not
        # of neurotransmitters specifically.
        variants = _ntp_desc_variants(parcel_features) if is_profiling(analysis) else {}
        parcel_sections: list[dict] = []
        for feature in parcel_features:
            qualifier = (
                feature.desc if feature.desc and len(variants.get(feature.token, ())) > 1 else None
            )
            section, sec_thumb = _feature_section(
                subject_name,
                feature,
                style,
                warnings,
                image_root,
                reports_dir,
                bundle,
                mni_ref,
                mni_bg,
                desc_qualifier=qualifier,
            )
            parcel_sections.append(section)
            thumb = thumb or sec_thumb
        if is_profiling(analysis):
            # a profile pipeline renders as one <h2> group per lens
            # variant (profile + folded facet) -- the three-lens shape
            # is shared by every registered profile pipeline, not just
            # ntp; any non-parcel sections (none today) keep the plain
            # umbrella group.
            if feature_sections:
                analysis_groups.append({"heading": analysis, "sections": feature_sections})
            analysis_groups.extend(
                _ntp_analysis_groups(
                    subject_name,
                    parcel_features,
                    parcel_sections,
                    getattr(subj, "lesion_mask", None),
                    warnings,
                    image_root,
                    reports_dir,
                    bundle,
                )
            )
        else:
            feature_sections.extend(parcel_sections)
            analysis_groups.append({"heading": analysis, "sections": feature_sections})

    page_html = env.get_template("subject.html").render(
        subject=subject_name,
        sections=sections,
        analysis_groups=analysis_groups,
        theme=style.theme,
        bundle=bundle,
        include_scripts=True,
        force_inline_css=False,
        **bundle_ctx,
    )
    page_path.write_text(page_html)
    return _SubjectPage(subject_name, page_name, page_path, thumb, warnings, True)


def build_reports(
    root: str | Path,
    *,
    output_dir: str | Path | None = None,
    bundle: bool = False,
    style: Style | None = None,
    subjects: list[str] | None = None,
    overwrite: bool = False,
    bids_dir: str | Path | None = None,
    nprocs: int = 1,
) -> ReportResult:
    """Build subject, index, and statistics group HTML reports.

    Parameters
    ----------
    root:
        A lacuna derivatives directory (``sub-*/`` outputs and/or
        statistics scaffolds).
    output_dir:
        Where to write reports; defaults to ``<root>/reports``.
    bundle:
        If True, emit self-contained ``*_report.bundle.html`` pages with
        every asset (CSS, JS, niivue volumes) inlined as data URIs —
        shareable as a single file, no ``assets/`` directory needed.
    style:
        Rendering conventions (theme, colormaps, ...); defaults to
        ``Style()``.
    subjects:
        If given, only build pages for these subject IDs (e.g.
        ``["sub-01"]``); others are skipped entirely.
    overwrite:
        If False (default), an existing page is left untouched (with a
        warning); if True, it is rebuilt.
    bids_dir:
        Optional root of the original BIDS dataset, used to recover lesion
        masks for subjects whose derivatives lack a copy. See
        :func:`lacuna.viz.report.discovery.discover_report_inputs`.
    """
    root = Path(root)
    style = style or Style()
    inputs: ReportInputs = discover_report_inputs(root, bids_dir=bids_dir)

    reports_dir = Path(output_dir) if output_dir else root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = reports_dir / "assets"

    warnings: list[str] = []
    pages: list[Path] = []
    env = _env()

    bundle_ctx = _bundle_assets() if bundle else {}
    # index.html is never a bundle deliverable itself, but it should
    # render correctly regardless of whether assets/ was populated this
    # run, so it always carries its own (small) inline stylesheet.
    index_css = bundle_ctx.get("inline_css") or (_ASSETS / "report.css").read_text()

    if not bundle:
        assets_dir.mkdir(parents=True, exist_ok=True)
        for asset_name in ("report.css", "report.js", "niivue.umd.js"):
            shutil.copyfile(_ASSETS / asset_name, assets_dir / asset_name)

    subject_filter = set(subjects) if subjects else None
    suffix = ".bundle.html" if bundle else ".html"
    thumbnails: dict[str, str | None] = {}
    subject_pages: dict[str, str] = {}
    group_page_names: list[str] = []

    # ONE brain everywhere: the same cached nilearn MNI152 T1 backs every
    # niivue panel (copied into assets/ in reference mode; a reused data
    # URI in bundle mode) AND every nilearn slice mosaic (as bg_img).
    # None (with a warning) degrades panels to overlay-only and slices
    # to nilearn's own default background.
    mni_ref = _mni_underlay_ref(assets_dir, bundle, warnings, overwrite=overwrite)
    mni_bg = _mni_t1_source()

    # In bundle mode, static figures are rendered into a scratch directory
    # and immediately re-encoded as data URIs — no leftover PNGs land next
    # to a "self-contained" report. In reference mode they are rendered
    # straight into reports/assets/ and kept.
    with tempfile.TemporaryDirectory(prefix="lacuna-report-") as scratch:
        image_root = Path(scratch) if bundle else assets_dir

        selected = [
            (name, subj)
            for name, subj in sorted(inputs.subjects.items())
            if not subject_filter or name in subject_filter
        ]
        subject_iter = progress_bar(
            selected,
            desc="report: subject pages",
            unit="page",
            total=len(selected),
        )
        render_kwargs = {
            "style": style,
            "image_root": image_root,
            "reports_dir": reports_dir,
            "assets_dir": assets_dir,
            "bundle": bundle,
            "overwrite": overwrite,
            "suffix": suffix,
            "mni_ref": mni_ref,
            "mni_bg": mni_bg,
            "root": root,
            "bundle_ctx": bundle_ctx,
        }
        workers = _resolve_nprocs(nprocs, len(selected))
        if workers > 1:
            # Subject pages are independent (own HTML, own image subdir), so
            # they render in worker processes. Processes, not threads: the
            # matplotlib Agg backend is not thread-safe. Results are collected
            # in submission order, so the index stays deterministic.
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(_render_subject_page, name, subj, **render_kwargs)
                    for name, subj in selected
                ]
                results = [
                    f.result()
                    for f in progress_bar(
                        futures,
                        desc=f"report: subject pages ({workers} procs)",
                        unit="page",
                        total=len(futures),
                    )
                ]
        else:
            results = [
                _render_subject_page(name, subj, **render_kwargs) for name, subj in subject_iter
            ]
        for result in results:
            subject_pages[result.subject] = result.page_name
            pages.append(result.page_path)
            thumbnails[result.subject] = result.thumb
            warnings.extend(result.warnings)

        for run in inputs.statistics_runs:
            group_page = _build_group_page(
                run,
                env,
                reports_dir,
                style,
                warnings,
                bundle,
                overwrite,
                image_root,
                bundle_ctx,
                mni_ref,
                mni_bg,
            )
            if group_page is not None:
                pages.append(group_page)
                group_page_names.append(group_page.name)

    # A filtered run (subjects=[...]) only knows about the subjects it just
    # processed. Without this, rewriting index.html after a partial run
    # would drop every other subject's link/thumbnail even though their
    # pages are still sitting right there on disk.
    for subject_id, page_name in _existing_subject_pages(reports_dir):
        subject_pages.setdefault(subject_id, page_name)
        thumbnails.setdefault(subject_id, _existing_thumbnail(assets_dir, reports_dir, subject_id))

    index_html = env.get_template("index.html").render(
        subjects=sorted(subject_pages),
        subject_pages=subject_pages,
        thumbnails=thumbnails,
        group_pages=group_page_names,
        theme=style.theme,
        bundle=False,
        include_scripts=False,
        force_inline_css=True,
        inline_css=index_css,
    )
    index_path = reports_dir / "index.html"
    index_path.write_text(index_html)
    pages.append(index_path)

    return ReportResult(output_dir=reports_dir, pages=pages, warnings=warnings)


def _render_group_vectorstats_table(df) -> str:
    """HTML table for a vectorstats ``annotated.tsv``.

    Rows are sorted by the first ``*pvalue*`` column ascending; every
    numeric column is shown (``.3f``); rows with any pvalue < 0.05 get
    the ``sig`` row class plus a visible badge.
    """
    import pandas as pd

    numeric_cols = [c for c in df.columns if c != "index" and pd.api.types.is_numeric_dtype(df[c])]
    pvalue_cols = [c for c in numeric_cols if "pvalue" in c.lower()]
    # "1mpvalue" columns are 1-p (FWE), so a low value means *less*
    # significant — inverted from plain pvalue columns. Only plain
    # pvalue columns drive the <0.05 significance flag.
    sig_pvalue_cols = [c for c in pvalue_cols if "1mpvalue" not in c.lower()]
    sort_col = pvalue_cols[0] if pvalue_cols else (numeric_cols[0] if numeric_cols else None)
    if sort_col is not None:
        df = df.sort_values(sort_col, ascending=True)

    label_col = "element" if "element" in df.columns else df.columns[0]
    header_cells = "".join(f"<th>{html.escape(str(c))}</th>" for c in [label_col, *numeric_cols])

    rows = []
    for _, row in df.iterrows():
        is_sig = any(pd.notna(row[c]) and row[c] < 0.05 for c in sig_pvalue_cols)
        row_class = " class='sig'" if is_sig else ""
        cells = [f"<td>{html.escape(str(row[label_col]))}</td>"]
        for col in numeric_cols:
            value = row[col]
            text = f"{value:.3f}" if math.isfinite(value) else "–"
            cells.append(f"<td class='num'>{text}</td>")
        badge = '<span class="sig-badge">significant</span>' if is_sig else ""
        rows.append(f"<tr{row_class}>{''.join(cells)}<td>{badge}</td></tr>")

    return (
        "<table class='group-table'>"
        f"<thead><tr>{header_cells}<th></th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _group_map_semantic(filename: str) -> str:
    """Display class for one mrclusterstats output map, from its name.

    mrclusterstats writes a fixed vocabulary of outputs per contrast;
    each needs its own treatment (classifying by the run's feature token
    painted std_dev/tfce/uncorrected_pvalue with diverging stat colors):

    - "fwe1mp":  ``*1mpvalue*`` — 1-p (FWE); significance view as-is
      (magma, thresholded at 1-alpha).
    - "pvalue":  other ``*pvalue*``/``*pval*`` (uncorrected) — ALSO 1-p
      (MRtrix writes uncorrected_pvalue on the same 1-p convention as
      fwe_1mpvalue, just without the explicit name — verified
      empirically against 3.0.3: a planted overwhelming effect reads
      ~0.99, null elements ~0.4). Displayed exactly like the FWE map,
      labeled uncorrected.
    - "load":    ``std_dev``/``tfce``/``abs_effect``/
      ``null_contributions`` — non-negative magnitudes; sequential.
    - "stat":    ``beta``/``std_effect``/``Zstat``/``tvalue`` and
      anything unrecognized — signed; diverging.

    The slices AND the niivue config both derive from this single
    classification, so the static and interactive views always agree.
    """
    name = filename.lower()
    if "1mpvalue" in name:
        return "fwe1mp"
    if "pvalue" in name or "pval" in name:
        return "pvalue"
    if any(token in name for token in ("std_dev", "tfce", "abs_effect", "null_contributions")):
        return "load"
    return "stat"


# canonical section order on mrclusterstats group pages: model
# coefficients first, then the fitted statistic, then significance
# (corrected before uncorrected); everything else follows alphabetically
_GROUP_MAP_ORDER = ("beta", "tvalue", "fwe_1mpvalue", "uncorrected_pvalue")


def _group_map_sort_key(filename: str) -> tuple:
    """Sort key for mrclusterstats group-page sections.

    Priority classes (see ``_GROUP_MAP_ORDER``): beta* < tvalue* <
    fwe_1mpvalue* < uncorrected_pvalue* < everything else (Zstat,
    std_effect, abs_effect, std_dev, tfce, null_contributions,
    unknowns) alphabetically. Within one base name the contrast suffix
    orders sections (suffixless first, then _t1 < _t2 < ...).
    """
    import re

    stem = filename
    for ext in (".nii.gz", ".nii"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    match = re.search(r"_t(\d+)$", stem)
    contrast = int(match.group(1)) if match else 0
    base = stem[: match.start()] if match else stem
    base_lower = base.lower()
    priority = len(_GROUP_MAP_ORDER)
    for i, prefix in enumerate(_GROUP_MAP_ORDER):
        if base_lower.startswith(prefix):
            priority = i
            break
    return (priority, base_lower, contrast)


def _cluster_map_section(
    scaffold_name: str,
    nii_path: Path,
    style: Style,
    warnings: list[str],
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
    mni_ref: str | None,
    bg_img: Path | None,
) -> dict:
    """Section for one mrclusterstats output map (slices + niivue panel).

    The display treatment comes from ``_group_map_semantic`` per file:
    both p-value flavors already store 1-p and are shown thresholded at
    1-alpha (FWE labeled in the heading, uncorrected in a caption);
    magnitude maps (std_dev/tfce/...) are sequential; signed stats are
    diverging. No significance derivation happens here — that is only
    for subject-level FNM p-maps, which store true p.
    """
    stem = nii_path.name
    for ext in (".nii.gz", ".nii"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    kind = _group_map_semantic(nii_path.name)
    sig_threshold = 1.0 - _PVALUE_ALPHA
    semantic = "pvalue" if kind in ("fwe1mp", "pvalue") else kind
    heading = f"{stem} (FWE 1−p ≥ {sig_threshold:g})" if kind == "fwe1mp" else stem
    slot = f"group {scaffold_name}: {stem}"

    load_result = _safe_render(warnings, f"{slot} load", _load_voxel_map, nii_path, stem, "unknown")
    if not load_result["ok"]:
        return {"heading": heading, "body_html": _error_card(load_result["error"])}
    container = load_result["value"]

    caption = None
    source_file = nii_path
    slice_kwargs: dict = {}
    cal_overrides: dict = {}
    if kind in ("fwe1mp", "pvalue"):
        # both store 1-p: threshold the existing values at 1-alpha —
        # identical display for corrected and uncorrected significance
        slice_kwargs = {"threshold": sig_threshold}
        cal_overrides = {"cal_min": sig_threshold, "cal_max": 1.0}
        if kind == "pvalue":
            caption = f"uncorrected 1−p ≥ {sig_threshold:g}"

    fig = _static_figure(
        container,
        "slices",
        semantic,
        warnings=warnings,
        slot=f"{slot} slices",
        style=style,
        image_root=image_root,
        reports_dir=reports_dir,
        bundle=bundle,
        rel_dir=f"group_{scaffold_name}",
        filename=f"{stem}.png",
        bg_img=bg_img,
        **slice_kwargs,
    )
    body = ""
    if caption:
        body += f'<p class="map-note">{html.escape(caption)}</p>'
    body += _img_html(fig, heading)
    body += _niivue_panel(
        container,
        semantic,
        warnings=warnings,
        slot=f"{slot} niivue",
        style=style,
        source_file=source_file,
        reports_dir=reports_dir,
        bundle=bundle,
        mni_ref=mni_ref,
        **cal_overrides,
    )
    return {"heading": heading, "body_html": body}


def _covariate_names(prov: dict, width: int) -> list[str]:
    """Column labels for the contrast table / design heatmap.

    The design TSV's covariate names (non-reserved columns, in order)
    when the file recorded in ``provenance["design_file"]`` still exists
    and its covariate count matches ``width``; generic ``c1..cN``
    otherwise (the file may have moved since the scaffold was built).
    """
    design_file = prov.get("design_file")
    if design_file and Path(design_file).is_file():
        try:
            import pandas as pd

            from lacuna.stats.design import RESERVED_COLUMNS

            header = pd.read_csv(design_file, sep="\t", nrows=0)
            names = [c for c in header.columns if c not in RESERVED_COLUMNS]
            if len(names) == width:
                return names
        except Exception:
            pass
    return [f"c{i + 1}" for i in range(width)]


def _load_matrix(path: Path):
    """Whitespace-separated numeric rows (contrasts.txt / design_matrix.txt)."""
    import numpy as np

    return np.loadtxt(path, ndmin=2)


def _render_contrast_table(contrasts, names: list[str]) -> str:
    header = "".join(f"<th>{html.escape(str(n))}</th>" for n in names)
    rows = []
    for i, row in enumerate(contrasts):
        cells = "".join(f"<td class='num'>{value:g}</td>" for value in row)
        rows.append(f"<tr><td>t{i + 1}</td>{cells}</tr>")
    return (
        "<table class='group-table contrast-table'>"
        f"<thead><tr><th>contrast</th>{header}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _render_design_matrix_png(matrix, names: list[str], output_path: Path) -> Path:
    """Design-matrix heatmap PNG: rows = subjects (thin, unlabeled),
    columns = covariates, column-wise min-max normalized so every
    covariate uses the full ramp. No colorbar, no title — the visual is
    a structure check, not a value readout. Always the FULL matrix (a
    truncated design visual misleads)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = np.asarray(matrix, dtype=float)
    lo = matrix.min(axis=0)
    span = matrix.max(axis=0) - lo
    span[span == 0] = 1.0  # constant columns (intercept) render flat
    norm = (matrix - lo) / span

    n, k = matrix.shape
    fig, ax = plt.subplots(figsize=(max(2.0, 0.7 * k), max(1.6, min(6.0, 0.8 + 0.05 * n))))
    ax.imshow(norm, aspect="auto", cmap="gray", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax.set_yticks([])
    ax.set_xticks(range(k))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _group_model_sections(
    run,
    warnings: list[str],
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
) -> list[dict]:
    """Contrast table + collapsed design-matrix heatmap for a scaffold."""
    prov = run.provenance
    scaffold_name = run.scaffold_dir.name
    sections: list[dict] = []

    contrasts_result = _safe_render(
        warnings,
        f"group {scaffold_name}: contrasts.txt load",
        _load_matrix,
        run.scaffold_dir / "contrasts.txt",
    )
    if contrasts_result["ok"]:
        contrasts = contrasts_result["value"]
        names = _covariate_names(prov, contrasts.shape[1])
        body = _render_contrast_table(contrasts, names)
    else:
        body = _error_card(contrasts_result["error"])
    sections.append({"heading": "Contrasts", "body_html": body})

    design_result = _safe_render(
        warnings,
        f"group {scaffold_name}: design_matrix.txt load",
        _load_matrix,
        run.scaffold_dir / "design_matrix.txt",
    )
    if design_result["ok"]:
        matrix = design_result["value"]
        n, k = matrix.shape
        names = _covariate_names(prov, k)
        fig_result = _safe_render(
            warnings,
            f"group {scaffold_name}: design matrix figure",
            _render_design_matrix_png,
            matrix,
            names,
            image_root / f"group_{scaffold_name}" / "design_matrix.png",
        )
        if fig_result["ok"]:
            src = _to_src(fig_result["value"], reports_dir, bundle)
            body = (
                '<details class="design-fold">'
                f"<summary>design matrix — {n} × {k}</summary>"
                f'<img src="{html.escape(src)}" alt="design matrix ({n} subjects × '
                f'{k} covariates)"></details>'
            )
        else:
            body = _error_card(fig_result["error"])
    else:
        body = _error_card(design_result["error"])
    sections.append({"heading": "Design matrix", "body_html": body})
    return sections


def _build_group_page(
    run,
    env: jinja2.Environment,
    reports_dir: Path,
    style: Style,
    warnings: list[str],
    bundle: bool,
    overwrite: bool,
    image_root: Path,
    bundle_ctx: dict[str, str],
    mni_ref: str | None,
    bg_img: Path | None,
) -> Path | None:
    """Build the group report page for one statistics scaffold.

    Every scaffold page shows a provenance summary (subjects reduced to
    a count — no per-subject lists or source file paths), the contrast
    table, and a collapsed design-matrix heatmap. vectorstats runs add a
    sortable table of ``results/annotated.tsv``; mrclusterstats runs add
    a slices figure + niivue panel per cluster map in
    ``results/*.nii.gz``.
    """
    prov = run.provenance
    analysis = prov.get("analysis", "unknown")
    feature = prov.get("feature", "unknown")
    tool = prov.get("tool", "unknown")

    suffix = ".bundle.html" if bundle else ".html"
    page_name = f"group_{analysis}-{feature}-{run.scaffold_dir.name}_report{suffix}"
    page_path = reports_dir / page_name
    if page_path.exists() and not overwrite:
        warnings.append(
            f"{run.scaffold_dir.name}: {page_name} already exists, skipped (--overwrite to rebuild)"
        )
        return page_path

    # the measure alone can be ambiguous across atlases, so name the
    # element space too when the scaffold recorded one
    atlas = prov.get("atlas")
    measure = f"{atlas} — {feature}" if atlas and atlas != feature else feature
    heading = f"{analysis} / {measure}"
    provenance_items = []
    for key, value in prov.items():
        if key == "source_files":
            continue  # absolute per-subject paths are noise on a report page
        if key == "subjects" and isinstance(value, list):
            provenance_items.append((key, f"n = {len(value)} subjects"))
            continue
        provenance_items.append(
            (key, json.dumps(value) if isinstance(value, (dict, list)) else value)
        )

    results_dir = run.scaffold_dir / "results"
    sections: list[dict] = _group_model_sections(run, warnings, image_root, reports_dir, bundle)

    if tool == "vectorstats":
        annotated = results_dir / "annotated.tsv"
        if annotated.is_file():
            load_result = _safe_render(
                warnings, f"group {run.scaffold_dir.name}: annotated.tsv load", _read_tsv, annotated
            )
            if load_result["ok"]:
                body = _render_group_vectorstats_table(load_result["value"])
            else:
                body = _error_card(load_result["error"])
            sections.append({"heading": "Annotated results", "body_html": body})
        else:
            sections.append(
                {
                    "heading": "Annotated results",
                    "body_html": _error_card(f"{annotated} not found"),
                }
            )
    else:
        nii_files = sorted(results_dir.glob("*.nii.gz"), key=lambda p: _group_map_sort_key(p.name))
        if not nii_files:
            sections.append(
                {"heading": "Cluster maps", "body_html": _error_card("no results found")}
            )
        for nii_path in nii_files:
            sections.append(
                _cluster_map_section(
                    run.scaffold_dir.name,
                    nii_path,
                    style,
                    warnings,
                    image_root,
                    reports_dir,
                    bundle,
                    mni_ref,
                    bg_img,
                )
            )

    page_html = env.get_template("group.html").render(
        heading=heading,
        provenance_items=provenance_items,
        sections=sections,
        theme=style.theme,
        bundle=bundle,
        include_scripts=True,
        force_inline_css=False,
        **bundle_ctx,
    )
    page_path.write_text(page_html)
    return page_path
