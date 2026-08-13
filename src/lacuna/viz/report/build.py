"""Build HTML reports from discovered lacuna outputs.

Per-subject pages show the lesion mask and every discovered feature
(voxel maps as slice mosaics + an interactive niivue panel; parcel
outputs as an HTML table + an attempted surface figure). A cohort index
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
import html
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import jinja2

import lacuna.viz.renderers  # noqa: F401  (triggers renderer registration)
from lacuna.core.data_types import ParcelData, VoxelMap
from lacuna.viz.errors import RendererUnavailable
from lacuna.viz.registry import render
from lacuna.viz.report.discovery import ReportInputs, discover_report_inputs
from lacuna.viz.style import Style

_ASSETS = Path(__file__).parent / "assets"


@dataclass
class ReportResult:
    """What a ``build_reports`` call produced."""

    output_dir: Path
    pages: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _env() -> jinja2.Environment:
    return jinja2.Environment(
        loader=jinja2.PackageLoader("lacuna.viz.report", "templates"),
        autoescape=jinja2.select_autoescape(["html"]),
    )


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
) -> str:
    """Build a ``.nv-panel`` div with the niivue config as JSON.

    Uses a single-quoted HTML attribute so the JSON's own double quotes
    do not need escaping (only literal ``'`` in the JSON is escaped).
    """
    if bundle:
        encoded = base64.b64encode(Path(source_file).read_bytes()).decode("ascii")
        data_ref = f"data:application/octet-stream;base64,{encoded}"
    else:
        data_ref = os.path.relpath(source_file, reports_dir).replace(os.sep, "/")

    result = _safe_render(
        warnings, slot, render, container, "niivue", style, data_ref=data_ref, semantic=semantic
    )
    if not result["ok"]:
        return _error_card(result["error"])

    config = result["value"]
    if bundle:
        # niivue sniffs the volume format from the name's extension; the
        # data URI itself carries no filename.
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
        "from disk — serve the output directory (e.g. python -m http.server from the "
        "derivatives root) or regenerate with --bundle.</p></div>"
    )


def _lesion_section(
    subject_name: str,
    lesion_mask: Path,
    style: Style,
    warnings: list[str],
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
) -> tuple[dict, str | None]:
    import nibabel as nib

    from lacuna.io.bids import _parse_bids_filename

    entities = _parse_bids_filename(lesion_mask.name)
    img = nib.load(str(lesion_mask))
    container = VoxelMap(
        name="lesion",
        data=img,
        space=entities.get("space", "unknown"),
        resolution=float(img.header.get_zooms()[0]),
    )
    fig = _static_figure(
        container,
        "slices",
        "lesion",
        warnings=warnings,
        slot=f"{subject_name}: lesion",
        style=style,
        image_root=image_root,
        reports_dir=reports_dir,
        bundle=bundle,
        rel_dir=subject_name,
        filename="lesion.png",
    )
    body = _img_html(fig, "lesion mask")
    thumb = fig["src"] if fig["ok"] else None
    return {"heading": "Lesion", "body_html": body}, thumb


def _feature_section(
    subject_name: str,
    feature,
    style: Style,
    warnings: list[str],
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
) -> tuple[dict, str | None]:
    path, entities = feature.files[subject_name][0]
    heading = f"{feature.analysis} / {feature.token}"
    slot = f"{subject_name}: {feature.analysis}-{feature.token}"
    thumb: str | None = None

    if feature.kind == "voxel":
        import nibabel as nib

        img = nib.load(str(path))
        container = VoxelMap(
            name=f"{feature.analysis}-{feature.token}",
            data=img,
            space=entities.get("space", "unknown"),
            resolution=float(img.header.get_zooms()[0]),
        )
        fig = _static_figure(
            container,
            "slices",
            "stat",
            warnings=warnings,
            slot=f"{slot} slices",
            style=style,
            image_root=image_root,
            reports_dir=reports_dir,
            bundle=bundle,
            rel_dir=subject_name,
            filename=f"{feature.token}.png",
        )
        body = _img_html(fig, heading)
        body += _niivue_panel(
            container,
            "stat",
            warnings=warnings,
            slot=f"{slot} niivue",
            style=style,
            source_file=path,
            reports_dir=reports_dir,
            bundle=bundle,
        )
        thumb = fig["src"] if fig["ok"] else None
    else:  # parcel
        import pandas as pd

        df = pd.read_csv(path, sep="\t")
        data = dict(zip(df["region"], df["value"], strict=True))
        container = ParcelData(
            name=f"{feature.analysis}-{feature.token}",
            data=data,
            parcel_names=[feature.token],
            aggregation_method="percent",
        )
        table_result = _safe_render(
            warnings, f"{slot} table", render, container, "table", style, semantic="load"
        )
        body = table_result["value"] if table_result["ok"] else _error_card(table_result["error"])

        fig = _static_figure(
            container,
            "surface",
            "load",
            warnings=warnings,
            slot=f"{slot} surface",
            style=style,
            image_root=image_root,
            reports_dir=reports_dir,
            bundle=bundle,
            rel_dir=subject_name,
            filename=f"{feature.token}_surface.png",
            atlas_name=feature.token,
        )
        body += _img_html(fig, f"{heading} surface")
        thumb = fig["src"] if fig["ok"] else None

    return {"heading": heading, "body_html": body}, thumb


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


def build_reports(
    root: str | Path,
    *,
    output_dir: str | Path | None = None,
    bundle: bool = False,
    style: Style | None = None,
    subjects: list[str] | None = None,
    overwrite: bool = False,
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
    """
    root = Path(root)
    style = style or Style()
    inputs: ReportInputs = discover_report_inputs(root)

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

    # In bundle mode, static figures are rendered into a scratch directory
    # and immediately re-encoded as data URIs — no leftover PNGs land next
    # to a "self-contained" report. In reference mode they are rendered
    # straight into reports/assets/ and kept.
    with tempfile.TemporaryDirectory(prefix="lacuna-report-") as scratch:
        image_root = Path(scratch) if bundle else assets_dir

        for subject_name, subj in sorted(inputs.subjects.items()):
            if subject_filter and subject_name not in subject_filter:
                continue

            page_name = f"{subject_name}_report{suffix}"
            subject_pages[subject_name] = page_name
            page_path = reports_dir / page_name
            if page_path.exists() and not overwrite:
                warnings.append(
                    f"{subject_name}: {page_name} already exists, skipped (--overwrite to rebuild)"
                )
                pages.append(page_path)
                thumbnails[subject_name] = (
                    None if bundle else _existing_thumbnail(assets_dir, reports_dir, subject_name)
                )
                continue

            sections: list[dict] = []
            thumb: str | None = None

            if subj.lesion_mask is not None:
                section, sec_thumb = _lesion_section(
                    subject_name, subj.lesion_mask, style, warnings, image_root, reports_dir, bundle
                )
                sections.append(section)
                thumb = thumb or sec_thumb

            for feature in subj.features:
                section, sec_thumb = _feature_section(
                    subject_name, feature, style, warnings, image_root, reports_dir, bundle
                )
                sections.append(section)
                thumb = thumb or sec_thumb

            page_html = env.get_template("subject.html").render(
                subject=subject_name,
                sections=sections,
                theme=style.theme,
                bundle=bundle,
                include_scripts=True,
                force_inline_css=False,
                **bundle_ctx,
            )
            page_path.write_text(page_html)
            pages.append(page_path)
            thumbnails[subject_name] = thumb

        for run in inputs.statistics_runs:
            group_page = _build_group_page(
                run, env, reports_dir, style, warnings, bundle, overwrite, image_root, bundle_ctx
            )
            if group_page is not None:
                pages.append(group_page)
                group_page_names.append(group_page.name)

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

    label_col = "region" if "region" in df.columns else df.columns[0]
    header_cells = "".join(f"<th>{html.escape(str(c))}</th>" for c in [label_col, *numeric_cols])

    rows = []
    for _, row in df.iterrows():
        is_sig = any(pd.notna(row[c]) and row[c] < 0.05 for c in sig_pvalue_cols)
        row_class = " class='sig'" if is_sig else ""
        cells = [f"<td>{html.escape(str(row[label_col]))}</td>"]
        for col in numeric_cols:
            value = row[col]
            cells.append(f"<td class='num'>{value:.3f}</td>")
        badge = '<span class="sig-badge">significant</span>' if is_sig else ""
        rows.append(f"<tr{row_class}>{''.join(cells)}<td>{badge}</td></tr>")

    return (
        "<table class='group-table'>"
        f"<thead><tr>{header_cells}<th></th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _cluster_map_section(
    scaffold_name: str,
    nii_path: Path,
    style: Style,
    warnings: list[str],
    image_root: Path,
    reports_dir: Path,
    bundle: bool,
) -> dict:
    """Section for one mrclusterstats output map (slices + niivue panel)."""
    import nibabel as nib

    stem = nii_path.name
    for ext in (".nii.gz", ".nii"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    is_pvalue = "1mpvalue" in nii_path.name
    semantic = "pvalue" if is_pvalue else "stat"
    heading = f"{stem} (FWE 1−p)" if is_pvalue else stem
    slot = f"group {scaffold_name}: {stem}"

    img = nib.load(str(nii_path))
    container = VoxelMap(
        name=stem, data=img, space="unknown", resolution=float(img.header.get_zooms()[0])
    )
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
    )
    body = _img_html(fig, heading)
    body += _niivue_panel(
        container,
        semantic,
        warnings=warnings,
        slot=f"{slot} niivue",
        style=style,
        source_file=nii_path,
        reports_dir=reports_dir,
        bundle=bundle,
    )
    return {"heading": heading, "body_html": body}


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
) -> Path | None:
    """Build the group report page for one statistics scaffold.

    vectorstats runs get a provenance summary + a sortable table of
    ``results/annotated.tsv``; mrclusterstats runs get a slices figure +
    niivue panel per cluster map in ``results/*.nii.gz``.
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

    heading = f"{analysis} / {feature} ({tool})"
    provenance_items = [
        (key, json.dumps(value) if isinstance(value, (dict, list)) else value)
        for key, value in prov.items()
    ]

    results_dir = run.scaffold_dir / "results"
    sections: list[dict] = []

    if tool == "vectorstats":
        annotated = results_dir / "annotated.tsv"
        if annotated.is_file():
            import pandas as pd

            df = pd.read_csv(annotated, sep="\t")
            sections.append(
                {"heading": "Annotated results", "body_html": _render_group_vectorstats_table(df)}
            )
        else:
            sections.append(
                {
                    "heading": "Annotated results",
                    "body_html": _error_card(f"{annotated} not found"),
                }
            )
    else:
        nii_files = sorted(results_dir.glob("*.nii.gz"))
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
