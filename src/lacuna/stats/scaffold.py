"""Materialize the MRtrix-ready statistics directory (scaffold).

The scaffold contains everything mrclusterstats/vectorstats need:
input file list (design row order), numeric design matrix, contrasts,
mask (voxel), per-subject vector files (parcel), an executable
command.sh, and provenance.json.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from lacuna.stats.design import Design
from lacuna.stats.discovery import FeatureInfo
from lacuna.stats.errors import StatisticsError

# resolved inputs: (subject_id, file path), in design row order
Inputs = list[tuple[str, Path]]


def resolve_inputs(
    feature: FeatureInfo,
    design: Design,
    session_id: str | None = None,
    label: str | None = None,
) -> Inputs:
    """Map each design subject to exactly one feature file.

    ``--session-id``/``--label`` filters and the design's ``session_id``
    column narrow the candidates *only for subjects with more than one
    candidate file* — a subject with a single unambiguous file keeps it.
    Raises if any subject is missing entirely or remains ambiguous.
    """
    missing: list[str] = []
    ambiguous: list[str] = []
    filtered_out: list[str] = []
    inputs: Inputs = []

    for i, subject in enumerate(design.subjects):
        candidates = feature.files.get(subject, [])
        had_candidates = bool(candidates)
        if len(candidates) > 1:
            filtered = candidates
            if session_id is not None:
                filtered = [c for c in filtered if c[1].get("ses") == session_id]
            if design.session_ids is not None:
                filtered = [c for c in filtered if c[1].get("ses") == design.session_ids[i]]
            if label is not None:
                filtered = [c for c in filtered if c[1].get("label") == label]
            rejected = candidates
            candidates = filtered
        else:
            rejected = candidates
        if not candidates:
            if had_candidates:
                names = ", ".join(c[0].name for c in rejected)
                filtered_out.append(f"{subject}: {names}")
            else:
                missing.append(subject)
        elif len(candidates) > 1:
            names = ", ".join(c[0].name for c in candidates)
            ambiguous.append(f"{subject}: {names}")
        else:
            inputs.append((subject, candidates[0][0]))

    if missing:
        raise StatisticsError(
            f"{len(missing)} design subject(s) have no "
            f"'{feature.analysis} {feature.token}' output: {', '.join(missing)}\n"
            f"Use 'lacuna check {feature.analysis}' to inspect completeness, or "
            f"remove these subjects from the design file."
        )
    if filtered_out:
        raise StatisticsError(
            "--session-id/--label filters (or the design's session_id column) matched "
            "none of the candidate files for some subjects:\n  " + "\n  ".join(filtered_out)
        )
    if ambiguous:
        raise StatisticsError(
            "Ambiguous feature files for some subjects — disambiguate with "
            "--session-id/--label or a session_id design column:\n  " + "\n  ".join(ambiguous)
        )
    return inputs


# provenance keys that must match for a scaffold to be reused without --overwrite
CONSISTENCY_KEYS = ("analysis", "feature", "desc", "atlas", "kind", "subjects", "source_files")


@dataclass
class ScaffoldResult:
    """A built scaffold, ready for execution."""

    scaffold_dir: Path
    tool: str


def build_command(
    tool: str,
    *,
    scaffold_dir: Path | None = None,
    nshuffles: int | None = None,
    nthreads: int | None = None,
    threshold: float | None = None,
    extra_args: str | None = None,
    force: bool = False,
) -> list[str]:
    """Build the mrclusterstats/vectorstats argv.

    With ``scaffold_dir=None`` paths are relative (for command.sh, which
    cds into the scaffold); otherwise absolute (for direct execution).
    The output prefix keeps its trailing slash so MRtrix writes into
    ``results/`` instead of prefixing filenames with ``results``.
    """

    def p(name: str) -> str:
        return str(scaffold_dir / name) if scaffold_dir is not None else name

    cmd = [tool, p("input_files.txt"), p("design_matrix.txt"), p("contrasts.txt")]
    if tool == "mrclusterstats":
        cmd.append(p("mask.nii.gz"))
    cmd.append(p("results") + "/")
    if nshuffles is not None:
        cmd += ["-nshuffles", str(nshuffles)]
    if nthreads is not None:
        cmd += ["-nthreads", str(nthreads)]
    if threshold is not None:
        cmd += ["-threshold", str(threshold)]
    if force:
        cmd.append("-force")
    if extra_args:
        cmd += shlex.split(extra_args)
    return cmd


def _relpath(path: Path, output_dir: Path) -> str:
    """Path relative to ``output_dir``, for entries in MRtrix file lists.

    mrclusterstats/vectorstats resolve each line in a file list (e.g.
    ``input_files.txt``) against the directory containing the list file
    itself — even lines that already look absolute get that directory
    naively prepended, producing an invalid double path (verified against
    MRtrix 3.0.3). Writing paths relative to ``output_dir`` (where
    ``input_files.txt`` lives, and where command.sh ``cd``s before
    running) is the only form MRtrix loads correctly regardless of
    whether the source file lives inside or outside the scaffold.
    """
    return os.path.relpath(path.resolve(), output_dir.resolve())


def _validate_voxel_grids(inputs: Inputs) -> None:
    """All input images must share shape and affine."""
    ref_subject, ref_path = inputs[0]
    ref = nib.load(ref_path)
    for subject, path in inputs[1:]:
        img = nib.load(path)
        if img.shape != ref.shape or not np.allclose(img.affine, ref.affine):
            raise StatisticsError(
                f"Input image grid mismatch: {subject} ({path.name}, shape "
                f"{img.shape}) differs from {ref_subject} ({ref_path.name}, "
                f"shape {ref.shape}). All inputs must share shape and affine."
            )


def _grids_match(img, ref) -> bool:
    """True if ``img`` shares shape (first 3 dims) and affine with ``ref``."""
    return img.shape[:3] == ref.shape[:3] and np.allclose(img.affine, ref.affine)


def _validate_mask_grid(mask_img, inputs: Inputs) -> None:
    """The mask must share shape and affine with the input images."""
    ref_subject, ref_path = inputs[0]
    ref = nib.load(ref_path)
    if not _grids_match(mask_img, ref):
        raise StatisticsError(
            f"Mask grid mismatch: mask shape {mask_img.shape[:3]} differs from "
            f"input image {ref_subject} ({ref_path.name}, shape {ref.shape}). "
            f"The mask must share shape and affine with the input images."
        )


def build_scaffold(
    feature: FeatureInfo,
    design: Design,
    inputs: Inputs,
    contrasts_path: str | Path,
    output_dir: str | Path,
    *,
    mask_path: str | Path | None = None,
    nshuffles: int | None = None,
    nthreads: int | None = None,
    threshold: float | None = None,
    extra_args: str | None = None,
    design_file: str | Path | None = None,
    overwrite: bool = False,
) -> ScaffoldResult:
    """Materialize the MRtrix-ready scaffold directory."""
    from lacuna import __version__

    output_dir = Path(output_dir)
    tool = feature.tool
    if feature.kind == "voxel" and mask_path is None:
        raise StatisticsError("A brain mask is required for voxel-level statistics")
    if feature.kind == "parcel" and threshold is not None:
        raise StatisticsError("--threshold applies to voxel features only")

    options = {
        "nshuffles": nshuffles,
        "nthreads": nthreads,
        "threshold": threshold,
        "extra_args": extra_args,
    }
    provenance = {
        "lacuna_version": __version__,
        "analysis": feature.analysis,
        "feature": feature.token,  # the measure
        "desc": feature.desc,
        "atlas": feature.atlas,  # element space: the atlas; None for voxel and ntp
        "source": feature.source,  # ntp reference-map source (pet, mrna); None otherwise
        "kind": feature.kind,
        "tool": tool,
        "subjects": [s for s, _ in inputs],
        "source_files": {s: str(p.resolve()) for s, p in inputs},
        "design_file": str(Path(design_file).resolve()) if design_file else None,
        "options": options,
    }
    prov_path = output_dir / "provenance.json"
    if prov_path.exists() and not overwrite:
        try:
            existing = json.loads(prov_path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            raise StatisticsError(
                f"Existing provenance.json at {prov_path} is corrupt ({e}). "
                f"Use --overwrite to rebuild it."
            ) from e
        mismatched = [k for k in CONSISTENCY_KEYS if existing.get(k) != provenance[k]]
        if mismatched:
            raise StatisticsError(
                f"Existing scaffold at {output_dir} was built for a different "
                f"analysis (fields differ: {', '.join(mismatched)}). "
                f"Use --overwrite to rebuild it."
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    if overwrite:
        data_dir = output_dir / "data"
        if data_dir.is_dir():
            shutil.rmtree(data_dir)
        elements_path = output_dir / "elements.tsv"
        if elements_path.exists():
            elements_path.unlink()
        stale_mask_path = output_dir / "mask.nii.gz"
        if stale_mask_path.exists():
            stale_mask_path.unlink()

    if feature.kind == "voxel":
        _validate_voxel_grids(inputs)
        mask_img = nib.load(mask_path)
        _validate_mask_grid(mask_img, inputs)
        (output_dir / "input_files.txt").write_text(
            "\n".join(_relpath(p, output_dir) for _, p in inputs) + "\n"
        )
        nib.save(mask_img, output_dir / "mask.nii.gz")
    else:
        vector_files = _write_vector_data(inputs, output_dir)
        # already relative to output_dir (e.g. "data/sub-01.txt")
        (output_dir / "input_files.txt").write_text("\n".join(vector_files) + "\n")

    np.savetxt(output_dir / "design_matrix.txt", design.matrix, fmt="%.10g")
    shutil.copyfile(contrasts_path, output_dir / "contrasts.txt")
    results_dir = output_dir / "results"
    if overwrite and results_dir.is_dir():
        shutil.rmtree(results_dir)
    results_dir.mkdir(exist_ok=True)

    cmd = build_command(
        tool,
        nshuffles=nshuffles,
        nthreads=nthreads,
        threshold=threshold,
        extra_args=extra_args,
        force=True,
    )
    script = (
        "#!/usr/bin/env bash\n"
        "# Generated by lacuna statistics — safe to edit and rerun.\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")"\n'
        f"{shlex.join(cmd)}\n"
    )
    if feature.kind == "voxel":
        # mrclusterstats hardcodes .mif output names; lacuna standardizes
        # all imaging outputs to NIfTI.
        script += (
            "shopt -s nullglob\n"
            "for f in results/*.mif results/*.mif.gz; do\n"
            '    out="${f%.mif.gz}"\n'
            '    out="${out%.mif}"\n'
            '    mrconvert "$f" "${out}.nii.gz" -force && rm "$f"\n'
            "done\n"
        )
    script_path = output_dir / "command.sh"
    script_path.write_text(script)
    script_path.chmod(script_path.stat().st_mode | 0o755)

    provenance["command"] = shlex.join(cmd)
    prov_path.write_text(json.dumps(provenance, indent=2))

    return ScaffoldResult(scaffold_dir=output_dir, tool=tool)


def _write_vector_data(inputs: Inputs, output_dir: Path) -> list[str]:
    """Extract per-subject value vectors from parcelstats TSVs.

    Writes ``data/<subject>.txt`` (one value per row — the vectorstats
    input format) and ``elements.tsv`` mapping vector index to element
    name (a parcel for fd/afnm/snm, a reference-map target for ntp). All
    subjects must share identical element names and order. Returns the
    relative data file paths in input order.
    """
    import pandas as pd

    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    ref_elements: list[str] | None = None
    ref_subject = ""
    rel_paths: list[str] = []
    for subject, tsv_path in inputs:
        df = pd.read_csv(tsv_path, sep="\t")
        if not {"element", "value"} <= set(df.columns):
            raise StatisticsError(
                f"Parcelstats file {tsv_path} lacks 'element'/'value' columns "
                f"(found: {', '.join(df.columns)})"
            )
        elements = df["element"].astype(str).tolist()
        if ref_elements is None:
            ref_elements, ref_subject = elements, subject
        elif elements != ref_elements:
            raise StatisticsError(
                f"Element names/order in {tsv_path.name} ({subject}) differ from "
                f"{ref_subject}. Group statistics require identical elements across "
                f"subjects."
            )
        try:
            values = df["value"].to_numpy(dtype=float)
        except ValueError as e:
            raise StatisticsError(f"Non-numeric value(s) in {tsv_path}: {e}") from e

        rel_path = f"data/{subject}.txt"
        np.savetxt(output_dir / rel_path, values, fmt="%.10g")
        rel_paths.append(rel_path)

    pd.DataFrame({"index": range(len(ref_elements)), "element": ref_elements}).to_csv(
        output_dir / "elements.tsv", sep="\t", index=False
    )
    return rel_paths


def resolve_mask(inputs: Inputs, mask_path: str | Path | None) -> Path:
    """Return the analysis mask for voxel statistics.

    A user-supplied mask is validated against the input grid. Without
    one, the bundled brain mask for the inputs' space (from the filename
    ``space-`` entity) and resolution (from the affine) is downloaded
    via the asset registry — any failure there asks for ``--mask``.
    """
    from lacuna.io.bids import _parse_bids_filename

    _, first_path = inputs[0]
    first = nib.load(first_path)

    if mask_path is not None:
        mask_path = Path(mask_path)
        if not mask_path.is_file():
            raise StatisticsError(f"Mask file not found: {mask_path}")
        if not _grids_match(nib.load(mask_path), first):
            raise StatisticsError(
                f"Mask {mask_path} does not match the input image grid "
                f"(shape {first.shape}). Provide a mask on the same grid."
            )
        return mask_path

    space = _parse_bids_filename(first_path.name).get("space")
    if not space:
        raise StatisticsError(
            f"Cannot infer coordinate space from {first_path.name} (no space- "
            f"entity); provide --mask explicitly."
        )
    resolution = float(first.header.get_zooms()[0])

    from lacuna.assets.masks import loader as mask_loader

    try:
        bundled = mask_loader.load_brain_mask(space, resolution)
    except Exception as e:
        raise StatisticsError(
            f"No bundled brain mask available for space={space}, "
            f"resolution={resolution:g}mm ({e}); provide --mask explicitly."
        ) from e
    if not _grids_match(nib.load(bundled), first):
        raise StatisticsError(
            f"Bundled brain mask for {space} {resolution:g}mm does not match "
            f"the input image grid (shape {first.shape}); provide --mask "
            f"explicitly."
        )
    return Path(bundled)
