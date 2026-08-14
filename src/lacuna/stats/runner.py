"""Execute a statistics scaffold and post-process results."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np

from lacuna.stats.errors import StatisticsError
from lacuna.stats.scaffold import build_command
from lacuna.utils.mrtrix import MRtrixError, run_mrtrix_command

logger = logging.getLogger(__name__)


def run_scaffold(scaffold_dir: str | Path, *, verbose: bool = False, force: bool = False) -> None:
    """Run the MRtrix stats command recorded in a scaffold's provenance.

    Rebuilds the argv with absolute paths (so the caller's cwd does not
    matter), verifies the tool exists on PATH, and executes it. For
    vectorstats scaffolds, results are annotated with parcel names.
    """
    scaffold_dir = Path(scaffold_dir)
    prov_path = scaffold_dir / "provenance.json"
    if not prov_path.is_file():
        raise StatisticsError(f"Not a statistics scaffold (no provenance.json): {scaffold_dir}")
    try:
        provenance = json.loads(prov_path.read_text())
    except json.JSONDecodeError as e:
        raise StatisticsError(
            f"Corrupt provenance.json in {scaffold_dir} ({e}). Rebuild the scaffold "
            f"(--overwrite)."
        ) from e
    tool = provenance.get("tool")
    if tool is None:
        raise StatisticsError(
            f"provenance.json in {scaffold_dir} is missing a 'tool' field. Rebuild "
            f"the scaffold (--overwrite)."
        )
    if tool not in {"mrclusterstats", "vectorstats"}:
        raise StatisticsError(
            f"Unknown tool '{tool}' in provenance.json for {scaffold_dir} (expected "
            f"'mrclusterstats' or 'vectorstats')."
        )
    options = provenance.get("options", {})

    if shutil.which(tool) is None:
        raise MRtrixError(
            f"MRtrix3 command '{tool}' not found in PATH. Install MRtrix3 "
            f"(https://www.mrtrix.org/download/) or use --prepare-only and run "
            f"{scaffold_dir / 'command.sh'} on a machine that has it."
        )

    cmd = build_command(
        tool,
        scaffold_dir=scaffold_dir,
        nshuffles=options.get("nshuffles"),
        nthreads=options.get("nthreads"),
        threshold=options.get("threshold"),
        extra_args=options.get("extra_args"),
        force=force,
    )
    run_mrtrix_command(cmd, verbose=verbose)

    if tool == "mrclusterstats":
        convert_mif_results(scaffold_dir, verbose=verbose)
    elif tool == "vectorstats":
        annotated = annotate_vectorstats_results(scaffold_dir)
        if annotated is not None:
            logger.info(f"Annotated results written to {annotated}")


def convert_mif_results(scaffold_dir: str | Path, *, verbose: bool = False) -> list[Path]:
    """Convert MRtrix .mif/.mif.gz images in results/ to .nii.gz.

    mrclusterstats hardcodes .mif output names; lacuna standardizes all
    imaging outputs to NIfTI. Each converted source file is removed.
    Returns the list of created .nii.gz paths.
    """
    scaffold_dir = Path(scaffold_dir)
    results_dir = scaffold_dir / "results"
    sources = sorted(
        p for p in results_dir.iterdir() if p.name.endswith(".mif") or p.name.endswith(".mif.gz")
    )
    created = []
    for src in sources:
        if src.name.endswith(".mif.gz"):
            stem = src.name[: -len(".mif.gz")]
        else:
            stem = src.name[: -len(".mif")]
        dst = src.with_name(f"{stem}.nii.gz")
        run_mrtrix_command(["mrconvert", str(src), str(dst), "-force"], verbose=verbose)
        src.unlink()
        created.append(dst)
    return created


def _load_result_values(path: Path) -> np.ndarray | None:
    """Load a numeric results file as a 1-D array, or None if unparseable.

    Tries whitespace-delimited parsing first (one value per line, MRtrix's
    usual format), then falls back to a comma-delimited single row (e.g.
    ``fwe_1mpvalue_*.csv``, verified against MRtrix 3.0.3 output).
    """
    try:
        return np.loadtxt(path, ndmin=1)
    except ValueError:
        try:
            return np.loadtxt(path, delimiter=",", ndmin=1)
        except (ValueError, OSError) as e:
            logger.debug(f"Skipping unparseable results file {path.name}: {e}")
            return None
    except OSError as e:
        logger.debug(f"Skipping unparseable results file {path.name}: {e}")
        return None


def annotate_vectorstats_results(scaffold_dir: str | Path) -> Path | None:
    """Join vectorstats result files with parcel names.

    Every numeric file in ``results/`` whose length matches the element
    count becomes a column (named after the file stem). MRtrix writes
    ALL significance outputs as 1-p — ``1mpvalue`` files say so in the
    name, but ``uncorrected_pvalue`` uses the same convention silently
    (verified empirically against MRtrix 3.0.3: a planted overwhelming
    effect reads ~0.99, null elements ~0.4). Both are converted to true
    p-values; ``1mpvalue`` columns are renamed to ``pvalue``, uncorrected
    columns keep their name (after conversion it genuinely is p).
    Returns the path to ``results/annotated.tsv``, or None when no
    result files were found.
    """
    import pandas as pd

    scaffold_dir = Path(scaffold_dir)
    elements = pd.read_csv(scaffold_dir / "elements.tsv", sep="\t")
    out = elements.copy()
    n = len(elements)

    found = False
    for path in sorted((scaffold_dir / "results").iterdir()):
        if path.is_dir() or path.name == "annotated.tsv":
            continue
        values = _load_result_values(path)
        if values is None:
            continue
        values = np.atleast_1d(np.squeeze(values))
        if values.ndim != 1 or len(values) != n:
            continue
        column = path.name
        for ext in (".csv", ".txt"):
            column = column.removesuffix(ext)
        if "1mpvalue" in column:
            values = 1.0 - values
            column = column.replace("1mpvalue", "pvalue")
        elif "pvalue" in column or "pval" in column:
            # uncorrected_pvalue: also 1-p, just not named as such
            values = 1.0 - values
        out[column] = values
        found = True

    if not found:
        return None
    annotated_path = scaffold_dir / "results" / "annotated.tsv"
    out.to_csv(annotated_path, sep="\t", index=False)
    return annotated_path
