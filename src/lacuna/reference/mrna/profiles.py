"""Collapse a gene x parcel expression table into per-set parcel profiles.

Downstream lenses need two different collapses of a gene set's expression:

- ``pattern``: the mean, over the set's genes, of each gene's z-score across
  parcels. Z-scoring each gene first is what makes the profile reflect the
  set's *shape* rather than being dominated by its highest-variance members
  -- in real AHBA data, per-gene SD across parcels spans a 16x range, and
  raw abagen values are not already comparable across genes. Read by the
  focal and functional lenses, which only care about relative pattern.
- ``density``: the mean, over the set's genes, of the RAW (never z-scored)
  expression values, which stay non-negative because abagen values lie in
  [0, 1]. Read by the structural lens, which multiplies the values at a
  streamline's two endpoints -- a z-scored input would let two
  target-poor endpoints (both negative) score identically to two
  target-rich ones.

There is no affine relation between the two profiles: each gene contributes
its own mean and SD to the pattern, so ``density`` cannot be recovered from
``pattern`` or vice versa. That is why both are computed and stored here.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from lacuna.reference.errors import ReferenceSetError

logger = logging.getLogger(__name__)


#: Painting costs two volumes per set, and a fingerprint is something a
#: human reads off a radar -- past a few hundred axes it is a gene-set
#: enrichment analysis, which wants different tooling. 300 admits every
#: curated collection worth plotting (CorticalLayers 6, CellTypes 24,
#: Siletti superclusters 30, SynGO 303 is already past what a radar shows);
#: GOBiologicalProcess at 1,855 is firmly the other thing.
MAX_GENE_SETS = 300


def check_set_count(gene_sets: dict[str, dict[str, float]]) -> None:
    """Refuse a collection too large to paint.

    Raises
    ------
    ReferenceSetError
        If the collection has more than :data:`MAX_GENE_SETS` sets.
    """
    if len(gene_sets) > MAX_GENE_SETS:
        raise ReferenceSetError(
            f"This collection has {len(gene_sets)} gene sets; lacuna paints two "
            f"volumes per set and caps the target axis at {MAX_GENE_SETS} "
            f"(MAX_GENE_SETS). Pick a curated collection -- "
            f"CellTypesPsychEncodeTPM (24 sets), "
            f"CellTypesSilettiSuperclusters (30) or CorticalLayers (6) -- "
            f"or supply your own gene list."
        )


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Column-wise weighted mean over rows, ignoring NaN cells.

    A column with no finite value stays NaN -- not a fabricated zero, which
    the scoring layer would read as background.
    """
    finite = np.isfinite(values)
    weighted = np.where(finite, values, 0.0) * weights[:, None]
    denominator = (finite * weights[:, None]).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = weighted.sum(axis=0) / denominator
    return np.where(denominator > 0, out, np.nan)


#: Missing-gene lists are named in full only up to this length; past it the
#: message would swamp the log rather than help a human read it.
_MAX_NAMED_MISSING = 10


def build_profiles(
    table: pd.DataFrame,
    gene_sets: dict[str, dict[str, float]],
    *,
    user_supplied: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse ``table`` (genes x parcels) into per-set parcel profiles.

    Parameters
    ----------
    table:
        Gene expression indexed by gene symbol, columns are parcels.
    gene_sets:
        Set name -> {gene symbol: weight}.
    user_supplied:
        Whether ``gene_sets`` came from a user's own collection rather than
        a curated one shipped with lacuna. When True, genes missing from
        ``table`` are logged at WARNING (rather than INFO) and named --
        sorted, up to :data:`_MAX_NAMED_MISSING` -- so a user who supplied,
        say, 50 genes and lost half of them to NiSpace's donor-stability
        filter finds out from the log rather than from a radar that quietly
        looks complete.

    Returns
    -------
    (pattern, density):
        Two frames, rows = set names, columns = ``table``'s parcels in the
        input column order. A set DECLARED empty by the collection itself
        (``gene_weights == {}``) is kept as an all-NaN row -- an
        intentional placeholder axis, the shape a bundled collection uses
        to keep its axis set aligned with another pipeline's (``nt-genes``
        carries six such targets so a transcriptomic fingerprint keeps all
        22 of ntf's axes). A set that instead LISTS genes but retains none
        of them in ``table`` is dropped (with a WARNING) -- that is an
        accident, not a design choice. ``parse_collection`` already drops
        declared-empty sets for NiSpace and user-supplied files, so a
        ``{}`` reaching here can only have come from a bundled collection.
        If no set retains any real (non-NaN) data -- every set either
        declared empty or lost all its genes -- raises
        ``ReferenceSetError``, since nothing could ever be scored.
    """
    check_set_count(gene_sets)

    # Per-gene z-score across parcels (sample SD): a gene with zero spread
    # yields 0/0 = NaN, which _weighted_mean then excludes rather than lets
    # poison the set's mean.
    zscored = table.sub(table.mean(axis=1), axis=0).div(table.std(axis=1, ddof=1), axis=0)

    parcels = table.columns
    pattern_rows: dict[str, np.ndarray] = {}
    density_rows: dict[str, np.ndarray] = {}

    for set_name, gene_weights in gene_sets.items():
        genes = list(gene_weights)
        if not genes:
            # Declared empty by the collection: an intentional placeholder
            # axis. Bundled collections use this to keep an axis set aligned
            # with another pipeline's -- nt-genes carries six such targets,
            # whose genes are absent from the AHBA table, so that a
            # transcriptomic fingerprint still has all 22 of ntf's axes and
            # the two can be overlaid. It scores NaN everywhere, which a
            # radar renders as a visible gap.
            pattern_rows[set_name] = np.full(len(parcels), np.nan)
            density_rows[set_name] = np.full(len(parcels), np.nan)
            continue

        present = [g for g in genes if g in table.index]
        missing = [g for g in genes if g not in table.index]
        if missing:
            if user_supplied:
                named = sorted(missing)
                shown = ", ".join(named[:_MAX_NAMED_MISSING])
                if len(named) > _MAX_NAMED_MISSING:
                    shown += ", ..."
                logger.warning(
                    "gene set %r: %d of %d genes not found in the expression "
                    "table (NiSpace keeps only genes that pass its "
                    "donor-stability filter): %s",
                    set_name,
                    len(missing),
                    len(genes),
                    shown,
                )
            else:
                logger.info(
                    "gene set %r: %d of %d genes not found in the expression " "table: %s",
                    set_name,
                    len(missing),
                    len(genes),
                    ", ".join(missing),
                )
        if not present:
            logger.warning(
                "gene set %r retained no gene from the expression table; " "dropping it",
                set_name,
            )
            continue

        weights = np.array([gene_weights[g] for g in present], dtype=float)
        pattern_rows[set_name] = _weighted_mean(zscored.loc[present].to_numpy(), weights)
        density_rows[set_name] = _weighted_mean(table.loc[present].to_numpy(), weights)

    if not any(np.isfinite(row).any() for row in pattern_rows.values()):
        raise ReferenceSetError("no gene set retained any gene present in the expression table")

    pattern = pd.DataFrame.from_dict(pattern_rows, orient="index", columns=parcels)
    density = pd.DataFrame.from_dict(density_rows, orient="index", columns=parcels)
    return pattern, density
