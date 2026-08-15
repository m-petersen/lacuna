"""Scoring functions for reference-map / lesion overlap computation.

All functions accept an optional parcel_mask parameter for regional scoring.
Zero reference-map values are always excluded from scoring.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from lacuna.refmaps.types import ReferenceMapSet


def score_focal(
    refset: ReferenceMapSet,
    lesion_mask: np.ndarray,
    aggregation: str = "mean",
    parcel_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Score reference-map values within a binary lesion mask.

    Parameters
    ----------
    refset : ReferenceMapSet
        Z-scored reference-map set.
    lesion_mask : np.ndarray
        Binary 3D lesion mask. Shape must match the set's maps.
    aggregation : str
        "mean" or "sum". Zeros always excluded.
    parcel_mask : np.ndarray or None
        If provided, restrict scoring to voxels within this parcel.

    Returns
    -------
    dict[str, float]
        {target_name: score}. NaN if no valid voxels.
    """
    effective_mask = lesion_mask.astype(bool)
    if parcel_mask is not None:
        effective_mask = effective_mask & parcel_mask.astype(bool)

    scores = {}
    for target in refset.targets:
        data = refset.get_map(target).get_fdata()
        values = data[effective_mask]
        # Exclude zeros
        nonzero = values[values != 0]
        if len(nonzero) == 0:
            scores[target] = float("nan")
        elif aggregation == "mean":
            scores[target] = float(np.mean(nonzero))
        elif aggregation == "sum":
            scores[target] = float(np.sum(nonzero))
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")
    return scores


def score_structural_endpoints(
    refset: ReferenceMapSet,
    endpoints_start: np.ndarray,
    endpoints_end: np.ndarray,
    intersecting_ids: np.ndarray,
    parcel_mask: np.ndarray | None = None,
    endpoint_combine: str = "mean",
    aggregation: str = "mean",
) -> tuple[dict[str, float], int]:
    """Score reference-map values at streamline endpoints for lesion-intersecting streamlines.

    For each intersecting streamline, combines the reference-map values at
    its two endpoints (``endpoint_combine``), then aggregates these
    per-streamline scores across all intersecting streamlines
    (``aggregation``).

    Parameters
    ----------
    refset : ReferenceMapSet
        Z-scored reference-map set.
    endpoints_start : np.ndarray
        Voxel coordinates of streamline start points. Shape (n_streamlines, 3).
    endpoints_end : np.ndarray
        Voxel coordinates of streamline end points. Shape (n_streamlines, 3).
    intersecting_ids : np.ndarray
        Indices of streamlines that intersect the lesion.
    parcel_mask : np.ndarray or None
        If provided, only include streamlines with at least one endpoint
        in this parcel.
    endpoint_combine : {"mean", "sum", "product"}, default "mean"
        How to combine the two endpoints of one streamline.
    aggregation : {"mean", "sum"}, default "mean"
        How to aggregate per-streamline scores across all streamlines.
        ``"mean"`` (mean across intersecting streamlines) is the spec
        default; ``"sum"`` is preserved as an option for callers that want
        a magnitude proportional to streamline count.

    Returns
    -------
    tuple[dict[str, float], int]
        ({target_name: score}, streamline_count).
        Streamline count is the number of intersecting streamlines used.
    """
    if len(intersecting_ids) == 0:
        return dict.fromkeys(refset.targets, 0.0), 0

    # Get endpoints for intersecting streamlines
    starts = endpoints_start[intersecting_ids]
    ends = endpoints_end[intersecting_ids]

    # Optional parcel filtering
    if parcel_mask is not None:
        parcel_bool = parcel_mask.astype(bool)
        in_parcel = (
            parcel_bool[starts[:, 0], starts[:, 1], starts[:, 2]]
            | parcel_bool[ends[:, 0], ends[:, 1], ends[:, 2]]
        )
        starts = starts[in_parcel]
        ends = ends[in_parcel]
        if len(starts) == 0:
            return dict.fromkeys(refset.targets, 0.0), 0

    count = len(starts)
    scores = {}
    for target in refset.targets:
        data = refset.get_map(target).get_fdata()
        val_start = data[starts[:, 0], starts[:, 1], starts[:, 2]]
        val_end = data[ends[:, 0], ends[:, 1], ends[:, 2]]

        if endpoint_combine == "mean":
            per_streamline = (val_start + val_end) / 2.0
        elif endpoint_combine == "sum":
            per_streamline = val_start + val_end
        elif endpoint_combine == "product":
            per_streamline = val_start * val_end
        else:
            raise ValueError(
                f"endpoint_combine must be 'mean', 'sum', or 'product'; got '{endpoint_combine}'"
            )

        if aggregation == "sum":
            scores[target] = float(np.sum(per_streamline))
        elif aggregation == "mean":
            scores[target] = float(np.mean(per_streamline)) if count else 0.0
        else:
            raise ValueError(f"aggregation must be 'sum' or 'mean'; got '{aggregation}'")

    return scores, count


def score_functional_temporal(
    reference_timeseries: dict[str, np.ndarray],
    lesion_timeseries: np.ndarray,
) -> dict[str, float]:
    """Jointly regress the lesion timeseries on all target timeseries of a set.

    Targets within one set are fit together (partial betas): targets of one
    domain partition variance competitively, per the set-as-model-boundary
    rule. Both the lesion timeseries and the target timeseries are
    standardized (zero mean, unit variance) before the fit, so a beta is in
    standardized units: the expected change in the lesion timeseries, in
    units of its own SD, per one-SD change in the target timeseries. This
    makes betas amplitude-invariant and directly comparable not only across
    targets within a set but also across connectome subjects, whose raw
    BOLD amplitude varies for reasons unrelated to connectivity. That
    cross-subject comparability matters downstream: the fingerprint
    functional lens fits this model once per connectome subject and
    aggregates the per-subject betas into a mean/t/z statistic across
    ~1000 subjects — unstandardized-y betas would inherit each subject's
    raw amplitude as noise in exactly that group statistic. The stage-1
    timeseries this consumes follow the REACT approach (Dipasquale et al.,
    2019, NeuroImage).

    Returns {target: beta}; all zeros if the lesion timeseries has no variance.
    """
    targets = list(reference_timeseries)
    y = np.asarray(lesion_timeseries, dtype=float)
    if y.std() < 1e-12:
        return dict.fromkeys(targets, 0.0)
    y = (y - y.mean()) / y.std()

    cols = []
    for t in targets:
        x = np.asarray(reference_timeseries[t], dtype=float)
        sd = x.std()
        cols.append((x - x.mean()) / sd if sd > 0 else np.zeros_like(x))
    design = np.column_stack(cols + [np.ones_like(y)])  # intercept last
    betas, *_ = np.linalg.lstsq(design, y, rcond=None)
    return {t: float(b) for t, b in zip(targets, betas[:-1], strict=True)}
