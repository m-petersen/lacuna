"""Scoring functions for reference-map / lesion overlap computation.

Treatment of exact-zero reference-map values differs per function, because
what a zero *means* differs:

- :func:`score_focal` excludes them. A voxel that is exactly 0.0 in a map is
  outside that map's support (an ROI-painted map's unpainted background is
  literally 0.0, indistinguishable from a legitimately-zero parcel value --
  see :func:`lacuna.refmaps.roi.build_set_from_roi_table`), so averaging it in
  would drag the score toward the set's mean with data that does not exist.
  When no in-mask voxel survives, the score is NaN, not 0.0.
- :func:`score_functional_temporal` has no notion of a per-voxel zero at all:
  it consumes prepared per-target *timeseries*, not maps.

:func:`score_focal` also accepts an optional ``parcel_mask`` for regional
scoring.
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
