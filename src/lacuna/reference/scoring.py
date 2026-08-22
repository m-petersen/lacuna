"""Scoring functions for reference-map / lesion overlap computation.

Treatment of exact-zero reference-map values differs per function, because
what a zero *means* differs:

- :func:`score_focal` excludes them. A voxel that is exactly 0.0 in a map is
  outside that map's support (an ROI-painted map's unpainted background is
  literally 0.0, indistinguishable from a legitimately-zero parcel value --
  see :func:`lacuna.reference.roi.build_set_from_roi_table`), so averaging it in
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
    from lacuna.reference.types import ReferenceMapSet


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
        "mean" or "sum". Zero and non-finite voxels are always excluded as
        background.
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
        data = refset.pattern_map(target).get_fdata()
        values = data[effective_mask]
        # Exclude background: exact zeros (outside the map's support) AND
        # non-finite voxels. `NaN != 0` is True, so filtering on zeros alone
        # lets a single NaN through and makes the whole target's score NaN --
        # silently, on every lesion. Normalization already treats non-finite
        # voxels as background; this keeps scoring consistent for sets built
        # with normalize="none", whose values pass through untouched.
        nonzero = values[np.isfinite(values) & (values != 0)]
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
    """Correlate the lesion timeseries with each target's timeseries, separately.

    **Univariate**: each target is scored on its own, with no other target in
    the computation. A target's value is therefore a property of that target
    alone -- adding or removing targets from the set cannot change it.

    This is the second half of the univariate pipeline recommended by Lawn,
    Nakuci, Williams, Turkheimer & Mehta (2026, bioRxiv
    10.64898/2026.06.10.731385): the original REACT authors measured the cost
    of fitting spatially overlapping PET maps jointly and found that
    multivariate partialling degraded reliability and, in an LSD dataset,
    attenuated a known pharmacological effect below detection. Their
    univariate alternative models each target independently at *both* stages,
    as lacuna now does.

    What that buys and what it costs: a joint fit reports the variance unique
    to a target after partialling out its competitors -- a lower bound that is
    informative only when it can be estimated stably. This univariate form
    reports all variance co-distributed with the target, including variance it
    shares with overlapping systems -- an upper bound. Consequently
    **selectivity cannot be read off a single target**; it has to emerge from
    the pattern across targets at the group level.

    Pearson correlation rather than a standardized regression coefficient: for
    a single predictor the two are identical, and the correlation states the
    intent without an intercept term or a separate standardization step.

    Returns ``{target: r}``; all zeros if the lesion timeseries has no variance.
    """
    targets = list(reference_timeseries)
    y = np.asarray(lesion_timeseries, dtype=float)
    y_sd = y.std()
    if y_sd < 1e-12:
        return dict.fromkeys(targets, 0.0)
    yz = (y - y.mean()) / y_sd

    out: dict[str, float] = {}
    for t in targets:
        x = np.asarray(reference_timeseries[t], dtype=float)
        sd = x.std()
        # A target whose stage-1 timeseries is flat for this connectome
        # subject carries no temporal information; 0 is the neutral answer.
        out[t] = 0.0 if sd < 1e-12 else float(np.dot((x - x.mean()) / sd, yz) / len(yz))
    return out
