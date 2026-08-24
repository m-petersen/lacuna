"""Scoring functions for reference-map / lesion overlap computation.

Treatment of exact-zero reference-map values differs per function, because
what a zero *means* differs:

- :func:`score_focal` excludes them. A voxel that is exactly 0.0 in a map is
  outside that map's support (an ROI-painted map's unpainted background is
  literally 0.0, indistinguishable from a legitimately-zero parcel value --
  see :func:`lacuna.reference.roi.build_set_from_roi_table`), so averaging it in
  would drag the score toward the set's mean with data that does not exist.
  When no in-mask voxel survives, the score is NaN, not 0.0.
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
