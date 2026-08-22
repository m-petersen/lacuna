"""Normalization domain for reference-map sets.

Every ingestion path (a directory of NIfTIs, an ROI table painted onto a
parcellation) shares one question: **over which voxels is a map
standardized?** That choice is a property of the *set*, not of an individual
map, and it is recorded in the set's provenance so it is visible and
reproducible.

Three domains are supported:

``"common-support"`` (default)
    Z-score every map using the mean/SD computed over the **intersection of
    all maps' nonzero supports** in the set, then apply that transform to
    each map's own nonzero voxels (zeros stay zero). This is the domain the
    functional lens' stage-1 regression already restricts itself to
    (``_stage1_mask``), so normalization domain and analysis domain agree,
    and the domain is a single set-level fact rather than one accident per
    map.

``"own-support"``
    Z-score every map over its **own** nonzero voxels. This was lacuna's
    only behaviour before the domain became explicit; it is kept for
    reproducing older results. Its drawback is that each map's reference
    level is dictated by that map's field of view: adding one map with a
    small support silently re-references every other map in the set relative
    to it.

``"none"``
    Leave values exactly as provided. Correct when the incoming values are
    already normalized -- most importantly, an ROI table whose values were
    summarized from an already-normalized voxel set (re-normalizing those
    over the parcellation footprint is exactly the re-referencing this
    module exists to make explicit).

Whatever the domain, the per-target statistics it applied are returned by
:func:`apply_normalization` and recorded in the set's provenance. The
transform is a per-target affine map, so those two numbers are enough to
invert it (:func:`raw_from_normalized`) -- which is what the structural
product does to store RAW map values at streamline endpoints, so that an
endpoint combination rule that is *not* affine (multiplying two densities)
can be applied correctly at run time.

Why the choice matters: the focal and structural lenses are plain means of
map values, so a per-map affine change (which is all a change of
normalization domain is) survives into the fingerprint and can reorder it.
The functional lens is provably invariant -- stage-1 column-demeans the
design and :func:`~lacuna.reference.scoring.score_functional_temporal`
standardizes every reference timeseries to unit variance, so a per-target
``x -> a*x + b`` (a > 0) cancels exactly.
"""

from __future__ import annotations

import logging

import numpy as np

from lacuna.reference.errors import ReferenceSetError

logger = logging.getLogger(__name__)

#: Valid values for the ``normalize`` option, in documentation order.
NORMALIZE_CHOICES: tuple[str, ...] = ("common-support", "own-support", "none")

#: The default normalization domain for every ingestion path.
DEFAULT_NORMALIZE = "common-support"


def validate_normalize(normalize: str) -> str:
    """Return *normalize* if it names a supported domain, else raise.

    Raises
    ------
    ReferenceSetError
        If *normalize* is not one of :data:`NORMALIZE_CHOICES`.
    """
    if normalize not in NORMALIZE_CHOICES:
        raise ReferenceSetError(
            f"Unknown normalize option {normalize!r}; expected one of "
            f"{', '.join(repr(c) for c in NORMALIZE_CHOICES)}."
        )
    return normalize


def _zscore_excluding_zeros(
    data: np.ndarray, stats_mask: np.ndarray | None = None
) -> tuple[np.ndarray, float, float]:
    """Z-score an array, computing mean/SD on a subset of its voxels.

    Parameters
    ----------
    data : np.ndarray
        The map to standardize.
    stats_mask : np.ndarray, optional
        Boolean mask of the voxels the mean/SD are computed over. Defaults
        to *data*'s own nonzero voxels.

    Returns
    -------
    result : np.ndarray
        The map's nonzero voxels standardized by those statistics; zero
        voxels stay exactly zero (they are background, see
        :mod:`lacuna.reference.scoring`).
    mean, sd : float
        The statistics actually applied, so the transform can be inverted
        (see :func:`raw_from_normalized`). ``sd == 0`` marks a degenerate
        map that was zeroed out and cannot be inverted.
    """
    result = np.zeros_like(data)
    # Non-finite voxels are background, not support. Source maps routinely
    # carry NaN outside the brain, and `NaN != 0` is True -- so counting them
    # as support makes mean/sd NaN and silently turns the WHOLE map NaN. The
    # sd == 0 degenerate guard cannot catch that either, since `nan == 0` is
    # False. Excluded here, they simply stay at the background 0 below.
    nonzero_mask = np.isfinite(data) & (data != 0)
    if not nonzero_mask.any():
        return result, 0.0, 0.0

    stats_values = data[nonzero_mask] if stats_mask is None else data[stats_mask]
    if stats_values.size == 0:
        return result, 0.0, 0.0
    mean = float(np.mean(stats_values.astype(np.float64)))
    std = float(np.std(stats_values.astype(np.float64)))
    if std == 0:
        return result, mean, 0.0
    result[nonzero_mask] = (data[nonzero_mask] - mean) / std
    return result, mean, std


def common_support(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Boolean mask of voxels nonzero in EVERY map of *arrays*."""
    mask: np.ndarray | None = None
    for data in arrays.values():
        nz = np.isfinite(data) & (data != 0)  # see _zscore_excluding_zeros
        mask = nz if mask is None else (mask & nz)
    assert mask is not None  # arrays is never empty: callers validate first
    return mask


def apply_normalization(
    arrays: dict[str, np.ndarray],
    normalize: str,
    *,
    context: str,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Normalize a set's maps over the requested domain.

    Parameters
    ----------
    arrays : dict[str, np.ndarray]
        Raw map data keyed by target name. All arrays must share a shape.
    normalize : str
        One of :data:`NORMALIZE_CHOICES`.
    context : str
        Human-readable source description used in error messages (e.g. the
        source directory or ROI table path).

    Returns
    -------
    normalized : dict[str, np.ndarray]
        Normalized maps, same keys and order.
    params : dict[str, dict[str, float]]
        The per-target ``{"mean": ..., "sd": ...}`` actually applied, in
        the same key order. Recorded in the set's provenance because the
        transform is a per-target affine one and consumers need to invert
        it: the structural product stores RAW endpoint values so that a
        non-affine endpoint combination rule (a product of two densities)
        can be applied correctly, and raw values are recovered from the
        stored maps with these parameters. ``normalize="none"`` reports the
        identity ``{"mean": 0.0, "sd": 1.0}``.

    Raises
    ------
    ReferenceSetError
        If *normalize* is unknown, or if ``"common-support"`` was requested
        but the maps' nonzero supports do not intersect.
    """
    validate_normalize(normalize)

    # Visibility, not correction: the maps below treat non-finite voxels as
    # background, but a caller whose map is 30% NaN should learn it here
    # rather than from a fingerprint axis that is quietly all background.
    for target, data in arrays.items():
        n_bad = int(np.count_nonzero(~np.isfinite(data)))
        if n_bad:
            logger.warning(
                "Target %r in %s has %d non-finite voxel(s) (%.1f%% of the map); "
                "they are treated as background, not as support.",
                target,
                context,
                n_bad,
                100.0 * n_bad / data.size,
            )

    if normalize == "none":
        identity = {"mean": 0.0, "sd": 1.0}
        return dict(arrays), {t: dict(identity) for t in arrays}

    if normalize == "own-support":
        normalized: dict[str, np.ndarray] = {}
        params: dict[str, dict[str, float]] = {}
        for target, data in arrays.items():
            normalized[target], mean, sd = _zscore_excluding_zeros(data)
            params[target] = {"mean": mean, "sd": sd}
        return normalized, params

    mask = common_support(arrays)
    n_common = int(np.count_nonzero(mask))
    if n_common == 0:
        raise ReferenceSetError(
            f"normalize='common-support' requires the maps in {context} to share "
            "at least one voxel that is nonzero in every map, but their supports "
            "do not intersect. Inspect the maps' coverage, or pass "
            "normalize='own-support' (standardize each map over its own support) "
            "or normalize='none' (leave values as provided)."
        )
    logger.info(
        "Normalizing %d map(s) from %s over their common support (%d voxels).",
        len(arrays),
        context,
        n_common,
    )
    normalized = {}
    params = {}
    for target, data in arrays.items():
        normalized[target], mean, sd = _zscore_excluding_zeros(data, stats_mask=mask)
        params[target] = {"mean": mean, "sd": sd}
    return normalized, params


def raw_from_normalized(values: np.ndarray, mean: float, sd: float) -> np.ndarray:
    """Invert :func:`apply_normalization`'s per-target affine transform.

    ``values`` are normalized map values (or samples of them); the result
    is the pre-normalization values, ``values * sd + mean``, with exact
    zeros left at zero because zero is background, not a value (see
    :mod:`lacuna.reference.scoring`) and was never shifted by the transform.

    A degenerate target (``sd == 0``: a map with no variance over the
    normalization domain, which normalization zeroed out) has no
    recoverable raw values and is returned unchanged.
    """
    values = np.asarray(values, dtype=np.float64)
    if sd == 0:
        return values
    result = values * sd + mean
    return np.where(values == 0, 0.0, result)
