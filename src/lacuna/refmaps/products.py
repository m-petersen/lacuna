"""Prepare-time products: per-connectome-subject reference timeseries and
per-streamline endpoint values.

These are the two expensive-to-compute per-lens inputs that ``lacuna prepare
ntf`` precomputes once so ``lacuna run ntf`` never has to touch the raw
connectome or tractogram at analysis time:

- :class:`FunctionalProduct` -- for each connectome subject, a stage-1
  (REACT-descended) timeseries per reference-map target, obtained by
  regressing each timepoint's BOLD pattern onto the set's target maps.
  Consumed by the functional lens together with a subject's lesion
  timeseries via :func:`lacuna.refmaps.scoring.score_functional_temporal`.
- :class:`StructuralProduct` -- for every streamline in a tractogram, the
  reference-map value at each of its two endpoints (already combined via
  ``mean``, the spec default), plus the endpoint voxel coordinates so a
  run-time lesion-streamline intersection can look up the right rows by
  streamline index.

Investigation findings (Task 4, ``docs/superpowers/plans/2026-08-15-fingerprint.md``)
--------------------------------------------------------------------------------------

**scikit-learn.** The ``010-nt-mapping`` port source's ``ace_stage1`` fits
voxels-as-observations OLS via ``sklearn.linear_model.LinearRegression``.
``scikit-learn`` is *not* a declared lacuna dependency (absent from
``dependencies`` in ``pyproject.toml``); it is only present in the dev venv
transitively (e.g. via other packages) and is, separately, already imported
undeclared by
:mod:`lacuna.analysis.functional_network_mapping` (``sklearn.decomposition.PCA``
for the PINI method) -- a pre-existing latent gap this task does not touch.
Per the plan, stage-1 here is reimplemented with :func:`numpy.linalg.lstsq`
instead: for demeaned ``x``/``y``, ``lstsq(x, y)`` produces coefficients
identical to ``LinearRegression(fit_intercept=True).fit(x, y).coef_`` (fitting
an intercept on non-demeaned data is mathematically equivalent to demeaning
and dropping the intercept). No sklearn import is added anywhere in this
module.

**HDF5 connectome batch layout and subject identity.** Read
``src/lacuna/assets/connectomes/functional_io.py`` (the shared batch reader),
``src/lacuna/io/convert.py`` (``gsp1000_to_hdf5``, the writer), and
:class:`~lacuna.analysis.functional_network_mapping.FunctionalNetworkMapping`'s
batch loop (~lines 1284-1382). Each batch ``.h5`` file holds:

- ``timeseries``: ``(n_subjects, n_timepoints, n_voxels)`` float array
- ``mask_indices``: ``(3, n_voxels)`` or ``(n_voxels, 3)`` brain-mask voxel
  coordinates (shared across all batches of one connectome)
- ``mask_affine``: ``(4, 4)`` affine
- attrs including ``mask_shape``

Critically, **no subject-identity field exists anywhere in this schema** --
not a subject ID dataset, not a filename list, nothing. ``gsp1000_to_hdf5``
never persists the source NIfTI filenames it enumerated; the only record of
"which subject is which" is a subject's position: which batch file (sorted
via :func:`~lacuna.assets.connectomes.functional_io.list_connectome_batch_files`)
and which index along the ``timeseries`` array's first axis. FNM's own batch
loop confirms this is sufficient for its purposes: it accumulates streaming
Welford moments across subjects and never needs identity, only that each
batch is iterated in a fixed order.

This module adopts the same positional identity FNM implicitly relies on:
``subject_keys[i] = f"{batch_file.name}::{index_within_batch}"``, assigned
while iterating :func:`list_connectome_batch_files` in its (deterministic,
sorted) order and each batch's ``timeseries`` rows in on-disk order. This key
is stable across two independent passes over the *same* ``connectome_path``
(same file set, same per-file subject order), which is exactly the guarantee
the prepare pass and the future run-time functional lens need to share: both
build ``subject_keys`` the same way from the same connectome, so a lens can
look up "this connectome subject's row" in a :class:`FunctionalProduct` by
recomputing the same key and hard-failing on any mismatch (e.g. a different
``connectome_path``, or one whose batch layout changed underneath it) rather
than silently misaligning subjects.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import nibabel as nib
import numpy as np

from lacuna import __version__
from lacuna.assets.connectomes.functional_io import (
    list_connectome_batch_files,
    read_mask_info,
)
from lacuna.refmaps.errors import RefmapError
from lacuna.refmaps.types import ReferenceMapSet
from lacuna.utils.progress import progress_bar

logger = logging.getLogger(__name__)

PRODUCT_SCHEMA_VERSION = 1
FUNCTIONAL_PRODUCT_FILENAME = "functional_timeseries.h5"
STRUCTURAL_PRODUCT_FILENAME = "structural_endpoints.h5"


# ----------------------------------------------------------------------
# Dataclasses
# ----------------------------------------------------------------------


@dataclass
class FunctionalProduct:
    """Per-connectome-subject stage-1 reference timeseries for one set.

    Parameters
    ----------
    set_name : str
        The reference-map set this product was built from.
    targets : list[str]
        Target names, in the set's insertion order. Column order of
        :attr:`timeseries`' last axis.
    subject_keys : list[str]
        Stable per-connectome-subject identity/order, shared with the
        run-time functional lens -- see the module docstring.
    timeseries : np.ndarray
        Shape ``(n_subjects, n_timepoints, n_targets)``, float32.
    metadata : dict
        Build provenance (connectome path, batch file names, etc.).
    """

    set_name: str
    targets: list[str]
    subject_keys: list[str]
    timeseries: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StructuralProduct:
    """Per-streamline reference-map endpoint values for one set.

    Parameters
    ----------
    set_name : str
        The reference-map set this product was built from.
    targets : list[str]
        Target names, in the set's insertion order. Column order of
        :attr:`endpoint_values`' last axis.
    endpoint_values : np.ndarray
        Shape ``(n_streamlines, n_targets)``, float32. Each entry is the
        mean of the reference-map value at the streamline's start and end
        endpoints (``endpoint_combine="mean"``, the spec default).
    endpoints_start, endpoints_end : np.ndarray
        Shape ``(n_streamlines, 3)``, int. Voxel coordinates of each
        streamline's two endpoints in *this set's* grid (sets may have
        different affines/resolutions, so each product stores its own).
    metadata : dict
        Build provenance (tractogram path, streamline count, etc.).
    """

    set_name: str
    targets: list[str]
    endpoint_values: np.ndarray
    endpoints_start: np.ndarray
    endpoints_end: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------
# Stage-1 (REACT-descended) core, ported from 010-nt-mapping's ace.py
# ----------------------------------------------------------------------


def _stage1_mask(refset_matrix: np.ndarray) -> np.ndarray:
    """Intersection of nonzero voxels across all target rows.

    Ported from the 010-nt-mapping branch's ``compute_stage1_mask``, which
    operated on full 3-D volumes; adapted here to operate directly on the
    ``(n_targets, n_voxels)`` matrix already sampled onto the connectome's
    masked voxel grid, since that is the representation stage-1 needs.

    Returns
    -------
    np.ndarray
        Boolean, shape ``(n_voxels,)``.
    """
    return np.all(refset_matrix != 0, axis=0)


def _stage1_timeseries(
    bold_data: np.ndarray,
    refset_matrix: np.ndarray,
    stage1_mask: np.ndarray,
) -> np.ndarray:
    """Extract a stage-1 target-weighted timeseries from one subject's BOLD.

    Reimplements the 010-nt-mapping branch's ``ace_stage1`` (Dipasquale et
    al., 2019, NeuroImage; REACT) with :func:`numpy.linalg.lstsq` instead of
    ``sklearn.linear_model.LinearRegression`` -- scikit-learn is not a
    lacuna dependency (see module docstring). For demeaned ``x``/``y``,
    ``lstsq`` gives coefficients identical to a fitted-intercept OLS on the
    original (non-demeaned) data.

    At each timepoint, voxels (restricted to *stage1_mask*) are the
    observations and the set's target maps are the predictors: the
    resulting per-timepoint coefficient vector is this subject's stage-1
    timeseries.

    Parameters
    ----------
    bold_data : np.ndarray
        Shape ``(n_timepoints, n_voxels)``, already restricted to the
        connectome's brain-mask voxels (same voxel ordering as
        *refset_matrix*).
    refset_matrix : np.ndarray
        Shape ``(n_targets, n_voxels)``, the set's target maps sampled onto
        the same voxel grid/ordering as *bold_data*.
    stage1_mask : np.ndarray
        Boolean, shape ``(n_voxels,)`` -- voxels to regress over (from
        :func:`_stage1_mask`).

    Returns
    -------
    np.ndarray
        Shape ``(n_timepoints, n_targets)``, float32.
    """
    x = refset_matrix[:, stage1_mask].T.astype(np.float64)  # (n_vox_s1, n_targets)
    y = bold_data[:, stage1_mask].T.astype(np.float64)  # (n_vox_s1, n_timepoints)

    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)

    beta, *_ = np.linalg.lstsq(x, y, rcond=None)  # (n_targets, n_timepoints)
    return beta.T.astype(np.float32)  # (n_timepoints, n_targets)


#: Use the parcel-space fast path only when the design collapses to at most
#: this fraction of its voxels. A voxel-native set collapses to ~1.0 (every
#: voxel is its own group) and gains nothing; an ROI-painted set collapses to
#: n_parcels / n_voxels (~0.003 for 400 parcels over 130k voxels).
_PARCEL_FASTPATH_MAX_FRACTION = 0.5


def _parcel_partition(x_masked: np.ndarray) -> dict[str, np.ndarray] | None:
    """Group stage-1 voxels by identical design row, if that is a big win.

    A set painted from an ROI table is piecewise-constant over its
    parcellation: every target column takes one value per parcel, so the
    stage-1 design has only ``n_parcels`` distinct rows among its ~10^5
    voxels. Voxel-space OLS on such a design is *identical* to parcel-space
    WLS with voxel-count weights -- an algebraic identity, since for
    piecewise-constant regressors

        sum_v (y_v - x_p(v).b)^2
          = sum_p [within-parcel SS] + sum_p n_p (ybar_p - X_p.b)^2

    and the first term does not depend on ``b``. Solving the second form
    costs a 400x22 least squares instead of a 130000x22 one (measured
    2.2-5.7x faster on the real sets, see
    ``docs/explanation/validation-data/roi-vs-voxel-v2.md`` §2.9, agreeing
    with the voxel path to 1.4e-15 relative). It is an
    optimisation, not a method: unweighted parcel regression is a genuinely
    different estimator and is NOT what this does.

    Returns
    -------
    dict or None
        ``None`` when the design does not collapse enough to be worth it
        (any voxel-native set). Otherwise ``{"x", "counts", "order"}``:
        the unique design rows, their voxel counts, and the permutation
        that sorts the stage-1 voxels into contiguous groups.
    """
    n_vox = x_masked.shape[0]
    if n_vox == 0:
        return None
    unique_rows, inverse = np.unique(x_masked, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    n_groups = unique_rows.shape[0]
    if n_groups > _PARCEL_FASTPATH_MAX_FRACTION * n_vox:
        return None
    return {
        "x": unique_rows,
        "counts": np.bincount(inverse, minlength=n_groups).astype(np.float64),
        "order": np.argsort(inverse, kind="stable"),
    }


def _stage1_timeseries_parcel(
    bold_data: np.ndarray,
    partition: dict[str, np.ndarray],
    columns: np.ndarray,
) -> np.ndarray:
    """Stage-1 for a piecewise-constant design, solved in parcel space.

    Returns exactly what :func:`_stage1_timeseries` returns for the same
    inputs (see :func:`_parcel_partition` for why), at the cost of a
    ``(n_parcels, n_targets)`` solve rather than a ``(n_voxels, n_targets)``
    one. *columns* are the stage-1 voxel columns of *bold_data* already
    permuted into contiguous groups, so the masked read and the grouping
    gather are one fancy-index instead of two full-size copies.
    """
    weights = partition["counts"]
    starts = np.concatenate(([0], np.cumsum(weights)[:-1])).astype(np.intp)
    total = float(weights.sum())

    y = bold_data[:, columns].T.astype(np.float64)  # (n_vox_s1, n_timepoints)
    group_sums = np.add.reduceat(y, starts, axis=0)  # (n_groups, n_timepoints)
    del y
    y_bar = group_sums / weights[:, None]

    # Weighted centring: the voxel-space mean of a piecewise-constant column
    # IS the voxel-count-weighted mean of its parcel values.
    x_c = partition["x"] - (weights @ partition["x"]) / total
    y_c = y_bar - (weights @ y_bar) / total

    sqrt_w = np.sqrt(weights)[:, None]
    beta, *_ = np.linalg.lstsq(x_c * sqrt_w, y_c * sqrt_w, rcond=None)
    return beta.T.astype(np.float32)  # (n_timepoints, n_targets)


def _refset_matrix_on_grid(
    refset: ReferenceMapSet,
    mask_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    mask_affine: np.ndarray,
    mask_shape: tuple[int, int, int],
) -> np.ndarray:
    """Sample a set's target maps at the connectome's masked voxel coordinates.

    Resamples the set onto the connectome grid first if its affine/shape
    differ. Indexing with *mask_indices* (rather than building an
    equivalent boolean mask and using fancy-indexing via
    :meth:`ReferenceMapSet.to_matrix`) guarantees the exact same voxel
    ordering the connectome's ``timeseries`` dataset uses, since that
    dataset was itself populated via ``data[in_mask_indices]`` at
    conversion time (see ``lacuna.io.convert.gsp1000_to_hdf5``).

    Returns
    -------
    np.ndarray
        Shape ``(n_targets, n_voxels)``, float64.
    """
    reference_img = refset.get_map(refset.targets[0])
    needs_resample = reference_img.shape != tuple(mask_shape) or not np.allclose(
        reference_img.affine, mask_affine, atol=1e-3
    )
    working_set = refset.resample_to(mask_affine, mask_shape) if needs_resample else refset

    rows = []
    for target in working_set.targets:
        data = np.asarray(working_set.get_map(target).dataobj)
        rows.append(data[mask_indices[0], mask_indices[1], mask_indices[2]].astype(np.float64))
    return np.vstack(rows)


_VIF_WARN_THRESHOLD = 10.0

#: Companion threshold on the CORRELATION-matrix condition number. Unlike
#: ``cond(X^T X)``, this is scale-invariant, and ~100 is the level that
#: accompanies per-target VIFs in the tens (the ``_VIF_WARN_THRESHOLD``
#: regime). VIF stays the primary signal; this catches designs whose
#: collinearity is spread across many targets rather than concentrated in a
#: few, where no single VIF need cross its threshold.
_CORR_COND_WARN_THRESHOLD = 100.0


def _check_stage1_collinearity(
    set_name: str, targets: list[str], refset_matrix: np.ndarray, stage1_mask: np.ndarray
) -> dict[str, Any]:
    """Warn on high collinearity; hard-fail on a rank-deficient stage-1 design.

    Descended from the 010-nt-mapping branch's inline collinearity check in
    ``compute_ace_atlas`` (``git show 010-nt-mapping:src/lacuna/atlas/ace.py``),
    which warned when ``cond(X^T X)`` exceeded 1000.

    Rank deficiency matters more here than in the NT branch: ROI-painted
    sets have a voxel-matrix rank bounded by the number of distinct parcels
    (every target column is piecewise-constant over the same partition of
    voxels), so a table with more target columns than parcels is
    *guaranteed* rank-deficient -- ``lstsq`` would silently return a
    minimum-norm solution with no meaningful per-target interpretation. That
    case is a hard failure, not a warning.

    Short of that, the primary diagnostic is the **per-target variance
    inflation factor (VIF)**, because it is scale-invariant: it is computed
    from the correlation matrix, so rescaling a target map cannot change it.
    ``cond(X^T X)`` is not, and that is not a theoretical concern -- in the
    ROI-vs-voxel experiment
    (``docs/explanation/validation-data/roi-vs-voxel-v2.md`` §2.8) two
    designs that were per-target affine transforms of each other, hence
    statistically identical with *identical* VIFs, had condition numbers
    differing by 4.6x (465.5 vs 2164.6), and the old ``cond > 1000`` warning
    fired on the better-conditioned arm. That warning is gone. The condition
    number reported and thresholded here is that of the **correlation**
    matrix, which is scale-free and consistent with the VIF rule (a
    correlation-matrix condition number above ~100 accompanies VIFs in the
    tens); it is a companion signal only, and VIF remains primary.

    Both hard-failure checks run on the **column-centred** design, because
    that is what the solver actually sees: :func:`_stage1_timeseries` (and its
    parcel-space twin) demeans every column before ``lstsq``. Checking the
    uncentred matrix instead lets a *constant* target column look full-rank --
    it is rank-1 on its own, but contributes nothing once centred -- and that
    column then reaches :func:`numpy.corrcoef` as a zero-variance divide,
    producing a NaN row that ``np.linalg.inv`` accepts silently (so the VIF
    comparisons below quietly do nothing) until ``np.linalg.cond`` finally
    dies with a bare ``LinAlgError: SVD did not converge``, naming neither the
    set nor the target. Zero-variance columns are therefore detected up front
    and reported by name, before the correlation matrix is formed.

    Parameters
    ----------
    set_name : str
        Named in the warning/error for actionability.
    targets : list[str]
        Target names, same order as *refset_matrix*'s rows.
    refset_matrix : np.ndarray
        Shape ``(n_targets, n_voxels)``.
    stage1_mask : np.ndarray
        Boolean, shape ``(n_voxels,)``.

    Returns
    -------
    dict
        ``{"vif": dict[str, float], "max_vif": float, "condition_number": float}``
        -- diagnostics to persist on the resulting product's metadata.
        ``condition_number`` is that of the design's CORRELATION matrix
        (scale-invariant), not of ``X^T X``.

    Raises
    ------
    RefmapError
        If any target map is constant over the stage-1 mask (zero variance,
        hence no contribution to the regression and an undefined VIF), if the
        centred stage-1 design matrix is exactly rank-deficient
        (``matrix_rank < n_targets``), or if its correlation matrix is
        numerically singular (targets collinear to the point that VIF is
        undefined -- effectively the same failure mode by a different
        route).
    """
    x_check = refset_matrix[:, stage1_mask].T  # (n_vox_s1, n_targets)
    n_targets = x_check.shape[1]

    # Centre first: this is the design the solver sees (see docstring).
    x_check = x_check - x_check.mean(axis=0, keepdims=True)

    constant = [t for t, sd in zip(targets, x_check.std(axis=0), strict=True) if sd == 0.0]
    if constant:
        raise RefmapError(
            f"Set '{set_name}': target map(s) {', '.join(constant)} are constant "
            "over the stage-1 mask (the intersection of all target maps' nonzero "
            "support within the connectome mask), so they carry no variance for "
            "the stage-1 regression to fit and their variance inflation factors "
            "are undefined. A constant map contributes nothing to the "
            "fingerprint: remove it from the set and rebuild "
            "('lacuna prepare ntf --overwrite'), or check the map for a masking "
            "or resampling error that flattened it."
        )

    rank = int(np.linalg.matrix_rank(x_check))
    if rank < n_targets:
        raise RefmapError(
            f"Set '{set_name}': stage-1 regressor matrix is rank-deficient "
            f"(rank {rank} < {n_targets} targets) within the connectome mask, "
            "after the column-centring the stage-1 solver applies. "
            "This happens when target maps are exact linear combinations of "
            "each other -- e.g. an ROI table with more targets than parcels. "
            "Betas from a rank-deficient design are not meaningful; reduce "
            "the target set or review map construction."
        )

    if n_targets < 2:
        # VIF measures collinearity with OTHER targets; with a single
        # target there is nothing to be collinear with, so it is
        # trivially 1.0 (R^2 = 0) and np.corrcoef's degenerate
        # single-column case (division by zero -> NaN) never comes up.
        # A 1x1 correlation matrix is [[1.0]], condition number 1.0.
        vif = {targets[0]: 1.0}
        corr = np.ones((1, 1))
        cond = 1.0
    else:
        corr = np.corrcoef(x_check, rowvar=False)
        try:
            inv_corr = np.linalg.inv(corr)
        except np.linalg.LinAlgError as exc:
            raise RefmapError(
                f"Set '{set_name}': stage-1 regressor correlation matrix is "
                "numerically singular, even though voxel-space rank "
                f"({rank}) is nominally full ({n_targets} targets). This means "
                "variance inflation factors are undefined -- targets are "
                "collinear to the point of exact linear dependence. Betas from "
                "such a design are not meaningful; reduce the target set or "
                "review map construction."
            ) from exc
        vif = {t: float(v) for t, v in zip(targets, np.diag(inv_corr), strict=True)}
        cond = float(np.linalg.cond(corr))

    max_vif = max(vif.values())
    median_vif = float(np.median(list(vif.values())))

    logger.info(
        "Set '%s': stage-1 collinearity summary -- max VIF %.2f, median VIF "
        "%.2f, correlation-matrix condition number %.1f.",
        set_name,
        max_vif,
        median_vif,
        cond,
    )

    offenders = sorted(
        ((t, v) for t, v in vif.items() if v > _VIF_WARN_THRESHOLD),
        key=lambda kv: kv[1],
        reverse=True,
    )
    if offenders:
        abs_corr = np.abs(corr)
        np.fill_diagonal(abs_corr, 0.0)
        i, j = np.unravel_index(np.argmax(abs_corr), abs_corr.shape)
        offender_str = ", ".join(f"{t}={v:.1f}" for t, v in offenders)
        logger.warning(
            "Set '%s': %d target(s) with high collinearity (VIF > %.0f): %s. "
            "Worst correlated pair: %s vs %s (r=%.3f). Partial betas for "
            "these targets are conditional on strongly overlapping maps; "
            "consider a curated hypothesis-driven subset.",
            set_name,
            len(offenders),
            _VIF_WARN_THRESHOLD,
            offender_str,
            targets[i],
            targets[j],
            float(corr[i, j]),
        )

    if cond > _CORR_COND_WARN_THRESHOLD:
        logger.warning(
            "Set '%s': stage-1 design correlation matrix is ill-conditioned "
            "(condition number %.1f > %.0f). This is the scale-free companion "
            "to the per-target VIF check (max VIF %.1f): the target maps span "
            "fewer effective directions than there are targets. Consider a "
            "curated hypothesis-driven subset.",
            set_name,
            cond,
            _CORR_COND_WARN_THRESHOLD,
            max_vif,
        )

    return {"vif": vif, "max_vif": max_vif, "condition_number": cond}


def subject_key(batch_file: str | Path, index: int) -> str:
    """The stable per-connectome-subject identity for one (batch file, position).

    Single source of truth for the ``subject_keys`` contract documented in
    the module docstring, shared by :func:`build_functional_product` and
    (at run time) the functional fingerprint lens -- both must derive the
    same key for the same connectome position, so this is the one place
    that format string lives.
    """
    return f"{Path(batch_file).name}::{index}"


def iter_connectome_subject_keys(connectome_path: str | Path) -> Iterator[str]:
    """Yield ``subject_keys`` for *connectome_path* in prepare-pass order.

    Reads only each batch file's ``timeseries`` shape (not the data itself),
    so this is cheap to call independently of a full product build. The
    run-time functional lens uses this to recompute the exact subject-key
    sequence a :class:`FunctionalProduct` was built with, to validate its
    own connectome iteration lines up before indexing into the product by
    subject key.
    """
    for bf in list_connectome_batch_files(connectome_path):
        with h5py.File(bf, "r") as hf:
            n_subjects = hf["timeseries"].shape[0]
        for i in range(n_subjects):
            yield subject_key(bf, i)


def read_batch_timeseries(path: Path) -> np.ndarray:
    """Read the ``timeseries`` dataset of one connectome batch file.

    The single I/O choke point for connectome batch reads, shared by the
    prepare-time product build and by the run-time functional fingerprint
    lens. Both are expected to read each batch file exactly once per pass
    regardless of how many reference-map sets (or lesions) they process, and
    routing every read through here lets tests assert that by monkeypatching
    one function.
    """
    with h5py.File(path, "r") as hf:
        return hf["timeseries"][:]


# ----------------------------------------------------------------------
# Functional product: build / save / load
# ----------------------------------------------------------------------


def _validate_sets(sets: list[ReferenceMapSet]) -> None:
    if not sets:
        raise RefmapError("At least one reference-map set is required.")
    names = [s.name for s in sets]
    if len(set(names)) != len(names):
        raise RefmapError(f"Duplicate reference-map set names: {sorted(names)}")


def build_functional_product(
    sets: list[ReferenceMapSet],
    connectome_path: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    verbose: bool = False,
) -> dict[str, FunctionalProduct]:
    """Build stage-1 reference timeseries for every set in ONE connectome pass.

    Iterates connectome batches exactly once regardless of how many *sets*
    are given: for each subject, every set's stage-1 timeseries is computed
    from that subject's already-in-memory BOLD before moving to the next
    subject (``for subject: for set:``). Per-set outputs are independent --
    preparing set A alone or alongside other sets yields identical A output
    (the set-as-model-boundary rule: each set's stage-1 regression only
    involves its own target maps).

    Parameters
    ----------
    sets : list[ReferenceMapSet]
        Sets to build products for. Names must be unique.
    connectome_path : str or Path
        A single HDF5 batch file or a directory of them (see
        :func:`~lacuna.assets.connectomes.functional_io.list_connectome_batch_files`).
    output_dir : str or Path
        Product root; each set's product is written to
        ``<output_dir>/sets/<name>/functional_timeseries.h5``.
    overwrite : bool
        If False (default), raise ``FileExistsError`` when a product file
        already exists for any set (checked up front, before the
        connectome pass).
    verbose : bool
        Log per-batch progress.

    Returns
    -------
    dict[str, FunctionalProduct]
        Keyed by set name.

    Raises
    ------
    RefmapError
        If *sets* is empty, has duplicate names, a set's stage-1 mask
        (intersection of nonzero voxels across its target maps, within the
        connectome mask) is empty, or a set's stage-1 regressor matrix is
        exactly rank-deficient (see :func:`_check_stage1_collinearity`).
    FileExistsError
        If an output file exists and *overwrite* is False.
    """
    _validate_sets(sets)
    connectome_path = Path(connectome_path)
    output_dir = Path(output_dir)

    output_paths = {s.name: _functional_product_path(output_dir, s.name) for s in sets}
    if not overwrite:
        for name, path in output_paths.items():
            if path.exists():
                raise FileExistsError(
                    f"Functional product already exists for set '{name}': {path}. "
                    "Pass overwrite=True to replace."
                )

    batch_files = list_connectome_batch_files(connectome_path)
    mask_info = read_mask_info(batch_files[0])
    mask_indices = mask_info["mask_indices"]
    mask_affine = mask_info["mask_affine"]
    mask_shape = mask_info["mask_shape"]

    prepared: list[dict[str, Any]] = []
    for refset in sets:
        matrix = _refset_matrix_on_grid(refset, mask_indices, mask_affine, mask_shape)
        mask1 = _stage1_mask(matrix)
        if not mask1.any():
            raise RefmapError(
                f"Set '{refset.name}': stage-1 mask is empty (no voxel is nonzero across "
                "all target maps within the connectome mask)."
            )
        collinearity = _check_stage1_collinearity(refset.name, refset.targets, matrix, mask1)
        partition = _parcel_partition(matrix[:, mask1].T)
        columns = None
        if partition is not None:
            columns = np.flatnonzero(mask1)[partition["order"]]
            logger.info(
                "Set '%s': stage-1 design is piecewise-constant over %d group(s) "
                "of %d voxel(s); solving in parcel space (identical result, "
                "smaller solve).",
                refset.name,
                partition["x"].shape[0],
                int(mask1.sum()),
            )
        prepared.append(
            {
                "refset": refset,
                "matrix": matrix,
                "mask1": mask1,
                "rows": [],
                "collinearity": collinearity,
                "partition": partition,
                "columns": columns,
            }
        )

    subject_keys: list[str] = []
    set_label = ", ".join(s.name for s in sets)
    batch_iter = progress_bar(
        batch_files,
        desc=f"Stage-1 timeseries [{set_label}]",
        unit="batch",
        total=len(batch_files),
    )
    for batch_idx, bf in enumerate(batch_iter):
        if verbose:
            logger.info(
                "Reading connectome batch %d/%d: %s", batch_idx + 1, len(batch_files), bf.name
            )
        batch_ts = read_batch_timeseries(bf)  # (n_subjects, n_timepoints, n_voxels)
        n_subjects = batch_ts.shape[0]
        for i in range(n_subjects):
            subject_keys.append(subject_key(bf, i))
            bold = batch_ts[i]  # (n_timepoints, n_voxels)
            for item in prepared:
                if item["partition"] is not None:
                    ts = _stage1_timeseries_parcel(bold, item["partition"], item["columns"])
                else:
                    ts = _stage1_timeseries(bold, item["matrix"], item["mask1"])
                item["rows"].append(ts)
        del batch_ts

    if not subject_keys:
        raise RefmapError(f"Connectome at {connectome_path} yielded zero subjects.")

    created_at = datetime.now(timezone.utc).isoformat()
    products: dict[str, FunctionalProduct] = {}
    for item in prepared:
        refset: ReferenceMapSet = item["refset"]
        stacked = np.stack(item["rows"], axis=0).astype(np.float32)  # (n_sub, T, k)
        collinearity = item["collinearity"]
        prod = FunctionalProduct(
            set_name=refset.name,
            targets=list(refset.targets),
            subject_keys=list(subject_keys),
            timeseries=stacked,
            metadata={
                "connectome_path": str(connectome_path),
                "batch_files": [bf.name for bf in batch_files],
                "n_subjects": len(subject_keys),
                "n_timepoints": int(stacked.shape[1]),
                "method": "stage1_ols",
                "created_at": created_at,
                "lacuna_version": __version__,
                "vif": collinearity["vif"],
                "max_vif": collinearity["max_vif"],
                "condition_number": collinearity["condition_number"],
            },
        )
        save_functional_product(prod, output_dir, overwrite=True)
        products[refset.name] = prod

    return products


def _functional_product_path(output_dir: str | Path, set_name: str) -> Path:
    return Path(output_dir) / "sets" / set_name / FUNCTIONAL_PRODUCT_FILENAME


def save_functional_product(
    prod: FunctionalProduct,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Save a :class:`FunctionalProduct` under ``<output_dir>/sets/<name>/``."""
    path = _functional_product_path(output_dir, prod.set_name)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {path}. Pass overwrite=True to replace.")
    path.parent.mkdir(parents=True, exist_ok=True)

    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as hf:
        hf.create_dataset(
            "timeseries",
            data=prod.timeseries.astype(np.float32),
            compression="gzip",
            compression_opts=4,
        )
        hf.create_dataset("targets", data=np.array(prod.targets, dtype=object), dtype=str_dtype)
        hf.create_dataset(
            "subject_keys", data=np.array(prod.subject_keys, dtype=object), dtype=str_dtype
        )
        hf.attrs["set_name"] = prod.set_name
        hf.attrs["schema_version"] = PRODUCT_SCHEMA_VERSION
        hf.attrs["lacuna_version"] = __version__
        hf.attrs["metadata"] = json.dumps(prod.metadata)
    return path


def load_functional_product(output_dir: str | Path, set_name: str) -> FunctionalProduct:
    """Load a :class:`FunctionalProduct` from ``<output_dir>/sets/<name>/``."""
    path = _functional_product_path(output_dir, set_name)
    if not path.exists():
        raise RefmapError(f"No functional product found for set '{set_name}' at {path}.")

    with h5py.File(path, "r") as hf:
        schema_version = int(hf.attrs.get("schema_version", -1))
        if schema_version != PRODUCT_SCHEMA_VERSION:
            raise RefmapError(
                f"Unsupported functional product schema_version {schema_version!r} at "
                f"{path} (expected {PRODUCT_SCHEMA_VERSION})."
            )
        timeseries = hf["timeseries"][:]
        targets = _decode_strings(hf["targets"][:])
        subject_keys = _decode_strings(hf["subject_keys"][:])
        metadata = json.loads(hf.attrs.get("metadata", "{}"))

    return FunctionalProduct(
        set_name=set_name,
        targets=targets,
        subject_keys=subject_keys,
        timeseries=timeseries,
        metadata=metadata,
    )


# ----------------------------------------------------------------------
# Structural product: build / save / load
# ----------------------------------------------------------------------


def _mm_to_voxel(
    points_mm: np.ndarray, affine: np.ndarray, shape: tuple[int, int, int]
) -> np.ndarray:
    """Map world-mm coordinates to nearest-voxel integer indices, clipped to *shape*."""
    if len(points_mm) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    voxel = nib.affines.apply_affine(np.linalg.inv(affine), points_mm)
    voxel = np.round(voxel).astype(np.int64)
    upper = np.array(shape, dtype=np.int64) - 1
    return np.clip(voxel, 0, upper)


def build_structural_product(
    sets: list[ReferenceMapSet],
    tractogram_path: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, StructuralProduct]:
    """Build per-streamline reference-map endpoint values for every set.

    Loads *tractogram_path* once; for each set, endpoint mm-coordinates are
    mapped to that set's own voxel grid (sets may differ in resolution),
    and each target map is sampled at both endpoints. The two endpoint
    values are combined with ``mean`` (the spec default for
    ``endpoint_combine``) and stored per streamline, alongside the endpoint
    voxel coordinates, so a run-time lesion-streamline intersection can
    select rows by streamline index without re-reading the tractogram.

    Parameters
    ----------
    sets : list[ReferenceMapSet]
        Sets to build products for. Names must be unique.
    tractogram_path : str or Path
        Path to a ``.tck`` (or other nibabel-readable) tractogram.
    output_dir : str or Path
        Product root; each set's product is written to
        ``<output_dir>/sets/<name>/structural_endpoints.h5``.
    overwrite : bool
        If False (default), raise ``FileExistsError`` when a product file
        already exists for any set.

    Returns
    -------
    dict[str, StructuralProduct]
        Keyed by set name.
    """
    _validate_sets(sets)
    tractogram_path = Path(tractogram_path)
    output_dir = Path(output_dir)

    output_paths = {s.name: _structural_product_path(output_dir, s.name) for s in sets}
    if not overwrite:
        for name, path in output_paths.items():
            if path.exists():
                raise FileExistsError(
                    f"Structural product already exists for set '{name}': {path}. "
                    "Pass overwrite=True to replace."
                )

    tractogram = nib.streamlines.load(str(tractogram_path))
    streamlines = tractogram.streamlines
    n_streamlines = len(streamlines)
    if n_streamlines:
        starts_mm = np.asarray([s[0] for s in streamlines], dtype=np.float64)
        ends_mm = np.asarray([s[-1] for s in streamlines], dtype=np.float64)
    else:
        starts_mm = np.zeros((0, 3))
        ends_mm = np.zeros((0, 3))

    created_at = datetime.now(timezone.utc).isoformat()
    products: dict[str, StructuralProduct] = {}
    for refset in sets:
        reference_img = refset.get_map(refset.targets[0])
        affine = reference_img.affine
        shape = reference_img.shape

        starts_vox = _mm_to_voxel(starts_mm, affine, shape)
        ends_vox = _mm_to_voxel(ends_mm, affine, shape)

        n_targets = len(refset.targets)
        endpoint_values = np.zeros((n_streamlines, n_targets), dtype=np.float32)
        target_iter = progress_bar(
            list(enumerate(refset.targets)),
            desc=f"Endpoint values [{refset.name}]",
            unit="target",
            total=n_targets,
        )
        for t_idx, target in target_iter:
            data = np.asarray(refset.get_map(target).dataobj)
            val_start = data[starts_vox[:, 0], starts_vox[:, 1], starts_vox[:, 2]]
            val_end = data[ends_vox[:, 0], ends_vox[:, 1], ends_vox[:, 2]]
            endpoint_values[:, t_idx] = (val_start + val_end) / 2.0

        prod = StructuralProduct(
            set_name=refset.name,
            targets=list(refset.targets),
            endpoint_values=endpoint_values,
            endpoints_start=starts_vox,
            endpoints_end=ends_vox,
            metadata={
                "tractogram_path": str(tractogram_path),
                "n_streamlines": n_streamlines,
                "endpoint_combine": "mean",
                "created_at": created_at,
                "lacuna_version": __version__,
            },
        )
        save_structural_product(prod, output_dir, overwrite=True)
        products[refset.name] = prod

    return products


def _structural_product_path(output_dir: str | Path, set_name: str) -> Path:
    return Path(output_dir) / "sets" / set_name / STRUCTURAL_PRODUCT_FILENAME


def save_structural_product(
    prod: StructuralProduct,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Save a :class:`StructuralProduct` under ``<output_dir>/sets/<name>/``."""
    path = _structural_product_path(output_dir, prod.set_name)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {path}. Pass overwrite=True to replace.")
    path.parent.mkdir(parents=True, exist_ok=True)

    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as hf:
        hf.create_dataset(
            "endpoint_values",
            data=prod.endpoint_values.astype(np.float32),
            compression="gzip",
            compression_opts=4,
        )
        hf.create_dataset("endpoints_start", data=prod.endpoints_start.astype(np.int32))
        hf.create_dataset("endpoints_end", data=prod.endpoints_end.astype(np.int32))
        hf.create_dataset("targets", data=np.array(prod.targets, dtype=object), dtype=str_dtype)
        hf.attrs["set_name"] = prod.set_name
        hf.attrs["schema_version"] = PRODUCT_SCHEMA_VERSION
        hf.attrs["lacuna_version"] = __version__
        hf.attrs["metadata"] = json.dumps(prod.metadata)
    return path


def load_structural_product(output_dir: str | Path, set_name: str) -> StructuralProduct:
    """Load a :class:`StructuralProduct` from ``<output_dir>/sets/<name>/``."""
    path = _structural_product_path(output_dir, set_name)
    if not path.exists():
        raise RefmapError(f"No structural product found for set '{set_name}' at {path}.")

    with h5py.File(path, "r") as hf:
        schema_version = int(hf.attrs.get("schema_version", -1))
        if schema_version != PRODUCT_SCHEMA_VERSION:
            raise RefmapError(
                f"Unsupported structural product schema_version {schema_version!r} at "
                f"{path} (expected {PRODUCT_SCHEMA_VERSION})."
            )
        endpoint_values = hf["endpoint_values"][:]
        endpoints_start = hf["endpoints_start"][:]
        endpoints_end = hf["endpoints_end"][:]
        targets = _decode_strings(hf["targets"][:])
        metadata = json.loads(hf.attrs.get("metadata", "{}"))

    return StructuralProduct(
        set_name=set_name,
        targets=targets,
        endpoint_values=endpoint_values,
        endpoints_start=endpoints_start,
        endpoints_end=endpoints_end,
        metadata=metadata,
    )


# ----------------------------------------------------------------------
# Shared
# ----------------------------------------------------------------------


def _decode_strings(arr: np.ndarray) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in arr]


def list_sets(output_dir: str | Path) -> list[str]:
    """List reference-map set names present under ``<output_dir>/sets/``."""
    sets_dir = Path(output_dir) / "sets"
    if not sets_dir.exists():
        return []
    return sorted(p.name for p in sets_dir.iterdir() if p.is_dir())
