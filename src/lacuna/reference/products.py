"""Prepare-time products: per-connectome-subject reference timeseries and
per-streamline endpoint values.

These are the two expensive-to-compute per-lens inputs that ``lacuna prepare
ntf`` precomputes once so ``lacuna run ntf`` never has to touch the raw
connectome or tractogram at analysis time:

- :class:`FunctionalProduct` -- for each connectome subject, a stage-1
  timeseries per reference-map target, obtained by correlating each
  timepoint's BOLD pattern with that target's map ALONE. Each target is
  modelled independently; adding or removing targets cannot change another
  target's timeseries.
  Consumed by the functional lens together with a subject's lesion
  timeseries, from which the per-target functional network maps are built.
- :class:`StructuralProduct` -- for every streamline in a tractogram, the
  RAW (pre-normalization) reference-map value at each of its two endpoints,
  kept separate, plus the set's per-target normalization parameters and the
  endpoint voxel coordinates so a run-time lesion-streamline intersection
  can look up the right rows by streamline index and apply any endpoint
  combination rule. See :class:`StructuralProduct` for why raw values,
  rather than one combined number, are what gets stored.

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
import tempfile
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
from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.types import ReferenceMapSet
from lacuna.utils.progress import progress_bar

logger = logging.getLogger(__name__)

#: v2 holds UNIVARIATE per-target spatial correlations; v1 held jointly
#: fitted regression coefficients, a different quantity entirely.
#:
#: Schema versions are per product, not shared: the two products change for
#: unrelated reasons and a bump forces a rebuild of that product only. That
#: matters here -- the functional product costs a full connectome pass
#: (hours for GSP1000), and a structural-only change must not invalidate it.
FUNCTIONAL_PRODUCT_SCHEMA_VERSION = 2
#: v2 stores RAW per-endpoint values plus the set's normalization parameters
#: (v1 stored the mean of the two ALREADY-normalized endpoint values).
STRUCTURAL_PRODUCT_SCHEMA_VERSION = 2
FUNCTIONAL_PRODUCT_FILENAME = "functional_timeseries.h5"
STRUCTURAL_PRODUCT_FILENAME = "structural_endpoints.h5"

#: Endpoint combination rules a :class:`StructuralProduct` can serve.
#: ``product`` (the default) is the Koch-style rule; ``mean`` is the
#: historical behaviour, kept available for comparison.
ENDPOINT_COMBINE_CHOICES = ("product", "mean")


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
    """Per-streamline RAW reference-map endpoint values for one set.

    **Why raw, and why both endpoints.** Reference-map sets are normalized
    (z-scored over the set's common support by default), and this product
    used to store the *mean of the two already-normalized endpoint values*
    -- one number per streamline and target. That is lossless for the
    ``mean`` combination rule, which is an affine function of the two
    endpoints and therefore commutes with the per-target z-transform, but
    it destroys any rule that is not. The planned Koch-style ``product``
    rule (Koch et al., Brain 2025, doi:10.1093/brain/awaf185) multiplies
    the two endpoints' RAW, non-negative densities and z-transforms the
    resulting per-streamline weights afterwards; multiplying z-scores
    instead would score a streamline joining two receptor-POOR regions
    (two large negatives) exactly like one joining two rich regions.

    So the raw per-endpoint values are stored, both endpoints kept
    separate, together with the set's per-target normalization parameters
    -- everything any combination rule needs, applied at run time by
    :meth:`combined_values`. Storage roughly doubles (``n_streamlines x 2 x
    n_targets`` instead of ``n_streamlines x n_targets``); that is
    accepted as the price of not baking one combination rule into the
    prepare step.

    Parameters
    ----------
    set_name : str
        The reference-map set this product was built from.
    targets : list[str]
        Target names, in the set's insertion order. Last-axis order of
        :attr:`endpoint_values_raw`.
    endpoint_values_raw : np.ndarray
        Shape ``(n_streamlines, 2, n_targets)``, float32. Axis 1 is
        ``(start, end)``. Values are PRE-normalization (raw map units);
        exact zeros mean "outside this target's support" (background --
        see :mod:`lacuna.reference.scoring`).
    normalization_mean, normalization_sd : np.ndarray
        Shape ``(n_targets,)``, float64: the per-target mean/SD the set's
        normalization domain applied (see
        :func:`lacuna.reference.normalization.apply_normalization`). Applying
        them to a combined raw value reproduces the normalized scale the
        focal and functional lenses live on. ``sd == 0`` marks a degenerate
        target that normalization zeroed out.
    endpoints_start, endpoints_end : np.ndarray
        Shape ``(n_streamlines, 3)``, int. Voxel coordinates of each
        streamline's two endpoints in *this set's* grid (sets may have
        different affines/resolutions, so each product stores its own).
    metadata : dict
        Build provenance (tractogram path, streamline count, etc.).
    """

    set_name: str
    targets: list[str]
    endpoint_values_raw: np.ndarray
    normalization_mean: np.ndarray
    normalization_sd: np.ndarray
    endpoints_start: np.ndarray
    endpoints_end: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    _combined_cache: dict[str, np.ndarray] = field(default_factory=dict, repr=False, compare=False)
    _product_stats_cache: dict[str, dict[str, float]] | None = field(
        default=None, repr=False, compare=False
    )

    def combined_values(self, combine: str = "product") -> np.ndarray:
        """Per-streamline per-target values under an endpoint combination rule.

        Parameters
        ----------
        combine : {"product", "mean"}
            ``"product"`` (default): the Koch-style rule (Koch et al.,
            Brain 2025, doi:10.1093/brain/awaf185, validated empirically
            against their shipped per-streamline weights): multiply the two
            RAW endpoint values, then z-score the resulting per-streamline
            weights across the whole tractogram. Working on raw values is
            essential -- multiplying z-scores would score a streamline
            joining two receptor-POOR regions (two large negatives) exactly
            like one joining two rich regions. An endpoint outside a
            target's support has raw value 0, so its streamline's weight is
            the distribution's hard floor: absent, not average. (Koch's
            further ``Percent = Z - min(Z)`` shift is deliberately not
            reproduced: it is set by a single streamline out of millions.)

            ``"mean"``: put both endpoints back on the set's normalized
            scale and average them -- the historical behaviour, kept for
            comparison. It is spelled out per endpoint rather than "average
            the raw values, then normalize", because the two differ whenever
            one endpoint falls outside a target's support: there the raw
            value is exactly 0 (background, not a measurement), and the
            set's own transform leaves it at 0 on the normalized scale
            rather than mapping it to ``-mean/sd``. Unavailable for sets
            that store densities directly (``metadata["density_source"] ==
            "stored"``): such sets have no per-target affine to invert, so
            re-normalizing would silently return raw averages under a
            normalized name -- use ``"product"`` instead.

        Returns
        -------
        np.ndarray
            Shape ``(n_streamlines, n_targets)``, float32. Cached per rule:
            a cohort run asks for the same rule once per subject and set.
        """
        if combine not in ENDPOINT_COMBINE_CHOICES:
            raise ReferenceSetError(
                f"Unknown endpoint_combine {combine!r}; expected one of "
                f"{', '.join(repr(c) for c in ENDPOINT_COMBINE_CHOICES)}."
            )
        if combine == "mean" and self.metadata.get("density_source") == "stored":
            raise ReferenceSetError(
                f"combine='mean' puts both endpoints back on the set's normalized "
                f"scale, but '{self.set_name}' has a stored density profile and no "
                f"per-target affine to invert. Use combine='product'."
            )
        cached = self._combined_cache.get(combine)
        if cached is not None:
            return cached

        raw = self.endpoint_values_raw
        n_streamlines, _, n_targets = raw.shape
        values = np.zeros((n_streamlines, n_targets), dtype=np.float32)
        # Per target, not one big (n, 2, k) float64 temporary: a whole-brain
        # tractogram has millions of streamlines and the float64 intermediate
        # would be several GB.
        if combine == "product":
            stats = self.product_weight_stats()
            for j, target in enumerate(self.targets):
                if not np.any(raw[:, :, j]):
                    # Target absent from the atlas at every endpoint -- a
                    # declared-empty gene set, say. NaN, not 0: these are
                    # z-scored weights, so 0 IS the tractogram mean and would
                    # rank an absent target as a perfectly ordinary one. The
                    # focal and functional lenses already score it NaN.
                    values[:, j] = np.nan
                    continue
                sd_w = stats["sd"][target]
                if sd_w == 0 or n_streamlines == 0:
                    # Present but degenerate: every streamline has the same
                    # weight, so each sits exactly at the mean. 0 is right here.
                    continue
                w = raw[:, 0, j].astype(np.float64) * raw[:, 1, j].astype(np.float64)
                values[:, j] = ((w - stats["mean"][target]) / sd_w).astype(np.float32)
        else:
            for j in range(n_targets):
                if not np.any(raw[:, :, j]):
                    values[:, j] = np.nan  # absent target; see the product branch
                    continue
                sd = float(self.normalization_sd[j])
                if sd <= 0:
                    continue  # degenerate target: its normalized map is all zeros
                mean = float(self.normalization_mean[j])
                start = self._to_normalized(raw[:, 0, j], mean, sd)
                end = self._to_normalized(raw[:, 1, j], mean, sd)
                values[:, j] = ((start + end) / 2.0).astype(np.float32)
        self._combined_cache[combine] = values
        return values

    def streamline_hemispheres(self, affine: np.ndarray) -> dict[str, np.ndarray]:
        """Boolean masks splitting streamlines into left / right / inter.

        A streamline has TWO endpoints, so unlike a voxel it need not belong
        to one hemisphere: in the dTOR tractogram 16.8% of streamlines are
        interhemispheric. That is far too many to drop (they are exactly the
        commissural system) and counting them on both sides would make the
        two shares sum past the whole, so they get their own category and
        the three partition the tractogram exactly.

        Hemisphere is the sign of the endpoint's world x, MNI putting the
        midline at 0; a streamline with an endpoint exactly on the midline
        is counted as interhemispheric rather than silently assigned.
        """
        world_x = (
            affine[0, 0] * self.endpoints_start[:, 0]
            + affine[0, 1] * self.endpoints_start[:, 1]
            + affine[0, 2] * self.endpoints_start[:, 2]
            + affine[0, 3]
        )
        world_x_end = (
            affine[0, 0] * self.endpoints_end[:, 0]
            + affine[0, 1] * self.endpoints_end[:, 1]
            + affine[0, 2] * self.endpoints_end[:, 2]
            + affine[0, 3]
        )
        left = (world_x < 0) & (world_x_end < 0)
        right = (world_x > 0) & (world_x_end > 0)
        return {"left": left, "right": right, "inter": ~(left | right)}

    def product_weight_stats(self) -> dict[str, dict[str, float]]:
        """Per-target sum/mean/sd of the RAW product weights, over ALL streamlines.

        These three numbers let the structural lens report the
        **disconnected-weight share** (Koch ``Percent``-style: the fraction
        of the tractogram's total raw weight carried by the disconnected
        streamlines) exactly, without re-touching raw rows::

            share = n_disc * (value * sd + mean) / sum

        where ``value`` is the per-streamline mean (the mean z-scored
        product weight over the ``n_disc`` disconnected streamlines).
        ``sd`` is the population SD (ddof=0), matching the z-scoring in
        :meth:`combined_values`.
        """
        if self._product_stats_cache is not None:
            return self._product_stats_cache
        raw = self.endpoint_values_raw
        stats: dict[str, dict[str, float]] = {"sum": {}, "mean": {}, "sd": {}}
        for j, target in enumerate(self.targets):
            w = raw[:, 0, j].astype(np.float64) * raw[:, 1, j].astype(np.float64)
            stats["sum"][target] = float(w.sum())
            stats["mean"][target] = float(w.mean()) if len(w) else 0.0
            stats["sd"][target] = float(w.std()) if len(w) else 0.0
        self._product_stats_cache = stats
        return stats

    @staticmethod
    def _to_normalized(raw_column: np.ndarray, mean: float, sd: float) -> np.ndarray:
        """One target's raw endpoint values on the set's normalized scale.

        The set's own transform, applied in float64: an exact zero is
        background (outside the target's support) and stays zero rather than
        mapping to ``-mean/sd``.
        """
        column = np.asarray(raw_column, dtype=np.float64)
        return np.where(column == 0, 0.0, (column - mean) / sd)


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


def _voxel_target_correlations(
    bold_data: np.ndarray,
    stage1_rows: np.ndarray,
) -> np.ndarray:
    """Correlate every voxel's timecourse with each target's stage-1 timeseries.

    The per-subject building block of the functional network maps: for one
    connectome subject, the temporal Pearson correlation between each in-mask
    voxel's BOLD timecourse and each target's stage-1 reference timeseries.
    One ``(n_voxels, T) @ (T, n_targets)`` matmul on z-scored inputs --
    negligible next to reading the batch from disk.

    Parameters
    ----------
    bold_data : np.ndarray
        Shape ``(n_timepoints, n_voxels)`` -- the subject's masked BOLD.
    stage1_rows : np.ndarray
        Shape ``(n_timepoints, n_targets)`` -- that subject's stage-1
        timeseries (the output of :func:`_stage1_timeseries`).

    Returns
    -------
    np.ndarray
        Shape ``(n_voxels, n_targets)``, float64. A voxel with a flat
        timecourse (or a flat stage-1 timeseries) contributes 0.
    """
    n_t = bold_data.shape[0]

    y = bold_data.astype(np.float64)
    y_sd = y.std(axis=0)
    flat_vox = y_sd == 0
    yz = (y - y.mean(axis=0)) / np.where(flat_vox, 1.0, y_sd)
    yz[:, flat_vox] = 0.0

    x = stage1_rows.astype(np.float64)
    x_sd = x.std(axis=0)
    flat_tgt = x_sd == 0
    xz = (x - x.mean(axis=0)) / np.where(flat_tgt, 1.0, x_sd)
    xz[:, flat_tgt] = 0.0

    return (yz.T @ xz) / n_t  # (n_voxels, n_targets)


def _networkmap_path(output_dir: str | Path, target: str) -> Path:
    return Path(output_dir) / f"target-{target}_lens-functional_networkmap.nii.gz"


def diversity_map_path(output_dir: str | Path, lens: str) -> Path:
    """Where a lens's diversity map lives. One per lens, no target axis."""
    return Path(output_dir) / f"lens-{lens}_desc-diversity_map.nii.gz"


def effective_n_systems(presence: np.ndarray) -> np.ndarray:
    """Effective number of co-present systems per voxel, from a presence matrix.

    ``presence`` is ``(n_targets, n_voxels)`` and must be NON-NEGATIVE. Each
    voxel's column is normalized to a distribution over targets and the result
    is ``exp(Shannon entropy)`` -- a Hill number. It runs from 1 (one target
    holds all the presence at that voxel) to ``n_targets`` (all equally
    present), and needs no threshold, which is why it is preferred over
    counting targets above a cutoff.

    Voxels where nothing is present score NaN rather than 0: "no system here"
    is absent data, not "one system here", and 0 is outside the statistic's
    range.
    """
    total = presence.sum(axis=0)
    out = np.full(presence.shape[1], np.nan)
    ok = total > 0
    if not ok.any():
        return out
    p = presence[:, ok] / total[ok]
    log_p = np.zeros_like(p)
    np.log(p, out=log_p, where=p > 0)
    out[ok] = np.exp(-(p * log_p).sum(axis=0))
    return out


def write_diversity_map(
    maps: dict[str, "nib.Nifti1Image"],
    lens: str,
    output_dir: str | Path,
) -> Path | None:
    """Write a lens's diversity map from its family of per-target maps.

    Presence is the POSITIVE part of each map. That choice is load-bearing and
    was made by measurement on the bundled 22-map NT atlas: ``|r|`` instead
    collapses the map's spread from sd 5.05 to 1.19, because counting
    anti-coupled voxels as present leaves almost every voxel maximally mixed.

    Which family to summarize matters as much. For the focal lens it is the
    z-scored PATTERNS, not the densities: every tracer binds nearly
    everywhere, so a density-based map sits at a near-constant ~18 of 22
    systems (sd 1.69) and carries no information, while the patterns give
    median 7.5 (sd 4.5). Read the focal map knowing it correlates r = +0.56
    with a gray-matter prior -- about a third of it is "how much gray matter
    is here", which the functional map is nearly free of (r = +0.08).

    Targets that are empty everywhere are skipped, so an absent target does
    not count as a system that happens to be missing at every voxel. Returns
    None when fewer than two targets carry any signal, since a diversity of
    one target is definitionally 1 everywhere.
    """
    import nibabel as nib_mod

    stacked: list[np.ndarray] = []
    reference = None
    for target, image in maps.items():
        data = np.asarray(image.dataobj, dtype=np.float64)
        present = np.isfinite(data) & (data > 0)
        if not present.any():
            continue
        if reference is None:
            reference = image
        elif image.shape != reference.shape:
            raise ReferenceSetError(
                f"Cannot build the {lens} diversity map: target '{target}' is "
                f"{image.shape} but the set's grid is {reference.shape}."
            )
        # Non-finite AND non-positive voxels are absence. np.nan_to_num would
        # turn an infinity into 1.8e308, which then dominates its voxel's
        # composition entirely and reads as "one target present here" -- an
        # artifact indistinguishable from a real finding.
        stacked.append(np.where(present, data, 0.0).reshape(-1))
    if len(stacked) < 2 or reference is None:
        return None

    values = effective_n_systems(np.vstack(stacked))
    volume = values.reshape(reference.shape).astype(np.float32)
    path = diversity_map_path(output_dir, lens)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib_mod.save(nib_mod.Nifti1Image(volume, reference.affine), path)
    return path


def _write_functional_diversity_map(
    mean_correlations: np.ndarray,
    informative: np.ndarray,
    mask_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    mask_affine: np.ndarray,
    mask_shape: tuple[int, int, int],
    output_dir: str | Path,
) -> Path:
    """Write the NT diversity map: effective number of co-present networks.

    Presence is the POSITIVE part of each target's mean voxel correlation.
    Two choices are load-bearing and were made by measurement on the bundled
    22-map NT atlas against GSP1000:

    * ``|r|`` was rejected. Counting anti-correlated voxels as "present"
      leaves almost every voxel maximally mixed -- the map's spread collapses
      from sd 5.05 to sd 1.19 and it stops discriminating anything.
    * Densities were rejected in favour of the (already centred) correlations.
      Every tracer binds nearly everywhere, so a density-based map sits at a
      near-constant ~18 of 22 systems (sd 1.69) and carries no information.

    Only informative targets contribute, so an empty target does not count as
    a system that is absent everywhere.
    """
    presence = np.clip(mean_correlations[:, informative].T, 0.0, None)  # (k_inf, n_vox)
    volume = np.full(tuple(mask_shape), np.nan, dtype=np.float32)
    volume[mask_indices[0], mask_indices[1], mask_indices[2]] = effective_n_systems(presence)
    path = diversity_map_path(output_dir, "functional")
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(volume, np.asarray(mask_affine)), path)
    return path


def _write_functional_networkmaps(
    refset: ReferenceMapSet,
    mean_correlations: np.ndarray,
    mask_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    mask_affine: np.ndarray,
    mask_shape: tuple[int, int, int],
    output_dir: str | Path,
) -> list[Path]:
    """Write one mean voxel-correlation map per target, on the connectome grid.

    Prepare-only outputs: nothing at run time reads them. They answer "which
    voxels' BOLD tracks this target's reference timeseries", averaged across
    the connectome's subjects -- the voxel-space picture behind the scalar
    the functional lens later reports per lesion.
    """
    paths = []
    for j, target in enumerate(refset.targets):
        column = mean_correlations[:, j]
        if np.all(np.isnan(column)):
            # Target empty on the connectome grid (see build_functional_product).
            # NaN everywhere, not zeros: a zero-filled volume would read as a
            # real correlation of zero to the spatial scorer and to anyone
            # opening the file, and the per-target map must exist either way.
            volume = np.full(tuple(mask_shape), np.nan, dtype=np.float32)
        else:
            volume = np.zeros(tuple(mask_shape), dtype=np.float32)
            volume[mask_indices[0], mask_indices[1], mask_indices[2]] = column
        path = _networkmap_path(output_dir, target)
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(volume, np.asarray(mask_affine)), path)
        paths.append(path)
    return paths


def _stage1_timeseries(
    bold_data: np.ndarray,
    refset_matrix: np.ndarray,
    stage1_mask: np.ndarray,
) -> np.ndarray:
    """Extract a stage-1 target-weighted timeseries from one subject's BOLD.

    **Univariate**: each target map is correlated with each BOLD frame on its
    own, with no other target entering the computation. A target's timeseries
    is therefore a property of that target alone -- adding or removing targets
    from the set cannot change it.

    This follows Lawn, Nakuci, Williams, Turkheimer & Mehta (2026, bioRxiv
    10.64898/2026.06.10.731385), in which the original REACT authors measure
    the cost of multivariate fitting across spatially overlapping PET maps and
    recommend univariate modelling as the default. Their univariate pipeline
    models each target independently at *both* stages; so does lacuna's.

    Spatial **correlation** rather than a regression coefficient: for a single
    regressor ``beta_j(t) = r_j(t) * ||y_t|| * const_j``, where ``||y_t||`` is
    the spatial SD of the BOLD frame at time *t*. That factor varies over time
    and is identical across targets, so a beta-valued timeseries carries a
    shared time-varying gain that inflates the mutual correlation of the
    targets' timeseries for reasons unrelated to the maps. Correlating removes
    it, and makes stage 1 and stage 2 the same operation.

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
        Boolean, shape ``(n_voxels,)`` -- voxels to correlate over (from
        :func:`_stage1_mask`). Under a univariate model this common support
        is a *comparability* choice, keeping every target on the same voxel
        domain, rather than a requirement of the fit.

    Returns
    -------
    np.ndarray
        Shape ``(n_timepoints, n_targets)``, float32. Entries are Pearson
        correlations in ``[-1, 1]``.

    Raises
    ------
    ReferenceSetError
        If a target map is constant over the stage-1 mask, which leaves its
        correlation undefined.
    """
    x = refset_matrix[:, stage1_mask].T.astype(np.float64)  # (n_vox_s1, n_targets)
    y = bold_data[:, stage1_mask].T.astype(np.float64)  # (n_vox_s1, n_timepoints)
    n_vox = x.shape[0]

    x_sd = x.std(axis=0)
    if np.any(x_sd == 0):
        raise ReferenceSetError(
            "Reference map(s) are constant over the stage-1 mask, so their "
            "spatial correlation with the BOLD signal is undefined "
            f"(target index/indices {np.flatnonzero(x_sd == 0).tolist()}). "
            "This usually means a map is empty or near-empty on the "
            "connectome's voxel grid."
        )
    xz = (x - x.mean(axis=0)) / x_sd

    # A BOLD frame that is spatially constant (e.g. a dropped or scrubbed
    # volume) has no pattern to correlate against. Report 0 for that frame
    # rather than NaN, which would poison the subject's whole timeseries.
    y_sd = y.std(axis=0)
    flat = y_sd == 0
    yz = (y - y.mean(axis=0)) / np.where(flat, 1.0, y_sd)
    yz[:, flat] = 0.0

    r = (yz.T @ xz) / n_vox  # (n_timepoints, n_targets)
    return r.astype(np.float32)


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
    reference_img = refset.get_map(refset.targets[0])  # grid template only
    needs_resample = reference_img.shape != tuple(mask_shape) or not np.allclose(
        reference_img.affine, mask_affine, atol=1e-3
    )
    working_set = refset.resample_to(mask_affine, mask_shape) if needs_resample else refset

    rows = []
    for target in working_set.targets:
        data = np.asarray(working_set.pattern_map(target).dataobj)
        rows.append(data[mask_indices[0], mask_indices[1], mask_indices[2]].astype(np.float64))
    return np.vstack(rows)


#: Report target pairs above this absolute spatial correlation. Purely
#: interpretive: under a univariate model nothing is inverted, so correlated
#: targets do not destabilise any estimate -- they simply produce correlated
#: fingerprint entries, which is what a reader needs to know before treating a
#: single target's value as a claim about that target specifically.
_TARGET_CORR_REPORT_THRESHOLD = 0.7


def _log_target_correlations(
    set_name: str, targets: list[str], refset_matrix: np.ndarray, stage1_mask: np.ndarray
) -> None:
    """Report strongly correlated target pairs over the stage-1 mask.

    This replaced a VIF / condition-number check that guarded a joint stage-1
    solve. With every target modelled independently there is no design matrix
    to condition and no coefficient whose variance can be inflated, so those
    diagnostics no longer describe anything the pipeline does.

    What remains true, and worth surfacing, is that spatially overlapping maps
    yield overlapping fingerprints. Lawn et al. (2026) put the consequence
    plainly: receptor selectivity cannot be established at the subject level
    and must emerge from the pattern of results across systems at the group
    level.
    """
    if len(targets) < 2:
        return
    x = refset_matrix[:, stage1_mask].T
    sd = x.std(axis=0)
    if np.any(sd == 0):
        return  # the up-front constant-map check raises on this; nothing to report
    corr = np.corrcoef(((x - x.mean(axis=0)) / sd).T)
    iu = np.triu_indices(len(targets), k=1)
    strong = [
        (abs(corr[i, j]), targets[i], targets[j], corr[i, j])
        for i, j in zip(*iu, strict=True)
        if abs(corr[i, j]) >= _TARGET_CORR_REPORT_THRESHOLD
    ]
    if not strong:
        return
    strong.sort(reverse=True)
    shown = ", ".join(f"{a} vs {b} (r={r:+.3f})" for _, a, b, r in strong[:5])
    logger.info(
        "Set '%s': %d target pair(s) with |r| >= %.2f over the stage-1 mask: %s%s. "
        "Their fingerprint entries will co-vary; read a single target's value as "
        "part of a profile, not as evidence about that target alone.",
        set_name,
        len(strong),
        _TARGET_CORR_REPORT_THRESHOLD,
        shown,
        "" if len(strong) <= 5 else f" (+{len(strong) - 5} more)",
    )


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

    The single I/O choke point for whole-batch connectome reads (the
    prepare-time product build). Each batch file is expected to be read
    exactly once per pass regardless of how many reference-map sets are
    processed, and routing every read through here lets tests assert that
    by monkeypatching one function. The run-time functional lens must NOT
    use this — a full gsp1000 chunk is ~5.5 GB in RAM; it streams via
    :func:`iter_batch_subject_timeseries` instead.
    """
    with h5py.File(path, "r") as hf:
        return hf["timeseries"][:]


def iter_batch_subject_timeseries(path: Path):
    """Yield ``(n_subjects, subject_timeseries)`` per subject of one batch file.

    Streaming counterpart of :func:`read_batch_timeseries` for the run-time
    functional fingerprint lens: batch files are chunked one subject per
    HDF5 chunk, so per-subject slices read sequentially at full speed while
    peak memory stays at one ``(n_timepoints, n_voxels)`` slice (~110 MB for
    gsp1000) instead of the whole batch (~5.5 GB). Yields tuples of the
    batch's subject count (constant per file, available before the first
    full slice is needed) and the subject's ``(n_timepoints, n_voxels)``
    array, in subject order.
    """
    with h5py.File(path, "r") as hf:
        dset = hf["timeseries"]
        n_subjects = int(dset.shape[0])
        for s in range(n_subjects):
            yield n_subjects, dset[s]


# ----------------------------------------------------------------------
# Functional product: build / save / load
# ----------------------------------------------------------------------


def build_functional_product(
    refset: ReferenceMapSet,
    connectome_path: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    verbose: bool = False,
) -> FunctionalProduct:
    """Build the atlas's stage-1 reference timeseries in one connectome pass.

    Every target is univariate: nothing outside a target's own map enters
    its computation, so adding or removing targets cannot change another
    target's timeseries.

    The same pass also accumulates one functional **network map** per target
    (``target-<t>_lens-functional_networkmap.nii.gz`` in the atlas
    directory): the mean across connectome subjects of each voxel's temporal
    correlation with that target's stage-1 timeseries, on the connectome
    grid. These are prepare-only, interpretive outputs -- the run-time lens
    never reads them.

    Parameters
    ----------
    refset : ReferenceMapSet
        The atlas's reference-map set.
    connectome_path : str or Path
        A single HDF5 batch file or a directory of them (see
        :func:`~lacuna.assets.connectomes.functional_io.list_connectome_batch_files`).
    output_dir : str or Path
        The atlas directory; the product is written to
        ``<output_dir>/functional_timeseries.h5``.
    overwrite : bool
        If False (default), raise ``FileExistsError`` when the product file
        already exists (checked up front, before the connectome pass).
    verbose : bool
        Log per-batch progress.

    Raises
    ------
    ReferenceSetError
        If the stage-1 mask (intersection of nonzero voxels across the
        target maps, within the connectome mask) is empty, or a target map
        is constant over that mask (see :func:`_stage1_timeseries`).
    FileExistsError
        If an output file exists and *overwrite* is False.
    """
    connectome_path = Path(connectome_path)
    output_dir = Path(output_dir)

    output_path = _functional_product_path(output_dir)
    if not overwrite and output_path.exists():
        raise FileExistsError(
            f"Functional product already exists: {output_path}. " "Pass overwrite=True to replace."
        )

    batch_files = list_connectome_batch_files(connectome_path)
    mask_info = read_mask_info(batch_files[0])
    mask_indices = mask_info["mask_indices"]
    mask_affine = mask_info["mask_affine"]
    mask_shape = mask_info["mask_shape"]

    matrix = _refset_matrix_on_grid(refset, mask_indices, mask_affine, mask_shape)

    # A target with no nonzero voxel anywhere on the connectome grid carries no
    # spatial pattern to correlate against -- an intentionally empty gene set,
    # for instance. Intersecting it into the stage-1 mask would empty the mask
    # and take every other target down with it, which breaks the univariate
    # contract: no target's presence may change another's score. Drop it from
    # the intersection and carry it through as a NaN axis, exactly as the focal
    # lens already treats it.
    informative = matrix.any(axis=1)
    if not informative.any():
        raise ReferenceSetError(
            f"Set '{refset.name}': every target map is empty on the connectome's "
            "voxel grid, so there is nothing to build a functional product from."
        )
    informative_names = [refset.targets[i] for i in np.flatnonzero(informative)]
    if not informative.all():
        empty_names = ", ".join(f"'{refset.targets[i]}'" for i in np.flatnonzero(~informative))
        logger.warning(
            "Set '%s': target(s) %s are empty on the connectome's voxel grid. They are "
            "excluded from the stage-1 mask and scored NaN by the functional lens; the "
            "remaining %d target(s) are unaffected.",
            refset.name,
            empty_names,
            len(informative_names),
        )

    informative_matrix = matrix[informative]
    mask1 = _stage1_mask(informative_matrix)
    if not mask1.any():
        raise ReferenceSetError(
            f"Set '{refset.name}': stage-1 mask is empty (no voxel is nonzero across "
            "all non-empty target maps within the connectome mask)."
        )
    # Constant maps are rejected HERE, before any connectome batch is
    # read: the same condition raised from inside the per-subject loop
    # (see the backstop in _stage1_timeseries) would surface an hour
    # into a GSP1000 pass, and with only column indices instead of the
    # set and target names a CLI user can actually act on.
    flat = np.flatnonzero(informative_matrix[:, mask1].std(axis=1) == 0)
    if flat.size:
        flat_names = ", ".join(f"'{informative_names[i]}'" for i in flat)
        raise ReferenceSetError(
            f"Set '{refset.name}': target map(s) {flat_names} are constant "
            "over the stage-1 mask, so their spatial correlation with the "
            "BOLD signal is undefined. This usually means a map is empty "
            "or near-empty on the connectome's voxel grid."
        )
    _log_target_correlations(refset.name, informative_names, informative_matrix, mask1)
    rows_per_subject: list[np.ndarray] = []
    # Running sum of per-subject voxel-target correlations for the network
    # maps -- accumulated during the same pass, so the maps cost no extra
    # connectome read.
    netmap_sum = np.zeros((len(mask_indices[0]), len(informative_names)))

    subject_keys: list[str] = []
    batch_iter = progress_bar(
        batch_files,
        desc=f"Stage-1 timeseries [{refset.name}]",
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
            rows = _stage1_timeseries(bold, informative_matrix, mask1)
            rows_per_subject.append(rows)
            netmap_sum += _voxel_target_correlations(bold, rows)
        del batch_ts

    if not subject_keys:
        raise ReferenceSetError(f"Connectome at {connectome_path} yielded zero subjects.")

    created_at = datetime.now(timezone.utc).isoformat()
    # Scatter the informative-only results back to full set width. Empty
    # targets keep their place in the axis order and carry NaN, so a set's
    # target list means the same thing at every lens.
    scored = np.stack(rows_per_subject, axis=0).astype(np.float32)  # (n_sub, T, k_inf)
    stacked = np.full(
        (scored.shape[0], scored.shape[1], len(refset.targets)), np.nan, dtype=np.float32
    )
    stacked[:, :, informative] = scored

    netmap_mean = np.full((netmap_sum.shape[0], len(refset.targets)), np.nan)
    netmap_mean[:, informative] = netmap_sum / len(subject_keys)
    netmap_paths = _write_functional_networkmaps(
        refset,
        netmap_mean,
        mask_indices,
        mask_affine,
        mask_shape,
        output_dir,
    )
    diversity_path = _write_functional_diversity_map(
        netmap_mean, informative, mask_indices, mask_affine, mask_shape, output_dir
    )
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
            "method": "stage1_univariate_spatial_correlation",
            "networkmap_files": [p.name for p in netmap_paths],
            "diversity_map_file": diversity_path.name,
            "diversity_n_targets": int(informative.sum()),
            "created_at": created_at,
            "lacuna_version": __version__,
        },
    )
    save_functional_product(prod, output_dir, overwrite=True)
    return prod


def _functional_product_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / FUNCTIONAL_PRODUCT_FILENAME


def save_functional_product(
    prod: FunctionalProduct,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Save a :class:`FunctionalProduct` into the atlas directory."""
    path = _functional_product_path(output_dir)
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
        hf.attrs["schema_version"] = FUNCTIONAL_PRODUCT_SCHEMA_VERSION
        hf.attrs["lacuna_version"] = __version__
        hf.attrs["metadata"] = json.dumps(prod.metadata)
    return path


def load_functional_product(output_dir: str | Path) -> FunctionalProduct:
    """Load the :class:`FunctionalProduct` from an atlas directory."""
    path = _functional_product_path(output_dir)
    if not path.exists():
        raise ReferenceSetError(f"No functional product found at {path}.")

    with h5py.File(path, "r") as hf:
        schema_version = int(hf.attrs.get("schema_version", -1))
        if schema_version != FUNCTIONAL_PRODUCT_SCHEMA_VERSION:
            raise ReferenceSetError(
                f"Unsupported functional product schema_version {schema_version!r} at "
                f"{path} (expected {FUNCTIONAL_PRODUCT_SCHEMA_VERSION})."
            )
        timeseries = hf["timeseries"][:]
        targets = _decode_strings(hf["targets"][:])
        subject_keys = _decode_strings(hf["subject_keys"][:])
        metadata = json.loads(hf.attrs.get("metadata", "{}"))
        set_name = str(hf.attrs.get("set_name", ""))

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


def _stream_endpoints(
    tractogram_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, int]:
    """First and last point of every streamline, read without holding the tractogram.

    Only the two endpoints of each streamline are needed here, so the file is
    read lazily. Loading it eagerly materializes every point of every
    streamline: for the full dTOR-985 tractogram that is ~12.5 GB resident to
    produce two ``(n, 3)`` arrays totalling well under a gigabyte, and it
    dominated ``lacuna prepare ntf``'s peak memory. Lazy iteration costs
    nothing in time (~40 s for 11.8M streamlines, comparable to the eager bulk
    read) and bounds memory by the output rather than by the tractogram.

    The header's streamline count is treated as a hint, not a guarantee: a
    mislabelled count is handled by growing/trimming to the number actually
    read. (A genuinely truncated file still fails loudly -- nibabel raises
    mid-iteration on a missing end-of-file marker -- and a lying TRK header
    is truncated at the nibabel layer itself, which trusts its binary count;
    only TCK counts are advisory like this.)
    """
    tractogram = nib.streamlines.load(str(tractogram_path), lazy_load=True)
    header = tractogram.header
    declared = int(header.get("count") or header.get("nb_streamlines") or 0)

    starts = np.empty((declared, 3), dtype=np.float64) if declared else None
    ends = np.empty((declared, 3), dtype=np.float64) if declared else None
    extra_starts: list[np.ndarray] = []
    extra_ends: list[np.ndarray] = []

    count = 0
    for streamline in tractogram.streamlines:
        if starts is not None and count < declared:
            starts[count] = streamline[0]
            ends[count] = streamline[-1]
        else:  # header undercounted (or was absent) -- keep reading
            extra_starts.append(np.asarray(streamline[0], dtype=np.float64))
            extra_ends.append(np.asarray(streamline[-1], dtype=np.float64))
        count += 1

    if starts is None or ends is None:
        starts = np.asarray(extra_starts, dtype=np.float64).reshape(-1, 3)
        ends = np.asarray(extra_ends, dtype=np.float64).reshape(-1, 3)
    elif count < declared:  # header overcounted; copy releases the over-allocation
        starts, ends = starts[:count].copy(), ends[:count].copy()
    elif extra_starts:
        starts = np.concatenate([starts, np.asarray(extra_starts).reshape(-1, 3)])
        ends = np.concatenate([ends, np.asarray(extra_ends).reshape(-1, 3)])

    return starts, ends, count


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
    refset: ReferenceMapSet,
    tractogram_path: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> StructuralProduct:
    """Build the atlas's per-streamline RAW reference-map endpoint values.

    Endpoint mm-coordinates are mapped to the atlas's voxel grid, and each
    target map is sampled at both endpoints. Both endpoints are stored
    separately and in RAW (pre-normalization) units, alongside the atlas's
    per-target normalization parameters and the endpoint voxel coordinates,
    so a run-time lesion-streamline intersection can select rows by
    streamline index without re-reading the tractogram and apply ANY
    endpoint combination rule -- see :class:`StructuralProduct` for why a
    stored ``mean`` was not enough.

    The atlas's maps are normalized, so the raw values are recovered by
    inverting its own per-target transform (its ``normalize_params``
    provenance); this is exact, the transform being a per-target affine map.

    Parameters
    ----------
    refset : ReferenceMapSet
        The atlas's reference-map set. Must carry ``normalize_params`` in
        its metadata (every atlas built by ``lacuna prepare ntf`` does),
        unless it was never normalized.
    tractogram_path : str or Path
        Path to a ``.tck`` (or other nibabel-readable) tractogram.
    output_dir : str or Path
        The atlas directory; the product is written to
        ``<output_dir>/structural_endpoints.h5``.
    overwrite : bool
        If False (default), raise ``FileExistsError`` when the product file
        already exists.

    Raises
    ------
    ReferenceSetError
        If the atlas was normalized but its provenance does not record the
        per-target parameters that normalization applied.
    """
    tractogram_path = Path(tractogram_path)
    output_dir = Path(output_dir)

    output_path = _structural_product_path(output_dir)
    if not overwrite and output_path.exists():
        raise FileExistsError(
            f"Structural product already exists: {output_path}. " "Pass overwrite=True to replace."
        )

    starts_mm, ends_mm, n_streamlines = _stream_endpoints(tractogram_path)

    created_at = datetime.now(timezone.utc).isoformat()
    reference_img = refset.get_map(refset.targets[0])  # grid template only
    affine = reference_img.affine
    shape = reference_img.shape

    starts_vox = _mm_to_voxel(starts_mm, affine, shape)
    ends_vox = _mm_to_voxel(ends_mm, affine, shape)

    n_targets = len(refset.targets)
    params = refset.normalization_params()
    endpoint_values_raw = np.zeros((n_streamlines, 2, n_targets), dtype=np.float32)
    norm_mean = np.zeros(n_targets, dtype=np.float64)
    norm_sd = np.zeros(n_targets, dtype=np.float64)
    target_iter = progress_bar(
        list(enumerate(refset.targets)),
        desc=f"Endpoint values [{refset.name}]",
        unit="target",
        total=n_targets,
    )
    for t_idx, target in target_iter:
        # A stored-density set has no affine relation between pattern and
        # density, so the identity is recorded: the endpoint values below are
        # already raw. combined_values("mean") is refused for such sets.
        mean, sd = (0.0, 1.0) if target in refset.density_maps else params[target]
        norm_mean[t_idx] = mean
        norm_sd[t_idx] = sd
        endpoint_values_raw[:, 0, t_idx] = refset.density_values(target, starts_vox)
        endpoint_values_raw[:, 1, t_idx] = refset.density_values(target, ends_vox)

    prod = StructuralProduct(
        set_name=refset.name,
        targets=list(refset.targets),
        endpoint_values_raw=endpoint_values_raw,
        normalization_mean=norm_mean,
        normalization_sd=norm_sd,
        endpoints_start=starts_vox,
        endpoints_end=ends_vox,
        metadata={
            "tractogram_path": str(tractogram_path),
            "n_streamlines": n_streamlines,
            # What is STORED (raw, both endpoints); the combination rule
            # is a run-time choice, not a property of the product.
            "endpoint_values": "raw_per_endpoint",
            "normalize": str(refset.metadata.get("normalize", "none")),
            "density_source": "stored" if refset.density_maps else "affine_inverse",
            "created_at": created_at,
            "lacuna_version": __version__,
        },
    )
    netmap_paths = _write_structural_networkmaps(refset, prod, tractogram_path, output_dir)
    if netmap_paths:
        prod.metadata["networkmap_files"] = [p.name for p in netmap_paths]
    save_structural_product(prod, output_dir, overwrite=True)
    return prod


def _structural_networkmap_path(output_dir: str | Path, target: str) -> Path:
    return Path(output_dir) / f"target-{target}_lens-structural_networkmap.nii.gz"


def _write_structural_networkmaps(
    refset: ReferenceMapSet,
    prod: StructuralProduct,
    tractogram_path: Path,
    output_dir: str | Path,
) -> list[Path]:
    """Write one weighted track-density map per target, on the set's grid.

    ``tckmap -tck_weights_in`` with each target's RAW product weights: every
    voxel a streamline traverses accumulates that streamline's weight, so the
    map is the voxel-space picture of where a target's connectivity mass
    lives -- exactly the total the ``share`` aggregate takes a fraction of.
    Prepare-only outputs; nothing reads them at run time.

    RAW, not the z-scored weights the per-streamline ``mean`` reports. The
    raw endpoint products are strongly right-skewed (measured on the bundled
    NT maps: skew 0.4 to 10.9), so z-scoring puts 48-76% of streamlines
    BELOW zero, and tckmap then accumulates signed contributions along each
    path. Two failures follow. A voxel carrying heavy traffic can cancel to
    ~0 and become indistinguishable from one no streamline touches, which
    conflates "no connectivity" with "average connectivity". And the picture
    stops matching the number: ``share`` integrates raw weights via
    :meth:`StructuralProduct.product_weight_stats`, so a signed map answers a
    different question from the scalar beside it. Standardization belongs on
    the per-streamline scalar, where it makes targets comparable; it has no
    place in a quantity that is summed along a path.

    MRtrix's absence degrades gracefully (a warning, no maps): the
    structural product itself is pure numpy/nibabel and remains fully
    usable without MRtrix.
    """
    from lacuna.utils import mrtrix as mrtrix_mod

    try:
        mrtrix_mod.check_mrtrix_available()
    except Exception as exc:
        logger.warning(
            "Skipping structural network maps for set '%s': MRtrix3 is not "
            "available (%s). The structural product itself is unaffected.",
            refset.name,
            exc,
        )
        return []

    if prod.endpoint_values_raw.shape[0] == 0:
        logger.warning(
            "Skipping structural network maps for set '%s': the tractogram " "has no streamlines.",
            refset.name,
        )
        return []

    raw = prod.endpoint_values_raw
    paths = []
    target_iter = progress_bar(
        list(enumerate(refset.targets)),
        desc=f"Network maps [{refset.name}]",
        unit="target",
        total=len(refset.targets),
    )
    with tempfile.TemporaryDirectory(prefix="lacuna_ntf_weights_") as tmp:
        for j, target in target_iter:
            weights_path = Path(tmp) / f"{target}.txt"
            # One target at a time: a whole-brain tractogram has millions of
            # streamlines, and materializing every target's float64 column at
            # once would cost several GB for no benefit.
            column = raw[:, 0, j].astype(np.float64) * raw[:, 1, j].astype(np.float64)
            np.savetxt(weights_path, column, fmt="%.9g")
            out_path = _structural_networkmap_path(output_dir, target)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            mrtrix_mod.compute_weighted_tdi_map(
                tractogram_path,
                template=refset.get_map(target),  # grid template only
                weights_path=weights_path,
                output_path=out_path,
                force=True,
            )
            paths.append(out_path)
    return paths


def _structural_product_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / STRUCTURAL_PRODUCT_FILENAME


def save_structural_product(
    prod: StructuralProduct,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Save a :class:`StructuralProduct` into the atlas directory."""
    path = _structural_product_path(output_dir)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {path}. Pass overwrite=True to replace.")
    path.parent.mkdir(parents=True, exist_ok=True)

    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as hf:
        hf.create_dataset(
            "endpoint_values_raw",
            data=prod.endpoint_values_raw.astype(np.float32),
            compression="gzip",
            compression_opts=4,
        )
        hf.create_dataset(
            "normalization_mean", data=np.asarray(prod.normalization_mean, dtype=np.float64)
        )
        hf.create_dataset(
            "normalization_sd", data=np.asarray(prod.normalization_sd, dtype=np.float64)
        )
        hf.create_dataset("endpoints_start", data=prod.endpoints_start.astype(np.int32))
        hf.create_dataset("endpoints_end", data=prod.endpoints_end.astype(np.int32))
        hf.create_dataset("targets", data=np.array(prod.targets, dtype=object), dtype=str_dtype)
        hf.attrs["set_name"] = prod.set_name
        hf.attrs["schema_version"] = STRUCTURAL_PRODUCT_SCHEMA_VERSION
        hf.attrs["lacuna_version"] = __version__
        hf.attrs["metadata"] = json.dumps(prod.metadata)
    return path


def load_structural_product(output_dir: str | Path) -> StructuralProduct:
    """Load the :class:`StructuralProduct` from an atlas directory.

    A product written by an older lacuna is rejected outright rather than
    migrated: schema v1 stored only the MEAN of the two already-normalized
    endpoint values, so the raw per-endpoint values v2 is built around
    cannot be reconstructed from it.
    """
    path = _structural_product_path(output_dir)
    if not path.exists():
        raise ReferenceSetError(f"No structural product found at {path}.")

    with h5py.File(path, "r") as hf:
        schema_version = int(hf.attrs.get("schema_version", -1))
        if schema_version != STRUCTURAL_PRODUCT_SCHEMA_VERSION:
            raise ReferenceSetError(
                f"Structural product at {path} has schema_version {schema_version!r}, "
                f"but this lacuna reads version {STRUCTURAL_PRODUCT_SCHEMA_VERSION}. "
                "Version 2 stores the RAW value at each of a streamline's two "
                "endpoints plus the set's normalization parameters, so any endpoint "
                "combination rule can be applied at run time; an older product kept "
                "only their combined, already-normalized mean and cannot be migrated. "
                "Rebuild it with: lacuna prepare ntf "
                f"--ntatlas-dir {Path(output_dir)} --struct-connectome-path <tractogram.tck> "
                "--overwrite"
            )
        endpoint_values_raw = hf["endpoint_values_raw"][:]
        normalization_mean = hf["normalization_mean"][:]
        normalization_sd = hf["normalization_sd"][:]
        endpoints_start = hf["endpoints_start"][:]
        endpoints_end = hf["endpoints_end"][:]
        targets = _decode_strings(hf["targets"][:])
        metadata = json.loads(hf.attrs.get("metadata", "{}"))
        set_name = str(hf.attrs.get("set_name", ""))

    return StructuralProduct(
        set_name=set_name,
        targets=targets,
        endpoint_values_raw=endpoint_values_raw,
        normalization_mean=normalization_mean,
        normalization_sd=normalization_sd,
        endpoints_start=endpoints_start,
        endpoints_end=endpoints_end,
        metadata=metadata,
    )


# ----------------------------------------------------------------------
# Shared
# ----------------------------------------------------------------------


def _decode_strings(arr: np.ndarray) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in arr]
