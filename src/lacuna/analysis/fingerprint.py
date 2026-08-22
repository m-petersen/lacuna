"""Lesion fingerprinting analysis: relate a lesion to named reference-map sets.

For each prepared :class:`~lacuna.reference.types.ReferenceMapSet` (under a
``lacuna prepare ntf`` output directory) the analysis reads out the lesion
through up to three lenses:

- **focal** -- mean reference value across in-lesion voxels
  (:func:`lacuna.reference.scoring.score_focal`);
- **structural** -- mean per-streamline weight over the streamlines that
  intersect the lesion; a streamline's weight is the product of its two raw
  endpoint values, z-scored across the tractogram (Koch-style, see
  :meth:`~lacuna.reference.products.StructuralProduct.combined_values`);
- **functional** -- per connectome subject, the lesion seed timecourse
  (shared FNM extraction) is correlated with each target's prepared stage-1
  reference timeseries, one target at a time
  (:func:`lacuna.reference.scoring.score_functional_temporal`); the
  per-subject correlations are Fisher-z transformed and aggregated across
  subjects into value/t/sd per target (see ``_group_stats``).

Each set x lens yields one :class:`~lacuna.core.data_types.ParcelData` named
``fingerprint_<set>_<lens>`` with ``{target: value}`` data.

Design notes
------------

**Structural intersection (streamline-id correctness).** The structural
product (:class:`~lacuna.reference.products.StructuralProduct`) is indexed by
streamline position in the ORIGINAL tractogram it was built from. Neither an
SNM intermediate mask-tractogram (``desc-masktractogram`` ``.tck``) nor
:func:`lacuna.utils.mrtrix.filter_tractogram_by_mask` can be used to select
product rows: both produce a *filtered* tractogram whose streamlines have
lost their original indices, and recovering those indices would require
loading and matching against the original tractogram anyway. The
intersection is therefore computed directly (v1): the original tractogram is
loaded with nibabel and every streamline is tested for voxel membership in
the lesion mask -- an MRtrix-free numpy path whose ids are correct by
construction with the product's indexing. The tractogram's identity against
the product is validated via the streamline count recorded in the product's
provenance.

**Group statistics (functional lens).** Per target, the per-connectome-
subject correlations are Fisher-z transformed (variance stabilization --
see ``_group_stats``) and summarized as their mean (``value``), a one-sample
t statistic (``mean / (sd / sqrt(n))``, sample sd with ddof=1) and ``sd``.
No p-value is reported: the statistic describes consistency across the
normative connectome subjects, not a hypothesis test about the lesion.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lacuna.analysis.base import BaseAnalysis
from lacuna.core.data_types import ParcelData
from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.pipelines import get_pipeline
from lacuna.reference.products import (
    FunctionalProduct,
    StructuralProduct,
    load_functional_product,
    load_structural_product,
    subject_key,
)
from lacuna.reference.store import load_set
from lacuna.utils.progress import progress_bar

if TYPE_CHECKING:
    import nibabel as nib

    from lacuna.core.subject_data import SubjectData
    from lacuna.reference.types import ReferenceMapSet

logger = logging.getLogger(__name__)

VALID_LENSES = ("focal", "structural", "functional")

# Below this many intersecting streamlines, the structural lens's per-target
# mean is an underpowered estimate rather than a reliable signal. A cross-lens
# experiment comparing focal/structural/functional fingerprints across a
# 23-lesion cohort found a lesion with 43 intersecting streamlines whose
# structural fingerprint agreed with its functional fingerprint at rho = 0.02
# (pure noise) -- indistinguishable in the output from a well-sampled lesion
# with 35,495 streamlines in the same cohort. 100 is a conservative
# round-number floor well above that observed failure case, not a formally
# validated cutoff.
_MIN_RELIABLE_STREAMLINES = 100

#: How the structural lens combines a streamline's two endpoint values. The
#: structural product stores the RAW value at each endpoint precisely so
#: this is a run-time choice (see
#: :class:`~lacuna.reference.products.StructuralProduct`). ``product`` is the
#: Koch-style default: multiply the two raw endpoint densities, z-score the
#: weights across the tractogram; ``mean`` remains available for comparison.
_ENDPOINT_COMBINE = get_pipeline("ntf").endpoint_combine


class _ClassProperty:
    """A read-only property that resolves on the CLASS, not just an instance.

    ``display_name`` is read both on instances and directly on the class
    (``cli/main.py`` looks it up via ``get_analysis(name).display_name``
    without instantiating), so a plain ``@property`` will not do -- those
    only resolve through an instance. This descriptor calls *fget* with
    whichever class the attribute was looked up on (``owner``), which for a
    subclass is that subclass, not :class:`Fingerprint` -- so a future
    pipeline subclass that only overrides ``pipeline_method`` picks up its
    own registry entry automatically.
    """

    def __init__(self, fget):
        self.fget = fget

    def __get__(self, obj, owner):
        return self.fget(owner)


class Fingerprint(BaseAnalysis):
    """Relate a lesion to reference-map sets through focal/structural/functional lenses.

    Parameters
    ----------
    refset_dir : str or Path
        A prepared reference-set directory (e.g. a ``lacuna prepare ntf``
        output): provenance.json, one normalized NIfTI per target, and the
        optional per-lens products.
    lenses : list[str] or None
        Lenses to compute (``"focal"``, ``"structural"``, ``"functional"``).
        None (default) auto-selects per set: focal always; structural when a
        structural product exists and *tractogram_path* is given; functional
        when a functional product exists and *connectome_path* is given.
        Explicitly requested lenses hard-fail with an actionable error when
        their product or input is missing.
    connectome_path : str or Path or None
        HDF5 connectome (file or batch directory) for the functional lens.
        Must be the same connectome the functional product was prepared
        from (validated via subject keys at run time).
    tractogram_path : str or Path or None
        Tractogram (``.tck``) for the structural lens. Must be the same
        tractogram the structural product was built from (validated via
        streamline count).
    structural_score : {"mean", "share", "both"}, default "mean"
        Which structural aggregates to emit as results. ``mean`` (the
        default) is the per-streamline mean weight over the interrupted
        streamlines (size-independent: what kind of streamlines were cut);
        ``share`` is the disconnected-weight share, the fraction of the
        tractogram's total weight for the target carried by the interrupted
        streamlines (size-coupled: how much of the target's connectivity
        was cut). ``both`` emits one result per aggregate
        (``..._structural_mean`` / ``..._structural_share``, exported as
        ``desc-mean`` / ``desc-share`` fingerprint files). Each file always
        carries both aggregates as ``mean``/``share`` TSV columns.
    functional_score : {"temporal", "spatial", "both"}, default "temporal"
        How the functional lens scores the lesion. ``temporal`` (the
        default) correlates the lesion's seed timecourse with each
        target's stage-1 reference timeseries per connectome subject
        (needs *connectome_path*). ``spatial`` reads the prepared
        per-target functional network maps under the lesion -- no
        connectome needed at run time. ``both`` emits one fingerprint per
        method (``desc-temporal`` plus the spatial file(s)).
    spatial_score : {"mean", "share", "both"}, default "mean"
        Aggregate the spatial functional method reports as ``value``.
        ``mean`` (the default) is the mean of the in-lesion network-map
        values (size-independent: the fingerprint shape); ``share`` is
        the fraction of the target's whole-map positive mass that falls
        inside the lesion (size-coupled: a network-damage magnitude, not
        a fingerprint shape). ``both``
        emits one result per aggregate (exported as ``desc-spatialmean``
        / ``desc-spatialshare``). Each file always carries both
        aggregates as ``mean``/``share`` TSV columns. Only meaningful
        together with ``functional_score`` ``spatial``/``both``.
    normalize_targets : {"none", "demean", "zscore"}, default "none"
        Normalize each subject's fingerprint ACROSS its targets before it is
        written. ``demean`` subtracts that subject's mean over targets;
        ``zscore`` also divides by their standard deviation. Both remove the
        overall magnitude of the fingerprint -- which for most lenses tracks
        lesion size -- so what is left is its SHAPE: which targets stand out
        relative to the subject's own profile. ``zscore`` additionally removes
        how peaked the profile is. NaN targets stay NaN and are ignored by the
        mean/SD. The value written per target changes accordingly, and the
        ``value``/``mean``/``share`` columns move with it; ``t``,
        ``sd``, ``se`` and the counts keep their own units. Recorded in the
        result metadata and in provenance.
    verbose : bool, default False
        Print progress messages.
    keep_intermediate : bool, default False
        Include intermediate results in the output.

    Notes
    -----
    **Cross-lens magnitudes are not comparable.** The three lenses' fingerprint
    *shapes* (the relative ranking of targets within one lesion) agree well --
    a cross-lens experiment across a 23-lesion cohort found within-lesion
    Spearman correlations of 0.56-0.79 between lens pairs. Their *magnitudes*
    do not: the same experiment found the fingerprint L2 norm of the focal and
    functional lenses anti-correlated at rho = -0.555 across lesions (and
    structural vs. functional at rho = -0.364; both measured under the
    earlier joint-fit/endpoint-mean pipeline -- the mechanism carries over).
    This is mechanistic, not noise -- the structural lens's per-streamline
    mean regresses toward the tractogram-wide average as the
    intersecting-streamline count grows (shrinking magnitude), while the
    functional lens's magnitude grows with seed signal-to-noise (largely
    streamline/network connectivity, not NT extremity). Concretely: a lesion
    with an extreme focal or structural fingerprint tends to have a muted
    functional one, and vice versa.
    Combining lenses for downstream modelling (e.g. concatenating
    ``fingerprint_<set>_focal``, ``_structural`` and ``_functional`` into one
    feature vector) therefore requires standardizing each lens's fingerprint
    within lesion first (e.g. z-score each lens's target vector before
    concatenating) -- comparing or summing raw magnitudes across lenses will
    rank lesions in opposite orders depending on which lens dominates.
    """

    #: Vectorized, deliberately -- not "parallel". Both expensive lenses are
    #: bound to a resource that a cohort should read ONCE, and that cannot be
    #: shared across processes: the structural lens caches the voxelized
    #: tractogram on the instance (``_voxelized_tractogram_cache``) and the
    #: functional lens streams the whole connectome. Under the loky backend
    #: each worker unpickles its own copy of the analysis, so the tractogram
    #: cache is rebuilt per worker and its footprint multiplies by the worker
    #: count (for dTOR-985 the structural lens peaks ~2.5 GB and retains
    #: ~1.3 GB *per worker*). The vectorized strategy hands :meth:`run_batch`
    #: the whole cohort in ONE process, which both keeps that cache benefit
    #: (one tractogram load per batch, exactly as the previous "sequential"
    #: strategy did) and lets the functional lens invert its loop to
    #: ``for connectome batch: for lesion:`` -- one pass over the connectome
    #: for the whole cohort instead of one pass per lesion. This matches the
    #: other connectome analysis (FNM, also "vectorized").
    batch_strategy: str = "vectorized"

    #: The ``method`` entity of the pipeline this class implements. A
    #: subclass overrides it; everything else about the pipeline -- its
    #: display name, and the commands its errors tell a user to run -- is
    #: looked up in the registry rather than hardcoded here.
    pipeline_method = "ntf"

    #: User-facing name; the class name 'Fingerprint' remains the results
    #: key and registry identifier. Looked up in the pipeline registry by
    #: ``pipeline_method`` so it stays in sync with a single source of
    #: truth; resolves on the class itself (see ``_ClassProperty``) since
    #: callers such as ``cli/main.py`` read it without an instance.
    @_ClassProperty
    def display_name(cls) -> str:
        return get_pipeline(cls.pipeline_method).display_name

    #: Structural aggregates the lens can report as its primary ``value``.
    STRUCTURAL_SCORES = ("mean", "share", "both")

    #: How the functional lens scores a lesion. ``temporal`` (default) is
    #: the seed-timeseries pipeline (needs the connectome at run time);
    #: ``spatial`` reads the prepared per-target functional NETWORK MAPS
    #: under the lesion (mean of in-lesion voxels; no connectome needed);
    #: ``both`` emits one result per method.
    FUNCTIONAL_SCORES = ("temporal", "spatial", "both")

    #: Aggregates the spatial functional method can report as ``value``:
    #: the in-lesion mean of the network map ("mean", size-independent) or
    #: the fraction of the target's whole-map positive mass that the lesion
    #: covers ("share", size-coupled) -- the spatial counterpart of the
    #: structural lens's aggregate of the same name.
    SPATIAL_SCORES = ("mean", "share", "both")

    #: Per-subject normalization of a fingerprint ACROSS its targets, applied
    #: to every lens after scoring. "demean" subtracts the subject's mean over
    #: targets; "zscore" also divides by their standard deviation.
    NORMALIZATIONS = ("none", "demean", "zscore")

    #: Metadata entries normalized alongside ``value``: the alternative
    #: aggregates of the same fingerprint. Statistics and counts (t, sd, se,
    #: n_subjects) are left in their own units -- rescaling them across
    #: targets would be meaningless.
    _NORMALIZED_METADATA = ("value", "mean", "share")

    def __init__(
        self,
        refset_dir: str | Path,
        lenses: list[str] | None = None,
        connectome_path: str | Path | None = None,
        tractogram_path: str | Path | None = None,
        structural_score: str = "mean",
        functional_score: str = "temporal",
        spatial_score: str = "mean",
        normalize_targets: str = "none",
        verbose: bool = False,
        keep_intermediate: bool = False,
    ) -> None:
        super().__init__(verbose=verbose, keep_intermediate=keep_intermediate)
        if structural_score not in self.STRUCTURAL_SCORES:
            raise ValueError(
                f"structural_score must be one of {self.STRUCTURAL_SCORES}, "
                f"got {structural_score!r}."
            )
        self.structural_score = structural_score
        if functional_score not in self.FUNCTIONAL_SCORES:
            raise ValueError(
                f"functional_score must be one of {self.FUNCTIONAL_SCORES}, "
                f"got {functional_score!r}."
            )
        self.functional_score = functional_score
        if spatial_score not in self.SPATIAL_SCORES:
            raise ValueError(
                f"spatial_score must be one of {self.SPATIAL_SCORES}, " f"got {spatial_score!r}."
            )
        self.spatial_score = spatial_score
        #: (set, target) -> total positive mass of that network map, the
        #: ``share`` denominator. Constant across subjects; see
        #: :meth:`_spatial_positive_mass`.
        self._spatial_mass_cache: dict[tuple[str, str, str], float] = {}
        #: (affine, shape) -> (left, right) voxel masks; see
        #: :meth:`_hemisphere_masks`.
        self._hemi_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        #: Lazily-read overlap map and its one-time missing-file warning.
        self._overlap_map_data: np.ndarray | None = None
        self._overlap_missing_warned = False
        if normalize_targets not in self.NORMALIZATIONS:
            raise ValueError(
                f"normalize_targets must be one of {self.NORMALIZATIONS}, "
                f"got {normalize_targets!r}."
            )
        self.normalize_targets = normalize_targets
        self.refset_dir = Path(refset_dir)
        if not self.refset_dir.exists():
            pipeline = self._pipeline
            raise ReferenceSetError(
                f"{pipeline.dir_flag} does not exist: {self.refset_dir}. Fetch the "
                f"bundled {pipeline.domain} set first: "
                f"'{pipeline.fetch_command} --output-dir {self.refset_dir}'."
            )
        self.connectome_path = Path(connectome_path) if connectome_path is not None else None
        if self.connectome_path is not None and not self.connectome_path.exists():
            raise ReferenceSetError(f"--connectome-path does not exist: {self.connectome_path}")
        self.tractogram_path = Path(tractogram_path) if tractogram_path is not None else None
        if self.tractogram_path is not None and not self.tractogram_path.exists():
            raise ReferenceSetError(f"--tractogram-path does not exist: {self.tractogram_path}")
        self._requested_lenses = list(lenses) if lenses is not None else None

        self._refsets: dict[str, ReferenceMapSet] = self._load_sets()
        self._functional_products: dict[str, FunctionalProduct] = {}
        self._structural_products: dict[str, StructuralProduct] = {}
        self._lenses_by_set: dict[str, list[str]] = self._resolve_lenses()

        # Single-slot cache for the voxelized tractogram, keyed by the lesion
        # grid (affine bytes + shape). After BaseAnalysis every subject shares
        # the TARGET grid, so a sequential batch run loads and voxelizes the
        # tractogram exactly once instead of once per subject.
        self._voxelized_tractogram_cache: tuple[Any, tuple] | None = None

        # Computation space: the base machinery transforms the lesion into
        # the atlas's normalization space.
        first = next(iter(self._refsets.values()))
        self.TARGET_SPACE = first.space
        self.TARGET_RESOLUTION = first.resolution

    # ------------------------------------------------------------------
    # Construction-time resolution
    # ------------------------------------------------------------------

    @property
    def _pipeline(self):
        """The registry entry for :attr:`pipeline_method` -- the source of
        this instance's error-message vocabulary (flag name, fetch/prepare
        commands)."""
        return get_pipeline(self.pipeline_method)

    def _prepare_hint(self, set_name: str, extra_flag: str = "") -> str:
        pipeline = self._pipeline
        hint = f"{pipeline.prepare_command} {pipeline.dir_flag} {self.refset_dir}"
        return f"{hint} {extra_flag}".rstrip()

    def _load_sets(self) -> dict[str, ReferenceMapSet]:
        """Load the atlas (one prepared reference-map set = one directory).

        Kept as a single-entry ``{name: set}`` dict: every downstream loop
        (lens resolution, result naming ``fingerprint_<set>_<lens>``) keys
        on the set name recorded in the atlas's provenance.
        """
        if not (self.refset_dir / "provenance.json").exists():
            pipeline = self._pipeline
            raise ReferenceSetError(
                f"{self.refset_dir} is not a prepared reference-map set (no "
                f"provenance.json). Fetch the bundled {pipeline.domain} set "
                f"first: {pipeline.fetch_command} --output-dir {self.refset_dir}"
            )
        refset = load_set(self.refset_dir)
        return {refset.name: refset}

    def _try_load_functional(self, set_name: str) -> FunctionalProduct | None:
        try:
            return load_functional_product(self.refset_dir)
        except ReferenceSetError:
            return None

    def _try_load_structural(self, set_name: str) -> StructuralProduct | None:
        try:
            return load_structural_product(self.refset_dir)
        except ReferenceSetError:
            return None

    def _resolve_lenses(self) -> dict[str, list[str]]:
        requested = self._requested_lenses
        if requested is not None:
            invalid = sorted(set(requested) - set(VALID_LENSES))
            if invalid:
                raise ReferenceSetError(
                    f"Unknown lens(es): {', '.join(invalid)}. "
                    f"Valid lenses: {', '.join(VALID_LENSES)}."
                )
            if "structural" in requested and self.tractogram_path is None:
                raise ReferenceSetError(
                    "Structural lens requested but no tractogram_path was provided. "
                    "Pass the tractogram the structural product was built from "
                    "(CLI: --struct-connectome-path)."
                )
            if (
                "functional" in requested
                and self._wants_functional_temporal
                and self.connectome_path is None
            ):
                raise ReferenceSetError(
                    "Functional lens requested but no connectome_path was provided. "
                    "Pass the connectome the functional product was built from "
                    "(CLI: --func-connectome-path), or use --functional-score "
                    "spatial to read the prepared functional network maps instead."
                )

        lenses_by_set: dict[str, list[str]] = {}
        for name in self._refsets:
            if requested is not None:
                selected = []
                for lens in VALID_LENSES:  # canonical order
                    if lens not in requested:
                        continue
                    if lens == "structural":
                        prod = self._try_load_structural(name)
                        if prod is None:
                            raise ReferenceSetError(
                                f"Structural lens requested but no structural product "
                                f"exists for set '{name}'. Build it with: "
                                f"{self._prepare_hint(name, '--struct-connectome-path <tractogram.tck>')}"
                            )
                        self._structural_products[name] = prod
                    elif lens == "functional":
                        if self._wants_functional_temporal:
                            prod = self._try_load_functional(name)
                            if prod is None:
                                raise ReferenceSetError(
                                    f"Functional lens requested but no functional product "
                                    f"exists for set '{name}'. Build it with: "
                                    f"{self._prepare_hint(name, '--func-connectome-path <connectome>')}"
                                )
                            self._functional_products[name] = prod
                        if self._wants_functional_spatial:
                            self._check_networkmaps(name)
                    selected.append(lens)
            else:
                selected = ["focal"]
                if self.tractogram_path is not None:
                    prod = self._try_load_structural(name)
                    if prod is not None:
                        self._structural_products[name] = prod
                        selected.append("structural")
                if self.connectome_path is not None:
                    fprod = self._try_load_functional(name)
                    if fprod is not None:
                        self._functional_products[name] = fprod
                        selected.append("functional")
            lenses_by_set[name] = selected
        return lenses_by_set

    # ------------------------------------------------------------------
    # BaseAnalysis contract
    # ------------------------------------------------------------------

    def _validate_inputs(self, mask_data: SubjectData) -> None:
        data = mask_data.mask_img.get_fdata()
        if not np.all(np.isin(np.unique(data), [0, 1])):
            raise ValueError("Fingerprint requires a binary lesion mask (0 and 1 only).")

    @property
    def _needs_structural(self) -> bool:
        return any("structural" in lenses for lenses in self._lenses_by_set.values())

    @property
    def _wants_functional_temporal(self) -> bool:
        return self.functional_score in ("temporal", "both")

    @property
    def _wants_functional_spatial(self) -> bool:
        return self.functional_score in ("spatial", "both")

    def _networkmap_path(self, target: str) -> Path:
        return self.refset_dir / f"target-{target}_lens-functional_networkmap.nii.gz"

    def _overlap_map_path(self) -> Path:
        return self.refset_dir / "lens-functional_desc-overlap_map.nii.gz"

    def _hemisphere_masks(self, affine: np.ndarray, shape: tuple[int, ...]):
        """Left/right voxel masks for a grid, from world x sign.

        Cached per (affine, shape). Templates in MNI space put the
        interhemispheric midline at world x = 0, so the sign of a voxel's
        world x IS its hemisphere -- no atlas needed. Voxels sitting exactly
        on x = 0 belong to neither: they straddle the midline, and counting
        them in both hemispheres would double-count that slab while counting
        them in one would silently bias every left/right comparison.
        """
        key = (tuple(np.asarray(affine).ravel().tolist()), tuple(shape))
        cached = self._hemi_cache.get(key)
        if cached is None:
            idx = np.indices(shape).reshape(3, -1)
            world_x = (
                affine[0, 0] * idx[0] + affine[0, 1] * idx[1] + affine[0, 2] * idx[2] + affine[0, 3]
            ).reshape(shape)
            cached = (world_x < 0, world_x > 0)
            self._hemi_cache[key] = cached
        return cached

    def _overlap_score(
        self, set_name: str, mask_data: SubjectData, lesion: np.ndarray | None = None
    ) -> float | None:
        """Mean effective number of co-present networks under the lesion.

        One scalar per lesion, read off the prepared overlap map -- a
        placement statistic, not a fingerprint: it says whether the lesion
        sits somewhere selective (few networks converge) or promiscuous
        (many do), which the 22-target profile cannot express because it is
        normalized within lesion.

        Read the number as a RELATIVE measure across lesions, not as a literal
        count of distinct systems. The targets are heavily collinear (in the
        bundled NT atlas, 23 pairs at |r| >= 0.70), so near-duplicate targets
        are counted as separate systems and the value overstates how many
        INDEPENDENT systems are present.

        Returns None when the atlas predates the overlap map, so an older
        prepared atlas still scores its fingerprint instead of failing over an
        enrichment.
        """
        path = self._overlap_map_path()
        if not path.exists():
            if not self._overlap_missing_warned:
                logger.warning(
                    "Set '%s': no overlap map at %s, so the functional overlap score is "
                    "omitted. It is written by %s.",
                    set_name,
                    path.name,
                    self._prepare_hint(set_name, "--func-connectome-path <connectome> --overwrite"),
                )
                self._overlap_missing_warned = True
            return None

        import nibabel as nib

        if self._overlap_map_data is None:
            self._overlap_map_data = np.asarray(nib.load(path).dataobj)
        if lesion is None:
            lesion = self._lesion_on_set_grid(self._refsets[set_name], mask_data.mask_img)
        if self._overlap_map_data.shape != lesion.shape:
            raise ReferenceSetError(
                f"Overlap map for set '{set_name}' is not on the atlas grid "
                f"({self._overlap_map_data.shape} vs {lesion.shape}); rebuild with "
                f"{self._prepare_hint(set_name, '--func-connectome-path <connectome> --overwrite')}"
            )
        vals = self._overlap_map_data[lesion]
        vals = vals[np.isfinite(vals)]
        return float(vals.mean()) if vals.size else float("nan")

    def _check_networkmaps(self, set_name: str) -> None:
        missing = [
            t for t in self._refsets[set_name].targets if not self._networkmap_path(t).exists()
        ]
        if missing:
            raise ReferenceSetError(
                f"functional_score='{self.functional_score}' reads the functional "
                f"network maps, but {len(missing)} of them are missing from "
                f"{self.refset_dir} (e.g. {self._networkmap_path(missing[0]).name}). "
                f"They are written alongside the functional product: "
                f"{self._prepare_hint(set_name, '--func-connectome-path <connectome>')}"
            )

    @property
    def _functional_sets(self) -> list[str]:
        return [name for name, lenses in self._lenses_by_set.items() if "functional" in lenses]

    @property
    def _functional_temporal_sets(self) -> list[str]:
        """Sets whose functional lens needs the seed-timeseries pass (and
        hence the connectome) this run."""
        return self._functional_sets if self._wants_functional_temporal else []

    def _run_analysis(self, mask_data: SubjectData) -> dict[str, ParcelData]:
        intersecting_ids: np.ndarray | None = None
        if self._needs_structural:
            intersecting_ids = self._intersecting_streamline_ids(mask_data.mask_img)

        functional_stats: dict[str, dict[str, dict[str, float]]] = {}
        functional_sets = self._functional_temporal_sets
        if functional_sets:
            functional_stats = self._compute_functional_stats(
                [mask_data.mask_img],
                functional_sets,
                [str(mask_data.metadata.get("subject_id", "sub-unknown"))],
            )[0]

        return self._assemble_results(mask_data, intersecting_ids, functional_stats)

    def run_batch(self, mask_data_list: list[SubjectData]) -> list[SubjectData]:
        """Score a whole cohort, reading each shared input exactly once.

        The per-lesion work of every lens is cheap; the inputs are not. This
        is the same computation :meth:`_run_analysis` performs per subject,
        restructured so that the two expensive shared inputs are read once
        for the batch rather than once per subject:

        - the tractogram is loaded and voxelized once (the instance cache
          already did this for a sequential batch, and still does here);
        - the connectome is streamed once, with the functional lens' loop
          inverted to ``for connectome batch: for lesion:`` -- each batch
          file's timeseries is read once and every lesion's seed timecourse
          is extracted from it before it is dropped. Previously each subject
          re-read the entire connectome, so an N-lesion cohort paid N full
          passes over it (for GSP1000 that is N x ~96 GB of I/O).

        Numerically identical to running :meth:`BaseAnalysis.run` per
        subject: the same helpers are called with the same arguments, only
        in a different order.

        Called by :class:`~lacuna.batch.strategies.VectorizedStrategy`
        (selected via ``batch_strategy = "vectorized"``).

        A lesion that fails preparation or validation (wrong space, non-binary
        mask) is warned about and dropped, so one bad subject does not take
        the cohort down with it -- the same containment the per-subject batch
        strategies give. Failures of the SHARED inputs (a connectome that
        doesn't match the product, a tractogram with the wrong streamline
        count) still raise: they are wrong for every subject.
        """
        prepared_list: list[SubjectData] = []
        original_affines: list[np.ndarray] = []
        original_spaces: list[str | None] = []
        original_resolutions: list[float | None] = []
        for mask_data in mask_data_list:
            try:
                prepared, original_affine = self._prepare_input(mask_data)
                self._validate_inputs(prepared)
            except Exception as exc:
                subject_id = mask_data.metadata.get("subject_id", "unknown")
                warnings.warn(
                    f"Analysis failed for {subject_id}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            original_spaces.append(mask_data.space)
            original_resolutions.append(mask_data.resolution)
            prepared_list.append(prepared)
            original_affines.append(original_affine)

        if not prepared_list:
            warnings.warn(
                f"All {len(mask_data_list)} subject(s) failed preparation; "
                "no fingerprints computed.",
                RuntimeWarning,
                stacklevel=2,
            )
            return []

        intersecting_ids: list[np.ndarray | None] = [None] * len(prepared_list)
        if self._needs_structural:
            # Sequential, in this one process: the first lesion pays the
            # tractogram load + voxelization and the rest hit the cache.
            intersecting_ids = [
                self._intersecting_streamline_ids(prepared.mask_img)
                for prepared in progress_bar(
                    prepared_list,
                    desc="ntf: streamline intersection",
                    unit="lesion",
                    total=len(prepared_list),
                )
            ]

        functional_sets = self._functional_temporal_sets
        if functional_sets:
            functional_stats = self._compute_functional_stats(
                [prepared.mask_img for prepared in prepared_list],
                functional_sets,
                [
                    str(prepared.metadata.get("subject_id", "sub-unknown"))
                    for prepared in prepared_list
                ],
            )
        else:
            functional_stats = [{} for _ in prepared_list]

        results: list[SubjectData] = []
        assembly_iter = progress_bar(
            list(enumerate(prepared_list)),
            desc="ntf: fingerprints",
            unit="lesion",
            total=len(prepared_list),
        )
        for i, prepared in assembly_iter:
            results_dict = self._assemble_results(
                prepared, intersecting_ids[i], functional_stats[i]
            )
            results.append(
                self._finalize_results(
                    prepared,
                    results_dict,
                    original_affines[i],
                    original_spaces[i],
                    original_resolutions[i],
                )
            )
        return results

    def _assemble_results(
        self,
        mask_data: SubjectData,
        intersecting_ids: np.ndarray | None,
        functional_stats: dict[str, dict[str, dict[str, float]]],
    ) -> dict[str, ParcelData]:
        """Build one subject's ``{name: ParcelData}`` from precomputed lens inputs."""
        results: dict[str, ParcelData] = {}
        for name, lenses in self._lenses_by_set.items():
            refset = self._refsets[name]
            for lens in lenses:
                if lens == "focal":
                    lens_results = [self._focal_result(refset, mask_data)]
                elif lens == "structural":
                    lens_results = self._structural_results(name, intersecting_ids, mask_data)
                else:
                    lens_results = []
                    if self._wants_functional_temporal:
                        lens_results.append(self._functional_result(name, functional_stats[name], mask_data))
                    if self._wants_functional_spatial:
                        lens_results.extend(self._functional_spatial_results(name, mask_data))
                for result in lens_results:
                    results[result.name] = self._normalized(result)
        return results

    def _normalized(self, result: ParcelData) -> ParcelData:
        """Apply ``normalize_targets`` to one lens result, in place.

        The mode is always recorded, so a fingerprint file states what was
        done to it even when nothing was.
        """
        result.metadata = {**(result.metadata or {}), "normalize_targets": self.normalize_targets}
        if self.normalize_targets == "none":
            return result
        result.data = self._across_targets(result.data, result.name)
        for key in self._NORMALIZED_METADATA:
            values = result.metadata.get(key)
            if isinstance(values, dict) and set(values) == set(result.data):
                result.metadata[key] = self._across_targets(values, f"{result.name}.{key}")
        return result

    def _across_targets(self, values: dict[str, float], what: str) -> dict[str, float]:
        """Center (and for zscore, scale) one fingerprint over its targets.

        NaN targets are ignored by the mean/SD and stay NaN. A profile that
        cannot be normalized -- no finite targets, or, for zscore, fewer than
        two or no spread -- becomes all-NaN rather than a fabricated zero, and
        says so.
        """
        finite = np.array([v for v in values.values() if np.isfinite(v)], dtype=float)
        if finite.size == 0:
            return dict.fromkeys(values, float("nan"))
        scale = 1.0
        if self.normalize_targets == "zscore":
            scale = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
            if not scale > 0:
                logger.warning(
                    "Fingerprint: cannot z-score '%s' across targets (%d finite "
                    "target(s), spread %.3g); all target scores are NaN.",
                    what,
                    int(finite.size),
                    scale,
                )
                return dict.fromkeys(values, float("nan"))
        centre = float(finite.mean())
        return {t: (float(v) - centre) / scale for t, v in values.items()}

    # ------------------------------------------------------------------
    # Focal lens
    # ------------------------------------------------------------------

    def _focal_result(self, refset: ReferenceMapSet, mask_data: SubjectData) -> ParcelData:
        """Score in-lesion reference values, loudly when the lesion misses the set.

        A lesion with no overlap at all with the set's support (e.g. a
        cerebellar lesion against a cortex-only ROI-painted set) scores NaN
        for every target. NaN is the honest value -- there is no data, and
        emitting 0.0 would put the lesion at the set's mean and rank it as
        an ordinary result -- but a silent all-NaN fingerprint is not
        acceptable, so this warns naming the subject and set, and records
        ``n_voxels`` (0 in that case) in the result metadata so the count is
        visible in the sidecar.
        """
        from lacuna.reference.scoring import score_focal

        lesion = self._lesion_on_set_grid(refset, mask_data.mask_img)
        scores = score_focal(refset, lesion, aggregation="mean")
        n_voxels = self._focal_support_voxels(refset, lesion)

        if n_voxels == 0:
            subject_id = mask_data.metadata.get("subject_id", "sub-unknown")
            logger.warning(
                "Fingerprint focal lens: lesion for '%s' has zero overlap with "
                "reference-map set '%s' (%d lesion voxel(s), none of them inside "
                "the set's support). All %d target scores are NaN; the sidecar "
                "records n_voxels=0. Check that the lesion and the set cover the "
                "same territory -- an ROI-painted set only covers its "
                "parcellation's footprint.",
                subject_id,
                refset.name,
                int(np.count_nonzero(lesion)),
                len(refset.targets),
            )

        return ParcelData(
            name=f"fingerprint_{refset.name}_focal",
            data=scores,
            region_labels=list(refset.targets),
            aggregation_method="mean",
            metadata={
                "set": refset.name,
                "lens": "focal",
                "method": "mean",
                "n_voxels": n_voxels,
                "refset_dir": str(self.refset_dir),
            },
        )

    @staticmethod
    def _focal_support_voxels(refset: ReferenceMapSet, lesion: np.ndarray) -> int:
        """Number of lesion voxels that contribute to at least one target score.

        A voxel counts when it is nonzero in at least one of the set's maps,
        matching :func:`~lacuna.reference.scoring.score_focal`'s treatment of
        exact zeros as background. Zero here means every target is NaN.
        """
        overlap = np.zeros(lesion.shape, dtype=bool)
        for target in refset.targets:
            overlap |= (refset.pattern_map(target).get_fdata() != 0) & lesion
        return int(np.count_nonzero(overlap))

    @staticmethod
    def _lesion_on_set_grid(refset: ReferenceMapSet, mask_img: nib.Nifti1Image) -> np.ndarray:
        """Return the lesion as a boolean array on the set's exact voxel grid."""
        reference_img = refset.get_map(refset.targets[0])  # grid template only
        grids_match = mask_img.shape == reference_img.shape and np.allclose(
            mask_img.affine, reference_img.affine, atol=1e-4
        )
        if grids_match:
            return np.asarray(mask_img.dataobj).astype(bool)

        from nilearn.image import resample_to_img

        resampled = resample_to_img(
            mask_img,
            reference_img,
            interpolation="nearest",
            force_resample=True,
            copy_header=True,
        )
        return resampled.get_fdata().astype(bool)

    # ------------------------------------------------------------------
    # Structural lens
    # ------------------------------------------------------------------

    _VOXELIZE_CHUNK = 1_000_000  # points per affine-transform chunk

    def _voxelize_tractogram(
        self, affine: np.ndarray, shape: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Load the tractogram and map every point to the lesion voxel grid.

        Returns ``(voxels, in_bounds, offsets, lengths, n_streamlines)``:
        per-point ``int32`` voxel indices, their in-bounds mask, and the
        per-streamline segment offsets/lengths into the point axis.

        The result is cached on the instance keyed by the grid identity
        (affine bytes + shape): after BaseAnalysis every subject's lesion is
        on the shared TARGET grid, so a sequential batch run pays the load +
        voxelization cost once. Points stay float32 (the tck on-disk dtype)
        and the float64 affine transform runs in bounded chunks, so the
        transient footprint stays small even for multi-million-streamline
        tractograms. Streamline-count validation against the structural
        products happens once here, at load time.
        """
        import nibabel as nib_mod

        key = (np.asarray(affine, dtype=np.float64).tobytes(), tuple(shape))
        if (
            self._voxelized_tractogram_cache is not None
            and self._voxelized_tractogram_cache[0] == key
        ):
            return self._voxelized_tractogram_cache[1]

        tractogram = nib_mod.streamlines.load(str(self.tractogram_path))
        streamlines = tractogram.streamlines
        n_streamlines = len(streamlines)

        for name, prod in self._structural_products.items():
            n_product = prod.metadata.get("n_streamlines")
            if n_product is not None and int(n_product) != n_streamlines:
                raise ReferenceSetError(
                    f"Tractogram {self.tractogram_path} has {n_streamlines} streamlines "
                    f"but the structural product for set '{name}' was built from a "
                    f"tractogram with {int(n_product)} streamlines. The structural "
                    "product is indexed by streamline position in the tractogram it "
                    "was built from; pass that same tractogram, or rebuild the "
                    f"product with: "
                    f"{self._prepare_hint(name, f'--tractogram-path {self.tractogram_path}')}"
                )

        if n_streamlines == 0:
            empty = (
                np.zeros((0, 3), dtype=np.int32),
                np.zeros(0, dtype=bool),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                0,
            )
            self._voxelized_tractogram_cache = (key, empty)
            return empty

        lengths = np.fromiter((len(s) for s in streamlines), dtype=np.int64, count=n_streamlines)
        # float32 (the on-disk tck dtype) until the affine transform below.
        points = np.concatenate([np.asarray(s, dtype=np.float32) for s in streamlines], axis=0)
        del tractogram, streamlines

        inv_affine = np.linalg.inv(np.asarray(affine, dtype=np.float64))
        n_points = len(points)
        voxels = np.empty((n_points, 3), dtype=np.int32)
        for start in range(0, n_points, self._VOXELIZE_CHUNK):
            chunk = slice(start, min(start + self._VOXELIZE_CHUNK, n_points))
            transformed = nib_mod.affines.apply_affine(inv_affine, points[chunk])
            voxels[chunk] = np.round(transformed).astype(np.int32)
        del points

        upper = np.asarray(shape, dtype=np.int32)
        in_bounds = np.all((voxels >= 0) & (voxels < upper), axis=1)
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])

        result = (voxels, in_bounds, offsets, lengths, n_streamlines)
        self._voxelized_tractogram_cache = (key, result)
        return result

    def _intersecting_streamline_ids(self, mask_img: nib.Nifti1Image) -> np.ndarray:
        """Ids (original-tractogram order) of streamlines intersecting the lesion.

        Tests voxel membership of every streamline point against the lesion
        mask, using the cached voxelized tractogram (see the module
        docstring for why the intersection is computed directly rather than
        via an SNM mask-tractogram or ``tckedit``).

        Step-size assumption: membership is tested at the stored streamline
        points only, so a lesion traversed *between* two consecutive points
        is missed when the tracking step size exceeds the lesion voxel size.
        At MRtrix defaults (step ~0.5 x voxel size) every traversed voxel
        contains at least one point, so this is safe; tractograms with
        coarser steps than the lesion grid would need segment
        interpolation (not implemented in v1).
        """
        voxels, in_bounds, offsets, lengths, n_streamlines = self._voxelize_tractogram(
            mask_img.affine, mask_img.shape
        )
        if n_streamlines == 0:
            return np.zeros(0, dtype=np.int64)

        lesion = np.asarray(mask_img.dataobj).astype(bool)
        hit = np.zeros(len(voxels), dtype=bool)
        vb = voxels[in_bounds]
        hit[in_bounds] = lesion[vb[:, 0], vb[:, 1], vb[:, 2]]

        # np.add.reduceat misbehaves on zero-length segments (a repeated
        # offset yields the value AT that offset -- a point belonging to the
        # next streamline -- and a trailing empty streamline would index past
        # the end), so reduce over non-empty streamlines only; empty ones
        # can never intersect anything.
        per_streamline_hits = np.zeros(n_streamlines, dtype=np.int64)
        nonempty = lengths > 0
        if nonempty.any():
            per_streamline_hits[nonempty] = np.add.reduceat(hit, offsets[nonempty])
        return np.flatnonzero(per_streamline_hits > 0).astype(np.int64)

    def _structural_results(
        self, set_name: str, intersecting_ids: np.ndarray, mask_data: SubjectData
    ) -> list[ParcelData]:
        """Aggregate per-streamline weights over the intersecting streamlines.

        Two aggregates answer different questions; ``structural_score``
        selects which become results (``mean`` is the default; ``both``
        emits one result per aggregate — exported as ``desc-mean`` /
        ``desc-share`` fingerprint files). Each result carries both aggregates as
        ``mean``/``share`` TSV columns, so either file is self-describing:

        ``mean`` -- the **per-streamline mean**: the mean weight per
        disconnected streamline (under the default ``product`` rule, the
        mean z-scored endpoint-product weight). Deliberately insensitive to
        lesion size: it characterizes *what kind* of streamlines were cut.

        ``share`` -- the **disconnected-weight share**: the fraction of the
        tractogram's total raw weight for that target carried by the
        disconnected streamlines (Koch's ``Percent``-style readout) -- the
        normalized per-streamline *sum*, normalization being what makes a
        sum comparable across targets (raw sums carry each tracer's own
        density units; a sum of z-scored weights is just ``n * mean``). It
        answers *how much* of the target's connectivity was cut and grows
        with lesion size -- measured across 1,654 simulated lesions it
        correlates with lesion size at a median r of 0.93, so read it as a
        size-coupled quantity, not a profile. Computed from the
        whole-tractogram weight statistics as
        ``n_streamlines * (mean * sd_w + mean_w) / sum_w``, which is exact.

        Alongside those, emits a per-target standard error
        (``std / sqrt(n)`` across the intersecting streamlines, float64) so
        callers can see how precisely each target is estimated -- this is
        free, since the per-streamline values are already in hand. When the
        intersecting-streamline count is below ``_MIN_RELIABLE_STREAMLINES``,
        a warning names the subject and set: the mean itself is not wrong,
        but with only a handful of streamlines it can be dominated by noise
        (see the module-level comment on ``_MIN_RELIABLE_STREAMLINES``).

        A lesion that intersects NO streamline scores NaN for every target,
        the same convention :meth:`_focal_result` uses for a lesion that
        misses the set's support entirely, and for the same reason: there is
        no data, and 0.0 would put the lesion at the set's mean and rank it
        as an ordinary result. ``n_streamlines=0`` in the sidecar makes the
        count visible, and the reliability warning below fires (0 is below
        any floor) naming the subject and set.
        """
        prod = self._structural_products[set_name]
        n_intersecting = int(len(intersecting_ids))
        if n_intersecting == 0:
            scores = dict.fromkeys(prod.targets, float("nan"))
            se = dict.fromkeys(prod.targets, float("nan"))
        else:
            # The structural product stores RAW per-endpoint values so that
            # any combination rule can be applied here. The result is
            # cached on the product, so a cohort pays for it once per set.
            combined = prod.combined_values(_ENDPOINT_COMBINE)
            values = combined[intersecting_ids]  # (n_intersecting, k)
            means = values.mean(axis=0, dtype=np.float64)
            stds = values.std(axis=0, dtype=np.float64)
            se_values = stds / np.sqrt(n_intersecting)
            scores = {t: float(m) for t, m in zip(prod.targets, means, strict=True)}
            se = {t: float(v) for t, v in zip(prod.targets, se_values, strict=True)}

        if n_intersecting == 0:
            subject_id = mask_data.metadata.get("subject_id", "sub-unknown")
            logger.warning(
                "Fingerprint structural lens: lesion for '%s' intersects NO "
                "streamline of %s for reference-map set '%s'. All %d target "
                "scores are NaN; the sidecar records n_streamlines=0. Check "
                "that the lesion and the tractogram cover the same territory "
                "and are in the same space.",
                subject_id,
                self.tractogram_path,
                set_name,
                len(prod.targets),
            )
        elif n_intersecting < _MIN_RELIABLE_STREAMLINES:
            subject_id = mask_data.metadata.get("subject_id", "sub-unknown")
            logger.warning(
                "Fingerprint structural lens: lesion for '%s' intersects only "
                "%d streamline(s) in reference-map set '%s' (below the "
                "reliability floor of %d). The structural fingerprint is "
                "poorly sampled and should be interpreted alongside the "
                "per-target standard error reported in the sidecar's 'se' "
                "metadata.",
                subject_id,
                n_intersecting,
                set_name,
                _MIN_RELIABLE_STREAMLINES,
            )

        aggregates: dict[str, dict[str, float]] = {"mean": scores}
        if _ENDPOINT_COMBINE == "product":
            # The disconnected-weight share (see the docstring), exact via
            # the whole-tractogram raw-weight statistics. NaN mirrors mean:
            # no intersecting streamline (or a target with zero total
            # weight) is "no data", not a share of 0.
            stats = prod.product_weight_stats()
            share: dict[str, float] = {}
            for target in prod.targets:
                sum_w = stats["sum"][target]
                if n_intersecting == 0 or sum_w == 0:
                    share[target] = float("nan")
                else:
                    mean_w = stats["mean"][target]
                    sd_w = stats["sd"][target]
                    share[target] = float(n_intersecting * (scores[target] * sd_w + mean_w) / sum_w)
            aggregates["share"] = share
        elif self.structural_score in ("share", "both"):
            raise ReferenceSetError(
                f"structural_score={self.structural_score!r} requires the "
                f"'product' endpoint combination rule (got {_ENDPOINT_COMBINE!r}): "
                "the share is defined on raw product weights."
            )

        selected = (
            ("mean", "share") if self.structural_score == "both" else (self.structural_score,)
        )
        results = []
        for aggregate in selected:
            metadata = {
                "set": set_name,
                "lens": "structural",
                "method": aggregate,
                "structural_score": aggregate,
                "n_streamlines": n_intersecting,
                "se": se,
                "endpoint_combine": _ENDPOINT_COMBINE,
                "tractogram_path": str(self.tractogram_path),
                "refset_dir": str(self.refset_dir),
            }
            # Both aggregates ride along as TSV columns in every file.
            for agg_name, agg_values in aggregates.items():
                metadata[agg_name] = agg_values
            results.append(
                ParcelData(
                    name=f"fingerprint_{set_name}_structural_{aggregate}",
                    data=dict(aggregates[aggregate]),
                    region_labels=list(prod.targets),
                    aggregation_method=aggregate,
                    metadata=metadata,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Functional lens
    # ------------------------------------------------------------------

    def _lesion_voxel_indices(self, mask_img: nib.Nifti1Image, mask_info: dict) -> np.ndarray:
        """Indices of lesion voxels within the connectome's masked voxel axis.

        Same lookup-array approach as FNM's ``_get_mask_voxel_indices``:
        resample the lesion onto the connectome grid (unless already on it),
        then map lesion coordinates to flat connectome-voxel indices.
        """
        import nibabel as nib_mod

        mask_shape = mask_info["mask_shape"]
        mask_indices = mask_info["mask_indices"]
        mask_affine = mask_info["mask_affine"]

        grids_match = mask_img.shape == tuple(mask_shape) and np.allclose(
            mask_img.affine, mask_affine, atol=1e-4
        )
        if grids_match:
            lesion = np.asarray(mask_img.dataobj).astype(bool)
        else:
            from nilearn.image import resample_to_img

            template_img = nib_mod.Nifti1Image(np.zeros(mask_shape), mask_affine)
            resampled = resample_to_img(
                mask_img,
                template_img,
                interpolation="nearest",
                force_resample=True,
                copy_header=True,
            )
            lesion = resampled.get_fdata().astype(bool)

        lookup = np.full(tuple(mask_shape), -1, dtype=np.int64)
        lookup[mask_indices] = np.arange(len(mask_indices[0]), dtype=np.int64)
        flat = lookup[np.where(lesion)]
        return flat[flat >= 0]

    def _compute_functional_stats(
        self,
        mask_imgs: list[nib.Nifti1Image],
        set_names: list[str],
        subject_ids: list[str] | None = None,
    ) -> list[dict[str, dict[str, dict[str, float]]]]:
        """ONE pass over the connectome for ALL lesions; per set: value/t/sd.

        Loop order is ``for connectome batch file: for connectome subject:
        for lesion:`` -- deliberately, and this is the whole point of the
        method taking a list. The per-lesion work (a seed mean over the
        lesion's voxel columns plus one small least-squares fit) is trivial
        next to reading a connectome batch file, so the read is hoisted to
        the outermost loop: an N-lesion cohort streams the connectome once,
        not N times. The seed timecourses for all lesions are extracted from
        a batch's timeseries before it is dropped, and each connectome
        subject's stage-1 reference timeseries -- already precomputed in the
        prepare product -- is regressed against every lesion's seed in turn
        (product row matched by POSITION, with the subject-key equality check
        applied once per position).

        Returns one ``{set: stats}`` mapping per lesion, in input order.
        """
        from lacuna.analysis.functional_network_mapping import (
            extract_lesion_timeseries_batch,
        )
        from lacuna.assets.connectomes.functional_io import (
            list_connectome_batch_files,
            read_mask_info,
        )
        from lacuna.reference.scoring import score_functional_temporal

        products = {name: self._functional_products[name] for name in set_names}
        n_lesions = len(mask_imgs)

        batch_files = list_connectome_batch_files(self.connectome_path)
        mask_info = read_mask_info(batch_files[0])
        lesion_indices = [self._lesion_voxel_indices(img, mask_info) for img in mask_imgs]
        # A lesion with no connectome overlap is UNMEASURABLE here, so it
        # scores NaN for every target -- the convention the focal and
        # structural lenses already use, and for the same reason: these are
        # correlations, so 0.0 is a perfectly ordinary value ("no coupling
        # anywhere") and would read as a real measurement. Distinct from
        # score_functional_temporal's zero-variance rule, which concerns a
        # lesion that IS in the connectome but whose seed is flat for one
        # subject -- there 0 keeps one bad subject from poisoning the mean.
        overlapping = [i for i, idx in enumerate(lesion_indices) if len(idx) > 0]
        missing = [i for i in range(n_lesions) if i not in set(overlapping)]
        for i in missing:
            who = (
                subject_ids[i]
                if subject_ids is not None and i < len(subject_ids)
                else f"lesion #{i}"
            )
            logger.warning(
                "Fingerprint functional lens: lesion for '%s' has zero overlap with "
                "the connectome mask at %s. All target scores are NaN. Check that "
                "the lesion and the connectome cover the same territory and are in "
                "the same space.",
                who,
                self.connectome_path,
            )

        # values_by_set[set][lesion] -> one value vector per connectome subject.
        values_by_set: dict[str, list[list[np.ndarray]]] = {
            name: [[] for _ in range(n_lesions)] for name in set_names
        }

        if not overlapping:
            # No lesion overlaps the connectome: skip reading its timeseries
            # entirely. The connectome<->product identity is still validated
            # (cheaply, via the shape-only subject-key iteration) so a wrong
            # connectome fails loudly here too instead of returning silent
            # zeros.
            from lacuna.reference.products import iter_connectome_subject_keys

            position = 0
            for key in iter_connectome_subject_keys(self.connectome_path):
                for name, prod in products.items():
                    self._check_subject_key(name, position, key, prod)
                position += 1
            self._check_subject_count(products, position)

            for name, prod in products.items():
                for i in range(n_lesions):
                    values_by_set[name][i] = [
                        np.full(len(prod.targets), np.nan) for _ in range(len(prod.subject_keys))
                    ]
        else:
            from lacuna.reference.products import iter_batch_subject_timeseries

            position = 0
            batch_iter = progress_bar(
                batch_files,
                desc=f"ntf: connectome batches ({n_lesions} lesion(s))",
                unit="batch",
                total=len(batch_files),
            )
            for batch_file in batch_iter:
                # Stream one connectome subject at a time: a whole gsp1000
                # batch is ~5.5 GB in RAM (an observed OOM kill on real
                # cohorts), while a per-subject slice is ~110 MB and reads
                # just as fast (the files are chunked one subject per HDF5
                # chunk). Each lesion's seed timecourse is a mean over its
                # voxel columns of that slice.
                subject_index = 0
                for _n_in_batch, subject_ts in iter_batch_subject_timeseries(batch_file):
                    n_timepoints = int(subject_ts.shape[0])
                    key = subject_key(batch_file, subject_index)
                    seeds = {
                        i: extract_lesion_timeseries_batch(
                            subject_ts[None, :, :], lesion_indices[i]
                        )[0]
                        for i in overlapping
                    }
                    for name, prod in products.items():
                        self._check_subject_key(name, position, key, prod)
                        if prod.timeseries.shape[1] != n_timepoints:
                            raise ReferenceSetError(
                                f"Timepoint mismatch for set '{name}': the connectome has "
                                f"{n_timepoints} timepoints but the functional product "
                                f"was built with {prod.timeseries.shape[1]}."
                            )
                        reference_ts = {
                            target: prod.timeseries[position, :, j]
                            for j, target in enumerate(prod.targets)
                        }
                        for i in range(n_lesions):
                            if i not in seeds:
                                values_by_set[name][i].append(
                                    np.full(len(prod.targets), np.nan)
                                )
                                continue
                            scored = score_functional_temporal(reference_ts, seeds[i])
                            values_by_set[name][i].append(
                                np.array([scored[t] for t in prod.targets], dtype=np.float64)
                            )
                    position += 1
                    subject_index += 1

            self._check_subject_count(products, position)

        stats: list[dict[str, dict[str, dict[str, float]]]] = []
        for i in range(n_lesions):
            per_set: dict[str, dict[str, dict[str, float]]] = {}
            for name, prod in products.items():
                stacked = np.vstack(values_by_set[name][i])  # (n_subjects, k)
                per_set[name] = self._group_stats(prod.targets, stacked)
            stats.append(per_set)
        return stats

    def _check_subject_key(
        self, name: str, position: int, key: str, prod: FunctionalProduct
    ) -> None:
        """Hard-fail when the connectome's subject key differs from the product's."""
        n_stored = len(prod.subject_keys)
        if position < n_stored and prod.subject_keys[position] == key:
            return
        stored = (
            prod.subject_keys[position]
            if position < n_stored
            else "<none: product has fewer subjects>"
        )
        raise ReferenceSetError(
            f"Connectome subject key mismatch for set '{name}' at "
            f"position {position}: connectome yields '{key}' but the "
            f"functional product stores '{stored}'. The connectome at "
            f"{self.connectome_path} differs from the one used at "
            "prepare time; rerun with that connectome, or rebuild "
            f"the product with: "
            f"{self._prepare_hint(name, f'--connectome-path {self.connectome_path}')}"
        )

    def _check_subject_count(
        self, products: dict[str, FunctionalProduct], n_connectome: int
    ) -> None:
        """Hard-fail when the connectome yields fewer subjects than a product stores."""
        for name, prod in products.items():
            if n_connectome != len(prod.subject_keys):
                raise ReferenceSetError(
                    f"Connectome at {self.connectome_path} yields {n_connectome} subjects "
                    f"but the functional product for set '{name}' stores "
                    f"{len(prod.subject_keys)}. The connectome differs from the one used "
                    "at prepare time."
                )

    @staticmethod
    def _group_stats(targets: list[str], values: np.ndarray) -> dict[str, dict[str, float]]:
        """Aggregate per-connectome-subject correlations into the fingerprint.

        *values* holds one Pearson correlation per (connectome subject,
        target), Fisher-z transformed (``arctanh``) before averaging.

        The reason is variance stabilization, not bias: at ~120 timepoints
        the bias of a raw mean of correlations is negligible (<0.003, and
        not consistently signed). What is NOT negligible is that the spread
        of r depends strongly on its own magnitude -- measured across 1000
        simulated subjects at T=120, sd(r) falls from 0.096 at rho=0 to
        0.004 at rho=0.98, a 26x collapse driven purely by the bound at
        +/-1. Fisher z removes that dependence (var(z) ~ 1/(T-3),
        independent of rho).

        This matters because ``t`` and ``sd`` are reported. Since
        ``t = mean / (sd / sqrt(n))``, averaging raw correlations would give
        a strongly-coupled target an artificially small sd and so an
        inflated t, and a weakly-coupled one the reverse -- distorting the
        t column across targets, which is exactly the comparison a
        fingerprint is read for.

        Reported per target:

        ``value``
            Mean Fisher z across connectome subjects -- the fingerprint.
        ``t``
            ``mean / (sd / sqrt(n))`` with sample sd (ddof=1). This measures
            how *consistent* the coupling is across the normative connectome,
            NOT whether it is significant for the lesion: the connectome
            subjects are the reference sample, not a sample of patients, so
            with n in the hundreds almost any non-zero mean yields a large t.
            Read it as a stability indicator alongside ``value``.
        ``sd``
            Spread of the per-subject Fisher z. Redundant with ``t`` and
            ``value`` by construction (``sd = value * sqrt(n) / t``), kept
            because it is the directly interpretable quantity.

        No p-value is reported: there is no null hypothesis about the lesion
        that a test across normative connectome subjects would address.
        """
        n = values.shape[0]
        # Guard the arctanh asymptote: a subject-level |r| of exactly 1 is a
        # degenerate fit, not infinite evidence.
        z_per_subject = np.arctanh(np.clip(values, -1.0 + 1e-12, 1.0 - 1e-12))

        mean = z_per_subject.mean(axis=0)
        sd = z_per_subject.std(axis=0, ddof=1) if n > 1 else np.zeros_like(mean)

        with np.errstate(divide="ignore", invalid="ignore"):
            se = sd / np.sqrt(n)
            t = np.where(se > 0, mean / np.where(se > 0, se, 1.0), 0.0)
        t = np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)

        return {
            "value": {tg: float(v) for tg, v in zip(targets, mean, strict=True)},
            "t": {tg: float(v) for tg, v in zip(targets, t, strict=True)},
            "sd": {tg: float(v) for tg, v in zip(targets, sd, strict=True)},
            "n_subjects": int(n),
        }

    def _functional_result(
        self,
        set_name: str,
        stats: dict[str, dict[str, float]],
        mask_data: SubjectData,
    ) -> ParcelData:
        prod = self._functional_products[set_name]
        overlap = self._overlap_score(set_name, mask_data)
        metadata = {
            "set": set_name,
            "lens": "functional",
            "method": "temporal",
            "overlap": overlap,
            "value": stats["value"],
            "t": stats["t"],
            "sd": stats["sd"],
            "n_subjects": stats["n_subjects"],
            "connectome_path": str(self.connectome_path),
            "refset_dir": str(self.refset_dir),
        }
        return ParcelData(
            name=f"fingerprint_{set_name}_functional",
            data=dict(stats["value"]),
            region_labels=list(prod.targets),
            aggregation_method="temporal_correlation",
            metadata=metadata,
        )

    def _spatial_positive_mass(
        self,
        set_name: str,
        target: str,
        data: np.ndarray,
        hemi: str = "both",
        hemi_mask: np.ndarray | None = None,
    ) -> float:
        """Total positive mass of a target's network map -- the ``share`` denominator.

        Cached per (set, target): the spatial results are computed once per
        SUBJECT, and recomputing a whole-volume sum for every subject would
        make an N-lesion cohort pay N times for a constant.

        Summed over the map's own finite positive voxels. That is the same
        number as summing over the union of the set's nonzero voxels (the
        voxels excluded contribute zero by construction), so no cross-target
        support has to be built -- which also means an empty target cannot
        drag the denominator of the others, the way an intersection would.
        """
        key = (set_name, target, hemi)
        cached = self._spatial_mass_cache.get(key)
        if cached is None:
            keep = np.isfinite(data) & (data > 0)
            if hemi_mask is not None:
                keep &= hemi_mask
            positive = data[keep]
            cached = float(positive.sum()) if positive.size else 0.0
            self._spatial_mass_cache[key] = cached
        return cached

    def _functional_spatial_results(
        self, set_name: str, mask_data: SubjectData
    ) -> list[ParcelData]:
        """Read the prepared functional network maps under the lesion.

        Two aggregates per target -- ``mean``, the mean network-map value
        across in-lesion voxels (size-independent, the fingerprint shape),
        and ``share``, the fraction of that target's whole-map positive
        mass that falls inside the lesion (a Boes-style network-damage
        magnitude that grows with lesion size).
        ``spatial_score`` selects which become results (one ParcelData per
        selected aggregate, exported as ``desc-spatialmean`` /
        ``desc-spatialshare``); each result carries both aggregates as
        ``mean``/``share`` TSV columns. No connectome needed -- the
        network maps already average the voxelwise correlation across the
        connectome cohort at prepare time.

        ``share`` is the spatial counterpart of the structural lens's
        aggregate of the same name, and normalization buys the same thing
        here: a raw in-lesion sum carries each target's own map scale, so
        a target with a large network outscores a small one for reasons
        that have nothing to do with the lesion. Dividing by the target's
        total positive mass makes the number comparable ACROSS targets and
        gives it a unit -- the fraction of that target's map the lesion
        covers.

        Read it as a size-coupled quantity, not a profile: like the
        structural ``share`` it grows with lesion volume by construction.
        And read the denominator for what it is. For functional network
        maps it is the positive-coupling footprint of the target under the
        connectome used at prepare time -- NOT a receptor pool -- so a
        different connectome gives a different denominator for the same
        lesion. Only on raw tracer maps does "fraction of the target's
        total" correspond to anything like a fraction of a receptor pool.
        """
        import nibabel as nib

        refset = self._refsets[set_name]
        lesion = self._lesion_on_set_grid(refset, mask_data.mask_img)
        self._check_networkmaps(set_name)

        mean_vals: dict[str, float] = {}
        share: dict[str, float] = {}
        share_left: dict[str, float] = {}
        share_right: dict[str, float] = {}
        hemis: tuple[np.ndarray, np.ndarray] | None = None
        for target in refset.targets:
            netmap = nib.load(self._networkmap_path(target))
            data = np.asarray(netmap.dataobj)
            if hemis is None:
                hemis = self._hemisphere_masks(netmap.affine, data.shape)
            if data.shape != lesion.shape:
                raise ReferenceSetError(
                    f"Functional network map for target '{target}' is not on the "
                    f"atlas grid ({data.shape} vs {lesion.shape}); rebuild with "
                    f"{self._prepare_hint(set_name, '--func-connectome-path <connectome> --overwrite')}"
                )
            vals = data[lesion]
            vals = vals[np.isfinite(vals)]
            mean_vals[target] = float(vals.mean()) if vals.size else float("nan")
            total = self._spatial_positive_mass(set_name, target, data)
            share[target] = (
                float(vals[vals > 0].sum() / total) if vals.size and total > 0 else float("nan")
            )
            # Hemisphere shares normalize WITHIN the hemisphere, not against
            # the whole-map total. The maps are not left-right symmetric, so a
            # whole-map denominator would make a left lesion score lower than
            # an identical right one purely because that target carries less
            # mass on the left -- which is a property of the atlas, not of the
            # lesion. Within-hemisphere denominators make the two sides
            # directly comparable, at the cost of losing additivity
            # (left + right no longer sums to `share`).
            for hemi_name, hemi_mask, out in (
                ("left", hemis[0], share_left),
                ("right", hemis[1], share_right),
            ):
                hemi_total = self._spatial_positive_mass(
                    set_name, target, data, hemi=hemi_name, hemi_mask=hemi_mask
                )
                hemi_vals = data[lesion & hemi_mask]
                hemi_vals = hemi_vals[np.isfinite(hemi_vals)]
                # NaN only when the DENOMINATOR is empty -- that target has no
                # mass in this hemisphere, so the question is undefined. A
                # lesion that simply does not reach this hemisphere scores 0.0:
                # it destroyed none of that side, which is a measurement, not a
                # missing value. Returning NaN there would put a NaN column on
                # every unilateral lesion.
                out[target] = (
                    float(hemi_vals[hemi_vals > 0].sum() / hemi_total)
                    if hemi_total > 0
                    else float("nan")
                )

        n_voxels = int(np.count_nonzero(lesion))
        if not any(np.isfinite(v) for v in mean_vals.values()):
            subject_id = mask_data.metadata.get("subject_id", "sub-unknown")
            logger.warning(
                "Fingerprint functional (spatial): lesion for '%s' has zero overlap "
                "with the functional network maps of set '%s'; all target scores "
                "are NaN.",
                subject_id,
                set_name,
            )

        overlap = self._overlap_score(set_name, mask_data, lesion)
        aggregates = {"mean": mean_vals, "share": share}
        selected = ("mean", "share") if self.spatial_score == "both" else (self.spatial_score,)
        results = []
        for aggregate in selected:
            values = aggregates[aggregate]
            results.append(
                ParcelData(
                    name=f"fingerprint_{set_name}_functional_spatial{aggregate}",
                    data=dict(values),
                    region_labels=list(refset.targets),
                    aggregation_method=f"spatial_{aggregate}",
                    metadata={
                        "set": set_name,
                        "lens": "functional",
                        "method": f"spatial{aggregate}",
                        "value": dict(values),
                        "mean": dict(mean_vals),
                        "share": dict(share),
                        "share_left": dict(share_left),
                        "share_right": dict(share_right),
                        "overlap": overlap,
                        "spatial_score": self.spatial_score,
                        "n_voxels": n_voxels,
                        "refset_dir": str(self.refset_dir),
                    },
                )
            )
        return results

    # ------------------------------------------------------------------
    # Provenance
    # ------------------------------------------------------------------

    def _get_parameters(self) -> dict[str, Any]:
        params = super()._get_parameters()
        params.update(
            {
                "refset_dir": str(self.refset_dir),
                "functional_score": self.functional_score,
                "spatial_score": self.spatial_score,
                "sets": list(self._refsets),
                "lenses_by_set": {k: list(v) for k, v in self._lenses_by_set.items()},
                "connectome_path": (
                    str(self.connectome_path) if self.connectome_path is not None else None
                ),
                "tractogram_path": (
                    str(self.tractogram_path) if self.tractogram_path is not None else None
                ),
                "structural_score": self.structural_score,
                "normalize_targets": self.normalize_targets,
            }
        )
        return params
