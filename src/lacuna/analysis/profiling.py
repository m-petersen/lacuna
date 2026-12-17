"""Lesion profiling analysis: relate a lesion to named reference-map sets.

For each prepared :class:`~lacuna.reference.types.ReferenceMapSet` (under a
``lacuna prepare ntp`` output directory) the analysis reads out the lesion
through up to three lenses:

- **focal** -- mean reference value across in-lesion voxels
  (:func:`lacuna.reference.scoring.score_focal`);
- **structural** -- mean per-streamline weight over the streamlines that
  intersect the lesion; a streamline's weight is the product of its two raw
  endpoint values, z-scored across the tractogram (Koch-style, see
  :meth:`~lacuna.reference.products.StructuralProduct.combined_values`);
- **functional** -- the prepared per-target functional network map is read
  under the lesion. Those maps average each voxel's correlation with the
  target's stage-1 reference timeseries across the connectome cohort at
  PREPARE time, so no connectome is touched at run time.

Each set x lens yields one :class:`~lacuna.core.data_types.ParcelData` named
``profile_<set>_<lens>`` with ``{target: value}`` data.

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
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lacuna.analysis.base import BaseAnalysis
from lacuna.core.data_types import ParcelData
from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.pipelines import get_pipeline
from lacuna.reference.products import (
    StructuralProduct,
    load_structural_product,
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
# experiment comparing focal/structural/functional profiles across a
# 23-lesion cohort found a lesion with 43 intersecting streamlines whose
# structural profile agreed with its functional profile at rho = 0.02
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
_ENDPOINT_COMBINE = get_pipeline("ntp").endpoint_combine


class _ClassProperty:
    """A read-only property that resolves on the CLASS, not just an instance.

    ``display_name`` is read both on instances and directly on the class
    (``cli/main.py`` looks it up via ``get_analysis(name).display_name``
    without instantiating), so a plain ``@property`` will not do -- those
    only resolve through an instance. This descriptor calls *fget* with
    whichever class the attribute was looked up on (``owner``), which for a
    subclass is that subclass, not :class:`Profiling` -- so a future
    pipeline subclass that only overrides ``pipeline_method`` picks up its
    own registry entry automatically.
    """

    def __init__(self, fget):
        self.fget = fget

    def __get__(self, obj, owner):
        return self.fget(owner)


class Profiling(BaseAnalysis):
    """Relate a lesion to reference-map sets through focal/structural/functional lenses.

    Parameters
    ----------
    refset_dir : str or Path
        The atlas directory. Either one prepared reference set
        (provenance.json, one normalized NIfTI per target, the optional
        per-lens products), or -- the bundled ntp layout -- one such set per
        source in a subdirectory (``pet/``, ``mrna/``).
    sources : sequence of str or None
        Which sources to score when *refset_dir* holds several (ntp: "pet",
        "mrna"). None (default) scores the pipeline's default sources (ntp:
        pet). Each scored set's results record their ``source``.
    lenses : list[str] or None
        Lenses to compute (``"focal"``, ``"structural"``, ``"functional"``).
        None (default) auto-selects per set: focal always; structural when a
        structural product exists and *tractogram_path* is given; functional
        when the per-target network maps exist. Explicitly requested lenses
        hard-fail with an actionable error when their product is missing.
    tractogram_path : str or Path or None
        Tractogram (``.tck``) for the structural lens. Must be the same
        tractogram the structural product was built from (validated via
        streamline count).
    focal_score : {"mean", "share", "both"}, default "mean"
        Which focal aggregates to emit. ``mean`` (the default) is the mean of
        the in-lesion PATTERN values (size-independent: the profile
        shape); ``share`` is the fraction of the target's total DENSITY
        inside the lesion (size-coupled). Share is taken on the density
        because a sum needs a non-negative quantity with a real total -- on
        tracer maps it is literally the fraction of that target's binding the
        lesion covers, and it therefore needs a set whose densities are
        recoverable. ``both`` emits one result per aggregate, exported as
        ``desc-mean`` / ``desc-share``.
    structural_score : {"mean", "share", "both"}, default "mean"
        Which structural aggregates to emit as results. ``mean`` (the
        default) is the per-streamline mean weight over the interrupted
        streamlines (size-independent: what kind of streamlines were cut);
        ``share`` is the disconnected-weight share, the fraction of the
        tractogram's total weight for the target carried by the interrupted
        streamlines (size-coupled: how much of the target's connectivity
        was cut). ``both`` emits one result per aggregate
        (``..._structural_mean`` / ``..._structural_share``, exported as
        ``desc-mean`` / ``desc-share`` profile files). Each file always
        carries both aggregates as ``mean``/``share`` TSV columns.
    functional_score : {"mean", "share", "both"}, default "mean"
        Which functional aggregates to emit. The lens reads the prepared
        per-target network maps under the lesion, so **no connectome is
        needed at run time**. ``mean`` (the default) is the in-lesion mean
        of the network map (size-independent: the profile shape);
        ``share`` is the fraction of the target's whole-map positive mass
        inside the lesion (size-coupled). Read that denominator for what it
        is: the target's positive-coupling footprint under the connectome
        used at PREPARE time, not a receptor pool. ``both`` emits one result
        per aggregate, exported as ``desc-mean`` / ``desc-share``; every file
        carries both aggregates plus ``share_left``/``share_right`` as TSV
        columns.
    normalize_targets : {"none", "demean", "zscore"}, default "none"
        Normalize each subject's profile ACROSS its targets before it is
        written. ``demean`` subtracts that subject's mean over targets;
        ``zscore`` also divides by their standard deviation. Both remove the
        overall magnitude of the profile -- which for most lenses tracks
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
    **Cross-lens magnitudes are not comparable.** The three lenses' profile
    *shapes* (the relative ranking of targets within one lesion) agree well --
    a cross-lens experiment across a 23-lesion cohort found within-lesion
    Spearman correlations of 0.56-0.79 between lens pairs. Their *magnitudes*
    do not: the same experiment found the profile L2 norm of the focal and
    functional lenses anti-correlated at rho = -0.555 across lesions (and
    structural vs. functional at rho = -0.364; both measured under the
    earlier joint-fit/endpoint-mean pipeline -- the mechanism carries over).
    This is mechanistic, not noise -- the structural lens's per-streamline
    mean regresses toward the tractogram-wide average as the
    intersecting-streamline count grows (shrinking magnitude), while the
    functional lens's magnitude grows with seed signal-to-noise (largely
    streamline/network connectivity, not NT extremity). Concretely: a lesion
    with an extreme focal or structural profile tends to have a muted
    functional one, and vice versa.
    Combining lenses for downstream modelling (e.g. concatenating
    ``profile_<set>_focal``, ``_structural`` and ``_functional`` into one
    feature vector) therefore requires standardizing each lens's profile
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
    pipeline_method = "ntp"

    #: User-facing name; the class name 'Profiling' remains the results
    #: key and registry identifier. Looked up in the pipeline registry by
    #: ``pipeline_method`` so it stays in sync with a single source of
    #: truth; resolves on the class itself (see ``_ClassProperty``) since
    #: callers such as ``cli/main.py`` read it without an instance.
    @_ClassProperty
    def display_name(cls) -> str:
        return get_pipeline(cls.pipeline_method).display_name

    #: Structural aggregates the lens can report as its primary ``value``.
    STRUCTURAL_SCORES = (
        "mean",
        "share",
        "shareleft",
        "shareright",
        "shareinter",
        "diversity",
        "all",
    )

    #: Aggregates the functional lens can report as ``value``. The lens reads
    #: the prepared per-target functional NETWORK MAPS under the lesion, so no
    #: connectome is needed at run time. ``mean`` is the in-lesion mean
    #: (size-independent); ``share`` the fraction of the target's whole-map
    #: positive mass the lesion covers (size-coupled).
    FUNCTIONAL_SCORES = ("mean", "share", "shareleft", "shareright", "diversity", "all")

    #: Aggregates the focal lens can report as ``value``: the in-lesion mean
    #: of the target's PATTERN ("mean", size-independent) or the fraction of
    #: the target's total DENSITY the lesion covers ("share", size-coupled).
    FOCAL_SCORES = ("mean", "share", "shareleft", "shareright", "diversity", "all")

    #: Aggregates the spatial functional method can report as ``value``:
    #: the in-lesion mean of the network map ("mean", size-independent) or
    #: the fraction of the target's whole-map positive mass that the lesion
    #: covers ("share", size-coupled) -- the spatial counterpart of the
    #: structural lens's aggregate of the same name.

    #: Per-subject normalization of a profile ACROSS its targets, applied
    #: to every lens after scoring. "demean" subtracts the subject's mean over
    #: targets; "zscore" also divides by their standard deviation.
    NORMALIZATIONS = ("none", "demean", "zscore")

    #: Metadata entries normalized alongside ``value``: the alternative
    #: aggregates of the same profile. Statistics and counts (t, sd, se,
    #: n_subjects) are left in their own units -- rescaling them across
    #: targets would be meaningless.
    _NORMALIZED_METADATA = ("value", "mean", "share")

    def __init__(
        self,
        refset_dir: str | Path,
        lenses: list[str] | None = None,
        sources: Sequence[str] | None = None,
        tractogram_path: str | Path | None = None,
        structural_score: str = "mean",
        functional_score: str = "mean",
        focal_score: str = "mean",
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
        if focal_score not in self.FOCAL_SCORES:
            raise ValueError(
                f"focal_score must be one of {self.FOCAL_SCORES}, got {focal_score!r}."
            )
        self.focal_score = focal_score
        if functional_score not in self.FUNCTIONAL_SCORES:
            raise ValueError(
                f"functional_score must be one of {self.FUNCTIONAL_SCORES}, "
                f"got {functional_score!r}."
            )
        self.functional_score = functional_score
        #: (set, target) -> total positive mass of that network map, the
        #: ``share`` denominator. Constant across subjects; see
        #: :meth:`_spatial_positive_mass`.
        self._spatial_mass_cache: dict[tuple[str, str, str], float] = {}
        #: (set, target) -> (network map array, affine); see
        #: :meth:`_networkmap_array`.
        self._networkmap_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = (
            {}
        )
        #: (affine, shape) -> (left, right) voxel masks; see
        #: :meth:`_hemisphere_masks`.
        self._hemi_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        #: Lazily-read diversity map and its one-time missing-file warning.
        self._diversity_map_data: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._diversity_missing_warned: set[tuple[str, str]] = set()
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
        self.tractogram_path = Path(tractogram_path) if tractogram_path is not None else None
        if self.tractogram_path is not None and not self.tractogram_path.exists():
            raise ReferenceSetError(f"--tractogram-path does not exist: {self.tractogram_path}")
        self._requested_lenses = list(lenses) if lenses is not None else None
        self._requested_sources = tuple(sources) if sources is not None else None
        #: set name -> its directory / its source (None for a flat set).
        self._set_dirs: dict[str, Path] = {}
        self._set_sources: dict[str, str | None] = {}

        self._refsets: dict[str, ReferenceMapSet] = self._load_sets()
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
        """Load the reference set(s) to score, keyed by set name.

        Every downstream loop (lens resolution, result naming
        ``profile_<set>_<lens>``) keys on the set name recorded in each
        set's provenance; the directory and source of each are kept beside
        it, because products and network maps live in the set's OWN
        directory.
        """
        from lacuna.reference.pipelines import resolve_set_dirs

        pipeline = self._pipeline
        requested = self._requested_sources
        if requested is None:
            requested = pipeline.default_sources or None
        sets: dict[str, ReferenceMapSet] = {}
        for source, set_dir in resolve_set_dirs(self.refset_dir, pipeline, requested).items():
            refset = load_set(set_dir)
            if refset.name in sets:
                raise ReferenceSetError(
                    f"Sources {self._set_sources[refset.name]} and {source} under "
                    f"{self.refset_dir} are both named '{refset.name}'; set names must "
                    "be unique, since results are named after them."
                )
            sets[refset.name] = refset
            self._set_dirs[refset.name] = set_dir
            self._set_sources[refset.name] = source
        return sets

    def _try_load_structural(self, set_name: str) -> StructuralProduct | None:
        try:
            return load_structural_product(self._set_dirs[set_name])
        except ReferenceSetError:
            return None

    def _set_metadata(self, set_name: str) -> dict[str, str]:
        """Where a set's results came from: its directory (the report draws
        the lesion facets from it) and, in a multi-source atlas, its source."""
        meta = {"refset_dir": str(self._set_dirs[set_name])}
        source = self._set_sources.get(set_name)
        if source is not None:
            meta["source"] = source
        return meta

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
                        self._check_networkmaps(name)
                    selected.append(lens)
            else:
                selected = ["focal"]
                if self.tractogram_path is not None:
                    prod = self._try_load_structural(name)
                    if prod is not None:
                        self._structural_products[name] = prod
                        selected.append("structural")
                if all(
                    self._networkmap_path(name, t).exists() for t in self._refsets[name].targets
                ):
                    selected.append("functional")
            lenses_by_set[name] = selected
        return lenses_by_set

    # ------------------------------------------------------------------
    # BaseAnalysis contract
    # ------------------------------------------------------------------

    def _validate_inputs(self, mask_data: SubjectData) -> None:
        data = mask_data.mask_img.get_fdata()
        if not np.all(np.isin(np.unique(data), [0, 1])):
            raise ValueError("Profiling requires a binary lesion mask (0 and 1 only).")

    @property
    def _needs_structural(self) -> bool:
        return any("structural" in lenses for lenses in self._lenses_by_set.values())

    def _networkmap_path(self, set_name: str, target: str) -> Path:
        return self._set_dirs[set_name] / f"target-{target}_lens-functional_networkmap.nii.gz"

    def _diversity_map_path(self, set_name: str, lens: str = "functional") -> Path:
        from lacuna.reference.products import diversity_map_path

        return diversity_map_path(self._set_dirs[set_name], lens)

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

    def _diversity_score(
        self,
        set_name: str,
        lens: str,
        mask_data: SubjectData,
        lesion: np.ndarray | None = None,
    ) -> float | None:
        """Mean effective number of co-present networks under the lesion.

        One scalar per lesion, read off the prepared diversity map -- a
        placement statistic, not a profile: it says whether the lesion
        sits somewhere selective (few networks converge) or promiscuous
        (many do), which the 22-target profile cannot express because it is
        normalized within lesion.

        Read the number as a RELATIVE measure across lesions, not as a literal
        count of distinct systems. The targets are heavily collinear (in the
        bundled NT atlas, 23 pairs at |r| >= 0.70), so near-duplicate targets
        are counted as separate systems and the value overstates how many
        INDEPENDENT systems are present.

        Returns None when the atlas predates the diversity map, so an older
        prepared atlas still scores its profile instead of failing over an
        enrichment.
        """
        path = self._diversity_map_path(set_name, lens)
        if not path.exists():
            if (set_name, lens) not in self._diversity_missing_warned:
                logger.warning(
                    "Set '%s': no diversity map at %s, so the functional diversity score is "
                    "omitted. It is written by %s.",
                    set_name,
                    path.name,
                    self._prepare_hint(set_name, "--func-connectome-path <connectome> --overwrite"),
                )
                self._diversity_missing_warned.add((set_name, lens))
            return None

        import nibabel as nib

        cached = self._diversity_map_data.get((set_name, lens))
        if cached is None:
            img = nib.load(path)
            cached = (np.asarray(img.dataobj), img.affine)
            self._diversity_map_data[(set_name, lens)] = cached
        data, affine = cached
        # A lesion the caller already has is reused only when it is on this
        # map's grid: the functional diversity map sits on the connectome's
        # grid, the focal one on the set's.
        if lesion is None or lesion.shape != data.shape:
            lesion = self._lesion_on_grid(mask_data.mask_img, data.shape, affine)
        vals = data[lesion]
        vals = vals[np.isfinite(vals)]
        return float(vals.mean()) if vals.size else float("nan")

    def _check_networkmaps(self, set_name: str) -> None:
        missing = [
            t
            for t in self._refsets[set_name].targets
            if not self._networkmap_path(set_name, t).exists()
        ]
        if missing:
            raise ReferenceSetError(
                f"functional_score='{self.functional_score}' reads the functional "
                f"network maps, but {len(missing)} of them are missing from "
                f"{self._set_dirs[set_name]} "
                f"(e.g. {self._networkmap_path(set_name, missing[0]).name}). "
                f"They are written alongside the functional product: "
                f"{self._prepare_hint(set_name, '--func-connectome-path <connectome>')}"
            )

    @property
    def _functional_sets(self) -> list[str]:
        return [name for name, lenses in self._lenses_by_set.items() if "functional" in lenses]

    def _run_analysis(self, mask_data: SubjectData) -> dict[str, ParcelData]:
        intersecting_ids: np.ndarray | None = None
        if self._needs_structural:
            intersecting_ids = self._intersecting_streamline_ids(mask_data.mask_img)

        return self._assemble_results(mask_data, intersecting_ids)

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
                "no profiles computed.",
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
                    desc="ntp: streamline intersection",
                    unit="lesion",
                    total=len(prepared_list),
                )
            ]

        results: list[SubjectData] = []
        assembly_iter = progress_bar(
            list(enumerate(prepared_list)),
            desc="ntp: profiles",
            unit="lesion",
            total=len(prepared_list),
        )
        for i, prepared in assembly_iter:
            results_dict = self._assemble_results(prepared, intersecting_ids[i])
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
    ) -> dict[str, ParcelData]:
        """Build one subject's ``{name: ParcelData}`` from precomputed lens inputs."""
        results: dict[str, ParcelData] = {}
        for name, lenses in self._lenses_by_set.items():
            refset = self._refsets[name]
            for lens in lenses:
                if lens == "focal":
                    lens_results = self._focal_results(refset, mask_data)
                elif lens == "structural":
                    lens_results = self._structural_results(name, intersecting_ids, mask_data)
                else:
                    lens_results = self._functional_results(name, mask_data)
                for result in lens_results:
                    results[result.name] = self._normalized(result)
        return results

    def _normalized(self, result: ParcelData) -> ParcelData:
        """Apply ``normalize_targets`` to one lens result, in place.

        The mode is always recorded, so a profile file states what was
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
        """Center (and for zscore, scale) one profile over its targets.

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
                    "Profiling: cannot z-score '%s' across targets (%d finite "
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

    @staticmethod
    def _selected_aggregates(score: str, choices: tuple[str, ...]) -> tuple[str, ...]:
        """Which aggregates a score flag asks for. ``all`` means every one."""
        if score == "all":
            return tuple(c for c in choices if c != "all")
        return (score,)

    def _aggregate_result(
        self,
        set_name: str,
        lens: str,
        aggregate: str,
        values: dict[str, float],
        targets,
        extra: dict,
    ) -> ParcelData:
        """One aggregate as its own ``element``/``value`` table.

        One file per quantity, never several quantities as columns of one
        file: that is the convention the parcelstats outputs already use
        (fd writes desc-damagebin and desc-damagepct separately), and it is
        what lets --score, `collect` and the report address any aggregate
        with no extra machinery. It also removes the trap of two files that
        differ only in which column was copied into ``value``.
        """
        return ParcelData(
            name=f"profile_{set_name}_{lens}_{aggregate}",
            data=dict(values),
            region_labels=list(targets),
            aggregation_method=aggregate,
            metadata={
                "set": set_name,
                "lens": lens,
                "method": aggregate,
                **self._set_metadata(set_name),
                **extra,
            },
        )

    def _scalar_result(
        self, set_name: str, lens: str, name: str, value: float | None, extra: dict
    ) -> ParcelData:
        """A per-lesion scalar as a ONE-ROW ``element``/``value`` table.

        A scalar is not a target, so it must not become a 23rd row of the
        profile: ``lacuna statistics`` builds its vector from every row
        of ``value``, and a quantity on a different scale would join the
        same multiple-comparison family. Its own file keeps it out of that
        vector while still reaching a group table through the ordinary
        element/value path.
        """
        return ParcelData(
            name=f"profile_{set_name}_{lens}_{name}",
            data={name: float("nan") if value is None else float(value)},
            region_labels=[name],
            aggregation_method=name,
            metadata={
                "set": set_name,
                "lens": lens,
                "method": name,
                "scalar": True,
                **self._set_metadata(set_name),
                **extra,
            },
        )

    def _focal_density_mass(
        self,
        refset: ReferenceMapSet,
        target: str,
        hemi: str = "both",
        hemi_mask: np.ndarray | None = None,
    ) -> float:
        """Total density of a target -- the focal ``share`` denominator.

        Cached per (set, target, hemisphere): constant across subjects.
        """
        key = (refset.name, target, f"focal-{hemi}")
        cached = self._spatial_mass_cache.get(key)
        if cached is None:
            density = refset.density_array(target)
            keep = np.isfinite(density)
            if hemi_mask is not None:
                keep &= hemi_mask
            values = density[keep]
            cached = float(values.sum()) if values.size else 0.0
            self._spatial_mass_cache[key] = cached
        return cached

    def _focal_results(self, refset: ReferenceMapSet, mask_data: SubjectData) -> list[ParcelData]:
        """Score in-lesion reference values, loudly when the lesion misses the set.

        A lesion with no overlap at all with the set's support (e.g. a
        cerebellar lesion against a cortex-only ROI-painted set) scores NaN
        for every target. NaN is the honest value -- there is no data, and
        emitting 0.0 would put the lesion at the set's mean and rank it as
        an ordinary result -- but a silent all-NaN profile is not
        acceptable, so this warns naming the subject and set, and records
        ``n_voxels`` (0 in that case) in the result metadata so the count is
        visible in the sidecar.
        """
        from lacuna.reference.scoring import score_focal

        lesion = self._lesion_on_set_grid(refset, mask_data.mask_img)
        scores = score_focal(refset, lesion, aggregation="mean")
        n_voxels = self._focal_support_voxels(refset, lesion)

        # ``share`` is computed on the DENSITY, not the pattern. Densities are
        # the non-negative representation (the one the structural lens
        # multiplies), so a sum over them is a real quantity with a real total
        # to divide by. The pattern is z-scored, where "total mass" would mean
        # total above-average-ness -- no physical referent. On tracer maps this
        # makes focal share exactly "what fraction of this target's binding
        # lies inside the lesion", the claim the functional share cannot carry.
        #
        # Computed only when asked for: a set normalized without recorded
        # parameters has no recoverable density, and building share eagerly
        # would break the focal lens for it even under --focal-score mean.
        share: dict[str, float] = {}
        share_left: dict[str, float] = {}
        share_right: dict[str, float] = {}
        wanted = self._selected_aggregates(self.focal_score, self.FOCAL_SCORES)
        if {"share", "shareleft", "shareright"} & set(wanted):
            try:
                hemis = self._hemisphere_masks(
                    refset.get_map(refset.targets[0]).affine, lesion.shape
                )
                # Sample the DENSITY at the lesion's voxels rather than
                # building the whole volume: the numerator needs a few hundred
                # values and reconstructing all ~900k per target per subject
                # cost 0.35 s a pass, i.e. 35 s of repeat work for 100 lesions.
                # The denominators are whole-volume but constant, so they stay
                # cached in _focal_density_mass.
                ijk = np.argwhere(lesion)
                ijk_by_hemi = {
                    "left": np.argwhere(lesion & hemis[0]),
                    "right": np.argwhere(lesion & hemis[1]),
                }
                for target in refset.targets:
                    total = self._focal_density_mass(refset, target)
                    vals = refset.density_values(target, ijk) if ijk.size else np.empty(0)
                    vals = vals[np.isfinite(vals)]
                    share[target] = float(vals.sum() / total) if total > 0 else float("nan")
                    # Within-hemisphere denominators, as for the functional
                    # lens: the maps are not left-right symmetric, so a
                    # whole-map total would make a left lesion score lower
                    # than an identical right one for reasons belonging to
                    # the atlas rather than the lesion.
                    for name, hemi_mask, out in (
                        ("left", hemis[0], share_left),
                        ("right", hemis[1], share_right),
                    ):
                        hemi_total = self._focal_density_mass(
                            refset, target, hemi=name, hemi_mask=hemi_mask
                        )
                        hemi_ijk = ijk_by_hemi[name]
                        hemi_vals = (
                            refset.density_values(target, hemi_ijk)
                            if hemi_ijk.size
                            else np.empty(0)
                        )
                        hemi_vals = hemi_vals[np.isfinite(hemi_vals)]
                        # NaN only when the DENOMINATOR is empty: a lesion that
                        # does not reach a hemisphere destroyed none of it,
                        # which is a measurement, not a missing value.
                        out[target] = (
                            float(hemi_vals.sum() / hemi_total) if hemi_total > 0 else float("nan")
                        )
            except ReferenceSetError as exc:
                raise ReferenceSetError(
                    f"focal_score={self.focal_score!r} needs each target's density, "
                    f"which set '{refset.name}' cannot provide: {exc} "
                    "Use --focal-score mean, which reads only the pattern."
                ) from exc

        if n_voxels == 0:
            subject_id = mask_data.metadata.get("subject_id", "sub-unknown")
            logger.warning(
                "Profiling focal lens: lesion for '%s' has zero overlap with "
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

        aggregates = {
            "mean": scores,
            "share": share,
            "shareleft": share_left,
            "shareright": share_right,
        }
        shared = {"focal_score": self.focal_score, "n_voxels": n_voxels}
        results = []
        for aggregate in self._selected_aggregates(self.focal_score, self.FOCAL_SCORES):
            if aggregate == "diversity":
                results.append(
                    self._scalar_result(
                        refset.name,
                        "focal",
                        "diversity",
                        self._diversity_score(refset.name, "focal", mask_data, lesion),
                        shared,
                    )
                )
            else:
                results.append(
                    self._aggregate_result(
                        refset.name,
                        "focal",
                        aggregate,
                        aggregates[aggregate],
                        refset.targets,
                        shared,
                    )
                )
        return results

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
        return Profiling._lesion_on_grid(mask_img, reference_img.shape[:3], reference_img.affine)

    @staticmethod
    def _lesion_on_grid(
        mask_img: nib.Nifti1Image, shape: tuple[int, ...], affine: np.ndarray
    ) -> np.ndarray:
        """Return the lesion as a boolean array on the grid ``(shape, affine)``.

        The lenses read maps on different grids: the target maps sit on the
        set's grid, the functional network and diversity maps on the grid of
        the connectome they were built from. A set whose maps are finer than
        the connectome (the 1 mm mRNA maps against the 2 mm GSP1000) has
        both, so each lens moves the lesion onto the grid it reads.
        """
        shape = tuple(shape)
        grids_match = tuple(mask_img.shape[:3]) == shape and np.allclose(
            mask_img.affine, affine, atol=1e-4
        )
        if grids_match:
            return np.asarray(mask_img.dataobj).astype(bool)

        from nilearn.image import resample_img

        resampled = resample_img(
            mask_img,
            target_affine=affine,
            target_shape=shape,
            interpolation="nearest",
            force_resample=True,
            copy_header=True,
        )
        return np.asarray(resampled.dataobj).astype(bool)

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
        ``desc-share`` profile files). Each result carries both aggregates as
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
                "Profiling structural lens: lesion for '%s' intersects NO "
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
                "Profiling structural lens: lesion for '%s' intersects only "
                "%d streamline(s) in reference-map set '%s' (below the "
                "reliability floor of %d). The structural profile is "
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
            # Three categories, not two: a streamline has two endpoints, so
            # 16.8% of the dTOR tractogram is interhemispheric. Dropping them
            # would discard the commissural system; counting them on both
            # sides would push left + right past the whole. Each category is
            # normalized within itself, so the three are comparable.
            #
            # Computed only when asked for. Each target costs one pass over
            # every streamline, so on a whole-brain tractogram building all
            # three categories unconditionally cost ~5 s PER LESION that a
            # --structural-score mean run would then throw away.
            hemi_wanted = [
                a
                for a in self._selected_aggregates(self.structural_score, self.STRUCTURAL_SCORES)
                if a in ("shareleft", "shareright", "shareinter")
            ]
            if hemi_wanted:
                hemis = prod.streamline_hemispheres(
                    self._refsets[set_name].get_map(prod.targets[0]).affine
                )
                raw = prod.endpoint_values_raw
                per_category: dict[str, dict[str, float]] = {f"share{name}": {} for name in hemis}
                for j, target in enumerate(prod.targets):
                    # ONE multiplication per target, reused by all three
                    # categories -- it was previously redone for each.
                    column = raw[:, 0, j].astype(np.float64) * raw[:, 1, j].astype(np.float64)
                    for name, member in hemis.items():
                        denominator = float(column[member].sum())
                        # Index the intersecting rows directly instead of
                        # materializing every member index: the lesion touches
                        # a handful of streamlines, the category holds millions.
                        hit = intersecting_ids[member[intersecting_ids]]
                        per_category[f"share{name}"][target] = (
                            float(column[hit].sum() / denominator)
                            if denominator > 0
                            else float("nan")
                        )
                aggregates.update(per_category)
        elif "share" in self._selected_aggregates(self.structural_score, self.STRUCTURAL_SCORES):
            raise ReferenceSetError(
                f"structural_score={self.structural_score!r} requires the "
                f"'product' endpoint combination rule (got {_ENDPOINT_COMBINE!r}): "
                "the share is defined on raw product weights."
            )

        shared = {
            "n_streamlines": n_intersecting,
            "se": se,
            "endpoint_combine": _ENDPOINT_COMBINE,
            "tractogram_path": str(self.tractogram_path),
        }
        results = []
        for aggregate in self._selected_aggregates(self.structural_score, self.STRUCTURAL_SCORES):
            if aggregate == "diversity":
                results.append(
                    self._scalar_result(
                        set_name,
                        "structural",
                        "diversity",
                        self._diversity_score(set_name, "structural", mask_data),
                        shared,
                    )
                )
            else:
                results.append(
                    self._aggregate_result(
                        set_name,
                        "structural",
                        aggregate,
                        aggregates[aggregate],
                        prod.targets,
                        {"structural_score": aggregate, **shared},
                    )
                )
        return results

    # ------------------------------------------------------------------
    # Functional lens
    # ------------------------------------------------------------------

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

    def _networkmap_array(self, set_name: str, target: str):
        """A target's network map as ``(data, affine)``, read once per run.

        Returns ``(data, flat, affine)``. The maps do not vary by subject, but
        this is called once per SUBJECT per target -- so loading inside the loop
        made an N-lesion cohort decompress the whole atlas N times (measured:
        0.23 s per pass over 22 maps, so 23 s of pure repeat work for 100
        lesions). Cached, the atlas is read once for 79 MB.
        """
        key = (set_name, target)
        cached = self._networkmap_cache.get(key)
        if cached is None:
            import nibabel as nib

            img = nib.load(self._networkmap_path(set_name, target))
            # Contiguous, and the flat view built ONCE. nibabel's array is not
            # C-contiguous, so `.reshape(-1)` copies the whole 3.6 MB volume --
            # and this is called per target per subject, which profiling put at
            # 4.8 s of a 10.3 s 100-lesion run.
            data = np.ascontiguousarray(np.asarray(img.dataobj))
            cached = (data, data.reshape(-1), img.affine)
            self._networkmap_cache[key] = cached
        return cached

    def _functional_results(self, set_name: str, mask_data: SubjectData) -> list[ParcelData]:
        """Read the prepared functional network maps under the lesion.

        Two aggregates per target -- ``mean``, the mean network-map value
        across in-lesion voxels (size-independent, the profile shape),
        and ``share``, the fraction of that target's whole-map positive
        mass that falls inside the lesion (a Boes-style network-damage
        magnitude that grows with lesion size).
        ``functional_score`` selects which become results (one ParcelData per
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

        refset = self._refsets[set_name]
        self._check_networkmaps(set_name)
        # The network maps live on the connectome's grid, which need not be
        # the set's (1 mm mRNA maps, 2 mm GSP1000); read them on their own.
        grid_data, _, grid_affine = self._networkmap_array(set_name, refset.targets[0])
        lesion = self._lesion_on_grid(mask_data.mask_img, grid_data.shape, grid_affine)

        mean_vals: dict[str, float] = {}
        share: dict[str, float] = {}
        share_left: dict[str, float] = {}
        share_right: dict[str, float] = {}
        hemis: tuple[np.ndarray, np.ndarray] | None = None
        # Index once, not per target. Boolean masking (`data[lesion]`) scans the
        # WHOLE volume every time, and this loop did it three times per target
        # (whole, left, right) -- 66 passes over ~900k voxels per lesion. The
        # lesion is typically a few hundred voxels, so gathering by flat index
        # is the same answer for ~1/1000th of the work.
        flat_idx: np.ndarray | None = None
        left_idx: np.ndarray | None = None
        right_idx: np.ndarray | None = None
        for target in refset.targets:
            data, flat, affine = self._networkmap_array(set_name, target)
            if data.shape != lesion.shape or not np.allclose(affine, grid_affine, atol=1e-4):
                raise ReferenceSetError(
                    f"Functional network map for target '{target}' is not on the "
                    f"grid of the set's other network maps ({data.shape} vs "
                    f"{lesion.shape}); rebuild with "
                    f"{self._prepare_hint(set_name, '--func-connectome-path <connectome> --overwrite')}"
                )
            if hemis is None:
                hemis = self._hemisphere_masks(affine, data.shape)
                flat_idx = np.flatnonzero(np.ascontiguousarray(lesion).reshape(-1))
                left_flat = np.ascontiguousarray(hemis[0]).reshape(-1)[flat_idx]
                right_flat = np.ascontiguousarray(hemis[1]).reshape(-1)[flat_idx]
                left_idx = flat_idx[left_flat]
                right_idx = flat_idx[right_flat]
            vals = flat[flat_idx]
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
            for hemi_name, hemi_mask, hemi_idx, out in (
                ("left", hemis[0], left_idx, share_left),
                ("right", hemis[1], right_idx, share_right),
            ):
                hemi_total = self._spatial_positive_mass(
                    set_name, target, data, hemi=hemi_name, hemi_mask=hemi_mask
                )
                hemi_vals = flat[hemi_idx]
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
                "Profiling functional (spatial): lesion for '%s' has zero overlap "
                "with the functional network maps of set '%s'; all target scores "
                "are NaN.",
                subject_id,
                set_name,
            )

        diversity = self._diversity_score(set_name, "functional", mask_data, lesion)
        aggregates = {
            "mean": mean_vals,
            "share": share,
            "shareleft": share_left,
            "shareright": share_right,
        }
        shared = {"functional_score": self.functional_score, "n_voxels": n_voxels}
        results = []
        for aggregate in self._selected_aggregates(self.functional_score, self.FUNCTIONAL_SCORES):
            if aggregate == "diversity":
                results.append(
                    self._scalar_result(set_name, "functional", "diversity", diversity, shared)
                )
            else:
                results.append(
                    self._aggregate_result(
                        set_name,
                        "functional",
                        aggregate,
                        aggregates[aggregate],
                        refset.targets,
                        shared,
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
                "sources": [src for src in self._set_sources.values() if src is not None],
                "focal_score": self.focal_score,
                "functional_score": self.functional_score,
                "sets": list(self._refsets),
                "lenses_by_set": {k: list(v) for k, v in self._lenses_by_set.items()},
                "tractogram_path": (
                    str(self.tractogram_path) if self.tractogram_path is not None else None
                ),
                "structural_score": self.structural_score,
                "normalize_targets": self.normalize_targets,
            }
        )
        return params
