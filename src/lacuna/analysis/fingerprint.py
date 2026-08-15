"""Lesion fingerprinting analysis: relate a lesion to named reference-map sets.

For each prepared :class:`~lacuna.refmaps.types.ReferenceMapSet` (under a
``lacuna prepare fp`` output directory) the analysis reads out the lesion
through up to three lenses:

- **focal** -- mean reference value across in-lesion voxels
  (:func:`lacuna.refmaps.scoring.score_focal`);
- **structural** -- mean of the prepared per-streamline endpoint values over
  the streamlines that intersect the lesion;
- **functional** -- per connectome subject, the lesion seed timecourse
  (shared FNM extraction) is jointly regressed on that subject's prepared
  stage-1 reference timeseries
  (:func:`lacuna.refmaps.scoring.score_functional_temporal`); per-subject
  betas are aggregated across subjects into mean/t/z/p per target.

Each set x lens yields one :class:`~lacuna.core.data_types.ParcelData` named
``fingerprint_<set>_<lens>`` with ``{target: value}`` data.

Design notes
------------

**Structural intersection (streamline-id correctness).** The structural
product (:class:`~lacuna.refmaps.products.StructuralProduct`) is indexed by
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
subject betas are summarized as their mean, a one-sample t statistic
(``mean / (sd / sqrt(n))``, sample sd with ddof=1) and a two-sided p from the
t distribution with ``n - 1`` degrees of freedom -- the same convention FNM
uses for its voxelwise t/p maps. The z value is the standard-normal deviate
matching that two-sided p (``sign(t) * norm.isf(p / 2)``); FNM itself never
converts t to z (its "zmap" is the Fisher z of r, which has no analogue for
betas), so this p-matched conversion is the natural extension of its t/p
convention.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lacuna.analysis.base import BaseAnalysis
from lacuna.core.data_types import ParcelData
from lacuna.refmaps.errors import RefmapError
from lacuna.refmaps.products import (
    FunctionalProduct,
    StructuralProduct,
    list_sets,
    load_functional_product,
    load_structural_product,
    subject_key,
)
from lacuna.refmaps.store import load_set

if TYPE_CHECKING:
    import nibabel as nib

    from lacuna.core.subject_data import SubjectData
    from lacuna.refmaps.types import ReferenceMapSet

VALID_LENSES = ("focal", "structural", "functional")


class Fingerprint(BaseAnalysis):
    """Relate a lesion to reference-map sets through focal/structural/functional lenses.

    Parameters
    ----------
    refmaps_dir : str or Path
        A ``lacuna prepare fp`` output directory (contains ``sets/<name>/``
        with normalized reference-map sets and optional per-lens products).
    sets : list[str] or None
        Set names to score. None (default) scores all prepared sets.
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
    verbose : bool, default False
        Print progress messages.
    keep_intermediate : bool, default False
        Include intermediate results in the output.
    """

    batch_strategy: str = "parallel"

    def __init__(
        self,
        refmaps_dir: str | Path,
        sets: list[str] | None = None,
        lenses: list[str] | None = None,
        connectome_path: str | Path | None = None,
        tractogram_path: str | Path | None = None,
        verbose: bool = False,
        keep_intermediate: bool = False,
    ) -> None:
        super().__init__(verbose=verbose, keep_intermediate=keep_intermediate)
        self.refmaps_dir = Path(refmaps_dir)
        self.connectome_path = Path(connectome_path) if connectome_path is not None else None
        self.tractogram_path = Path(tractogram_path) if tractogram_path is not None else None
        self._requested_sets = list(sets) if sets is not None else None
        self._requested_lenses = list(lenses) if lenses is not None else None

        self._refsets: dict[str, ReferenceMapSet] = self._load_sets()
        self._functional_products: dict[str, FunctionalProduct] = {}
        self._structural_products: dict[str, StructuralProduct] = {}
        self._lenses_by_set: dict[str, list[str]] = self._resolve_lenses()

        # Computation space: all sets in one prepared directory share the
        # normalization space; the base machinery transforms the lesion there.
        first = next(iter(self._refsets.values()))
        self.TARGET_SPACE = first.space
        self.TARGET_RESOLUTION = first.resolution

    # ------------------------------------------------------------------
    # Construction-time resolution
    # ------------------------------------------------------------------

    def _prepare_hint(self, set_name: str, extra_flag: str = "") -> str:
        hint = f"lacuna prepare fp --reference-maps {set_name} --output {self.refmaps_dir}"
        return f"{hint} {extra_flag}".rstrip()

    def _load_sets(self) -> dict[str, ReferenceMapSet]:
        available = list_sets(self.refmaps_dir)
        if not available:
            raise RefmapError(
                f"No reference-map sets found under {self.refmaps_dir / 'sets'}. "
                "Prepare them first with: "
                "lacuna prepare fp --reference-maps <name|dir|table> "
                f"--output {self.refmaps_dir}"
            )

        names = self._requested_sets if self._requested_sets is not None else available
        unknown = sorted(set(names) - set(available))
        if unknown:
            raise RefmapError(
                f"Requested reference-map set(s) not found under {self.refmaps_dir}: "
                f"{', '.join(unknown)}. Available: {', '.join(available)}."
            )

        refsets: dict[str, ReferenceMapSet] = {}
        for name in names:
            refsets[name] = load_set(self.refmaps_dir / "sets" / name)

        spaces = {s.space for s in refsets.values()}
        if len(spaces) > 1:
            raise RefmapError(
                f"Reference-map sets under {self.refmaps_dir} are in different "
                f"spaces ({', '.join(sorted(spaces))}); score them in separate runs."
            )
        return refsets

    def _try_load_functional(self, set_name: str) -> FunctionalProduct | None:
        try:
            return load_functional_product(self.refmaps_dir, set_name)
        except RefmapError:
            return None

    def _try_load_structural(self, set_name: str) -> StructuralProduct | None:
        try:
            return load_structural_product(self.refmaps_dir, set_name)
        except RefmapError:
            return None

    def _resolve_lenses(self) -> dict[str, list[str]]:
        requested = self._requested_lenses
        if requested is not None:
            invalid = sorted(set(requested) - set(VALID_LENSES))
            if invalid:
                raise RefmapError(
                    f"Unknown lens(es): {', '.join(invalid)}. "
                    f"Valid lenses: {', '.join(VALID_LENSES)}."
                )
            if "structural" in requested and self.tractogram_path is None:
                raise RefmapError(
                    "Structural lens requested but no tractogram_path was provided. "
                    "Pass the tractogram the structural product was built from "
                    "(CLI: --tractogram-path)."
                )
            if "functional" in requested and self.connectome_path is None:
                raise RefmapError(
                    "Functional lens requested but no connectome_path was provided. "
                    "Pass the connectome the functional product was built from "
                    "(CLI: --connectome-path)."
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
                            raise RefmapError(
                                f"Structural lens requested but no structural product "
                                f"exists for set '{name}'. Build it with: "
                                f"{self._prepare_hint(name, '--tractogram-path <tractogram.tck>')}"
                            )
                        self._structural_products[name] = prod
                    elif lens == "functional":
                        prod = self._try_load_functional(name)
                        if prod is None:
                            raise RefmapError(
                                f"Functional lens requested but no functional product "
                                f"exists for set '{name}'. Build it with: "
                                f"{self._prepare_hint(name, '--connectome-path <connectome>')}"
                            )
                        self._functional_products[name] = prod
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

    def _run_analysis(self, mask_data: SubjectData) -> dict[str, ParcelData]:
        results: dict[str, ParcelData] = {}

        needs_structural = any("structural" in lenses for lenses in self._lenses_by_set.values())
        needs_functional = any("functional" in lenses for lenses in self._lenses_by_set.values())

        intersecting_ids: np.ndarray | None = None
        if needs_structural:
            intersecting_ids = self._intersecting_streamline_ids(mask_data.mask_img)

        functional_stats: dict[str, dict[str, dict[str, float]]] = {}
        if needs_functional:
            functional_sets = [
                name for name, lenses in self._lenses_by_set.items() if "functional" in lenses
            ]
            functional_stats = self._compute_functional_stats(mask_data, functional_sets)

        for name, lenses in self._lenses_by_set.items():
            refset = self._refsets[name]
            for lens in lenses:
                if lens == "focal":
                    result = self._focal_result(refset, mask_data)
                elif lens == "structural":
                    result = self._structural_result(name, intersecting_ids)
                else:
                    result = self._functional_result(name, functional_stats[name])
                results[result.name] = result

        return results

    # ------------------------------------------------------------------
    # Focal lens
    # ------------------------------------------------------------------

    def _focal_result(self, refset: ReferenceMapSet, mask_data: SubjectData) -> ParcelData:
        from lacuna.refmaps.scoring import score_focal

        lesion = self._lesion_on_set_grid(refset, mask_data.mask_img)
        scores = score_focal(refset, lesion, aggregation="mean")
        return ParcelData(
            name=f"fingerprint_{refset.name}_focal",
            data=scores,
            region_labels=list(refset.targets),
            aggregation_method="mean",
            metadata={
                "set": refset.name,
                "lens": "focal",
                "method": "mean",
                "refmaps_dir": str(self.refmaps_dir),
            },
        )

    @staticmethod
    def _lesion_on_set_grid(refset: ReferenceMapSet, mask_img: nib.Nifti1Image) -> np.ndarray:
        """Return the lesion as a boolean array on the set's exact voxel grid."""
        reference_img = refset.get_map(refset.targets[0])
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

    def _intersecting_streamline_ids(self, mask_img: nib.Nifti1Image) -> np.ndarray:
        """Ids (original-tractogram order) of streamlines intersecting the lesion.

        Loads the original tractogram and tests voxel membership of every
        streamline point against the lesion mask (see the module docstring
        for why the intersection is computed directly rather than via an
        SNM mask-tractogram or ``tckedit``). Also validates the tractogram
        against every structural product's recorded streamline count.
        """
        import nibabel as nib_mod

        tractogram = nib_mod.streamlines.load(str(self.tractogram_path))
        streamlines = tractogram.streamlines
        n_streamlines = len(streamlines)

        for name, prod in self._structural_products.items():
            n_product = prod.metadata.get("n_streamlines")
            if n_product is not None and int(n_product) != n_streamlines:
                raise RefmapError(
                    f"Tractogram {self.tractogram_path} has {n_streamlines} streamlines "
                    f"but the structural product for set '{name}' was built from a "
                    f"tractogram with {int(n_product)} streamlines. The structural "
                    "product is indexed by streamline position in the tractogram it "
                    "was built from; pass that same tractogram, or rebuild the "
                    f"product with: "
                    f"{self._prepare_hint(name, f'--tractogram-path {self.tractogram_path}')}"
                )

        if n_streamlines == 0:
            return np.zeros(0, dtype=np.int64)

        lesion = np.asarray(mask_img.dataobj).astype(bool)
        inv_affine = np.linalg.inv(mask_img.affine)
        shape = np.array(lesion.shape, dtype=np.int64)

        lengths = np.fromiter((len(s) for s in streamlines), dtype=np.int64, count=n_streamlines)
        points = np.concatenate([np.asarray(s, dtype=np.float64) for s in streamlines], axis=0)

        voxels = np.round(nib_mod.affines.apply_affine(inv_affine, points)).astype(np.int64)
        in_bounds = np.all((voxels >= 0) & (voxels < shape), axis=1)
        hit = np.zeros(len(points), dtype=bool)
        vb = voxels[in_bounds]
        hit[in_bounds] = lesion[vb[:, 0], vb[:, 1], vb[:, 2]]

        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        per_streamline_hits = np.add.reduceat(hit, offsets)
        return np.flatnonzero(per_streamline_hits > 0).astype(np.int64)

    def _structural_result(self, set_name: str, intersecting_ids: np.ndarray) -> ParcelData:
        prod = self._structural_products[set_name]
        n_intersecting = int(len(intersecting_ids))
        if n_intersecting == 0:
            # Port-source convention: no intersecting streamlines -> 0.0, n=0.
            scores = dict.fromkeys(prod.targets, 0.0)
        else:
            values = prod.endpoint_values[intersecting_ids]  # (n_intersecting, k)
            means = values.mean(axis=0)
            scores = {t: float(m) for t, m in zip(prod.targets, means, strict=True)}

        return ParcelData(
            name=f"fingerprint_{set_name}_structural",
            data=scores,
            region_labels=list(prod.targets),
            aggregation_method="mean",
            metadata={
                "set": set_name,
                "lens": "structural",
                "method": "mean",
                "n_streamlines": n_intersecting,
                "endpoint_combine": prod.metadata.get("endpoint_combine", "mean"),
                "tractogram_path": str(self.tractogram_path),
                "refmaps_dir": str(self.refmaps_dir),
            },
        )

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
        self, mask_data: SubjectData, set_names: list[str]
    ) -> dict[str, dict[str, dict[str, float]]]:
        """One pass over the connectome; per set: per-target beta_mean/t/z/p.

        For every connectome subject, the lesion seed timecourse is
        extracted with the shared FNM helper and regressed jointly on that
        subject's stage-1 reference timeseries (product row matched by
        POSITION, with a subject-key equality check per row).
        """
        from lacuna.analysis.functional_network_mapping import (
            extract_lesion_timeseries_batch,
        )
        from lacuna.assets.connectomes.functional_io import (
            list_connectome_batch_files,
            read_mask_info,
        )
        from lacuna.refmaps.scoring import score_functional_temporal

        products = {name: self._functional_products[name] for name in set_names}
        n_expected = {name: len(p.subject_keys) for name, p in products.items()}

        batch_files = list_connectome_batch_files(self.connectome_path)
        mask_info = read_mask_info(batch_files[0])
        lesion_idx = self._lesion_voxel_indices(mask_data.mask_img, mask_info)

        betas_by_set: dict[str, list[np.ndarray]] = {name: [] for name in set_names}

        if len(lesion_idx) == 0:
            # Empty lesion / no connectome overlap: zero betas for every
            # subject (matches score_functional_temporal's zero-variance
            # convention) without touching the connectome data.
            for name, prod in products.items():
                betas_by_set[name] = [np.zeros(len(prod.targets)) for _ in range(n_expected[name])]
        else:
            import h5py

            position = 0
            for batch_file in batch_files:
                with h5py.File(batch_file, "r") as hf:
                    batch_ts = hf["timeseries"][:]
                seed_ts = extract_lesion_timeseries_batch(batch_ts, lesion_idx)
                del batch_ts

                n_in_batch = seed_ts.shape[0]
                for i in range(n_in_batch):
                    key = subject_key(batch_file, i)
                    for name, prod in products.items():
                        if position >= n_expected[name] or prod.subject_keys[position] != key:
                            stored = (
                                prod.subject_keys[position]
                                if position < n_expected[name]
                                else "<none: product has fewer subjects>"
                            )
                            raise RefmapError(
                                f"Connectome subject key mismatch for set '{name}' at "
                                f"position {position}: connectome yields '{key}' but the "
                                f"functional product stores '{stored}'. The connectome at "
                                f"{self.connectome_path} differs from the one used at "
                                "prepare time; rerun with that connectome, or rebuild "
                                f"the product with: "
                                f"{self._prepare_hint(name, f'--connectome-path {self.connectome_path}')}"
                            )
                        if prod.timeseries.shape[1] != seed_ts.shape[1]:
                            raise RefmapError(
                                f"Timepoint mismatch for set '{name}': the connectome has "
                                f"{seed_ts.shape[1]} timepoints but the functional product "
                                f"was built with {prod.timeseries.shape[1]}."
                            )
                        reference_ts = {
                            target: prod.timeseries[position, :, j]
                            for j, target in enumerate(prod.targets)
                        }
                        betas = score_functional_temporal(reference_ts, seed_ts[i])
                        betas_by_set[name].append(
                            np.array([betas[t] for t in prod.targets], dtype=np.float64)
                        )
                    position += 1

            for name in set_names:
                if position != n_expected[name]:
                    raise RefmapError(
                        f"Connectome at {self.connectome_path} yields {position} subjects "
                        f"but the functional product for set '{name}' stores "
                        f"{n_expected[name]}. The connectome differs from the one used at "
                        "prepare time."
                    )

        stats_by_set: dict[str, dict[str, dict[str, float]]] = {}
        for name, prod in products.items():
            stacked = np.vstack(betas_by_set[name])  # (n_subjects, k)
            stats_by_set[name] = self._group_stats(prod.targets, stacked)
        return stats_by_set

    @staticmethod
    def _group_stats(targets: list[str], betas: np.ndarray) -> dict[str, dict[str, float]]:
        """Across-subject mean/t/z/p per target (FNM's t/p convention).

        t = mean / (sd / sqrt(n)) with sample sd (ddof=1); two-sided p from
        the t distribution with n-1 df; z is the standard-normal deviate
        matching that p, signed like t (see module docstring).
        """
        from scipy import stats as sp_stats

        n = betas.shape[0]
        mean = betas.mean(axis=0)
        if n > 1:
            sd = betas.std(axis=0, ddof=1)
        else:
            sd = np.zeros_like(mean)

        with np.errstate(divide="ignore", invalid="ignore"):
            se = sd / np.sqrt(n)
            t = np.where(se > 0, mean / np.where(se > 0, se, 1.0), 0.0)

        if n > 1:
            p = 2 * sp_stats.t.sf(np.abs(t), n - 1)
        else:
            p = np.ones_like(t)
        p = np.clip(np.nan_to_num(p, nan=1.0), np.finfo(float).tiny, 1.0)
        z = np.sign(t) * sp_stats.norm.isf(p / 2)

        return {
            "beta_mean": {tg: float(v) for tg, v in zip(targets, mean, strict=True)},
            "t": {tg: float(v) for tg, v in zip(targets, t, strict=True)},
            "z": {tg: float(v) for tg, v in zip(targets, z, strict=True)},
            "p": {tg: float(v) for tg, v in zip(targets, p, strict=True)},
            "n_subjects": int(n),
        }

    def _functional_result(self, set_name: str, stats: dict[str, dict[str, float]]) -> ParcelData:
        prod = self._functional_products[set_name]
        return ParcelData(
            name=f"fingerprint_{set_name}_functional",
            data=dict(stats["beta_mean"]),
            region_labels=list(prod.targets),
            aggregation_method="temporal_regression",
            metadata={
                "set": set_name,
                "lens": "functional",
                "method": "temporal",
                "beta_mean": stats["beta_mean"],
                "t": stats["t"],
                "z": stats["z"],
                "p": stats["p"],
                "n_subjects": stats["n_subjects"],
                "connectome_path": str(self.connectome_path),
                "refmaps_dir": str(self.refmaps_dir),
            },
        )

    # ------------------------------------------------------------------
    # Provenance
    # ------------------------------------------------------------------

    def _get_parameters(self) -> dict[str, Any]:
        params = super()._get_parameters()
        params.update(
            {
                "refmaps_dir": str(self.refmaps_dir),
                "sets": list(self._refsets),
                "lenses_by_set": {k: list(v) for k, v in self._lenses_by_set.items()},
                "connectome_path": (
                    str(self.connectome_path) if self.connectome_path is not None else None
                ),
                "tractogram_path": (
                    str(self.tractogram_path) if self.tractogram_path is not None else None
                ),
            }
        )
        return params
