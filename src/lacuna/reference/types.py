"""Type definitions for the lacuna reference-map engine.

Defines ReferenceMapSet, ParcelAtlas, and SurfaceAtlas. ReferenceMapSet is
the primary concrete type used in v1; the others are reserved for future
releases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.normalization import raw_from_normalized

if TYPE_CHECKING:
    import nibabel as nib


@dataclass
class ReferenceMapSet:
    """A named collection of 3D brain maps in a common coordinate space.

    Holds one z-scored, averaged NIfTI map per reference target (e.g. a
    neurotransmitter system, a gene, a custom map). All maps are expected
    to share the same affine and shape.

    Parameters
    ----------
    name : str
        Set identity, e.g. ``"nt"``. Used as the cache/output key.
    maps : dict[str, nib.Nifti1Image]
        One map per target name.
    space : str
        Coordinate space identifier, e.g. ``"MNI152NLin6Asym"``.
    resolution : float
        Isotropic voxel size in mm.
    domain : str
        Domain label, e.g. ``"neurotransmitter"``.
    metadata : dict
        Optional free-form metadata.
    density_maps : dict[str, nib.Nifti1Image], optional
        Non-negative density profile per target, for sets whose
        normalization has no per-target affine inverse. Empty for sets
        whose densities are recovered by inverting ``normalize_params``.

    Raises
    ------
    ValueError
        If *maps* is empty.
    """

    name: str
    maps: dict[str, Any]  # dict[str, nib.Nifti1Image]
    space: str
    resolution: float
    domain: str
    metadata: dict[str, Any] = field(default_factory=dict)
    density_maps: dict[str, Any] = field(default_factory=dict)  # dict[str, nib.Nifti1Image]

    def __post_init__(self) -> None:
        if not self.maps:
            raise ValueError("maps must not be empty; provide at least one target map.")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def targets(self) -> list[str]:
        """Target names in set insertion order (preserves grouping)."""
        return list(self.maps.keys())

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def get_map(self, target: str) -> nib.Nifti1Image:
        """Return the NIfTI image for *target*.

        Parameters
        ----------
        target : str
            Target name.

        Returns
        -------
        nib.Nifti1Image

        Raises
        ------
        KeyError
            If *target* is not in this set.
        """
        if target not in self.maps:
            raise KeyError(target)
        return self.maps[target]

    def pattern_map(self, target: str) -> nib.Nifti1Image:
        """The target's SPATIAL PATTERN: the stored, normalized map.

        This is what the focal and functional lenses read. Values may be
        negative; magnitudes are only comparable within a target.
        """
        return self.get_map(target)

    def density_values(self, target: str, ijk) -> np.ndarray:
        """The target's DENSITY sampled at voxel indices ``ijk``.

        Densities are non-negative magnitudes on the source's own scale.
        The structural lens multiplies the values at a streamline's two
        endpoints, so it must never see z-scores: two large negatives would
        score a streamline joining two target-POOR regions exactly like one
        joining two rich regions.

        Two sources, in order:

        1. a stored density map (``density_maps``), for sets whose
           normalization has no per-target affine inverse -- e.g. a gene set
           whose pattern is a mean of per-gene z-scores;
        2. otherwise, the pattern map with this set's recorded normalization
           inverted (``normalization_params``).

        Parameters
        ----------
        target : str
            Target name.
        ijk : array-like, shape (n, 3)
            Integer voxel indices into the set's grid.

        Returns
        -------
        np.ndarray
            Shape ``(n,)``, float64.
        """
        ijk = np.asarray(ijk)
        if target in self.density_maps:
            data = np.asarray(self.density_maps[target].dataobj)
            return data[ijk[:, 0], ijk[:, 1], ijk[:, 2]].astype(np.float64)

        data = np.asarray(self.pattern_map(target).dataobj)
        values = data[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        mean, sd = self.normalization_params()[target]
        return raw_from_normalized(values, mean, sd)

    def density_array(self, target: str) -> np.ndarray:
        """The target's DENSITY over the whole grid, as one array.

        Same quantity :meth:`density_values` samples, but whole-volume --
        what a sum over the map needs (the focal ``share`` denominator).
        Non-negative, on the source's own scale; see :meth:`density_values`
        for why the structural lens must never see z-scores.
        """
        if target in self.density_maps:
            return np.asarray(self.density_maps[target].dataobj, dtype=np.float64)
        data = np.asarray(self.pattern_map(target).dataobj, dtype=np.float64)
        mean, sd = self.normalization_params()[target]
        return raw_from_normalized(data, mean, sd)

    def normalization_params(self) -> dict[str, tuple[float, float]]:
        """Per-target ``(mean, sd)`` this set's normalization applied.

        A set that was never normalized holds raw values already, so the
        identity transform is correct for it.

        Raises
        ------
        ReferenceSetError
            If the set was normalized but does not record the parameters --
            there is no way to recover raw values, and silently treating
            z-scores as raw densities would corrupt any non-affine endpoint
            combination rule.
        """
        params = self.metadata.get("normalize_params")
        if isinstance(params, dict) and set(params) >= set(self.targets):
            return {t: (float(params[t]["mean"]), float(params[t]["sd"])) for t in self.targets}

        normalize = self.metadata.get("normalize")
        if normalize in (None, "none"):
            return dict.fromkeys(self.targets, (0.0, 1.0))

        raise ReferenceSetError(
            f"Reference set '{self.name}' was normalized (normalize={normalize!r}) "
            "but its provenance does not record the per-target normalization "
            "parameters, so raw values cannot be recovered. Rebuild the set "
            "(lacuna fetch ntatlas --output-dir <dir> --force for the bundled "
            "collection, or re-save a custom one via the Python API)."
        )

    def to_matrix(self, mask: np.ndarray) -> np.ndarray:
        """Extract masked voxels for all targets into a 2-D matrix.

        Parameters
        ----------
        mask : np.ndarray
            Boolean 3-D array of the same spatial shape as the maps.

        Returns
        -------
        np.ndarray
            Shape ``(n_targets, n_masked_voxels)``, rows ordered by
            :attr:`targets`.
        """
        rows = []
        for target in self.targets:
            img = self.maps[target]
            data = np.asarray(img.dataobj)
            rows.append(data[mask])
        return np.vstack(rows)

    def resample_to(
        self,
        target_affine: np.ndarray,
        target_shape: tuple[int, int, int],
    ) -> ReferenceMapSet:
        """Resample all maps to a new affine/shape using nilearn.

        Parameters
        ----------
        target_affine : np.ndarray
            4x4 affine for the target grid.
        target_shape : tuple[int, int, int]
            Spatial shape of the target grid.

        Returns
        -------
        ReferenceMapSet
            New set with resampled maps.
        """
        from nilearn.image import resample_img

        resampled = {
            target: resample_img(
                img,
                target_affine=target_affine,
                target_shape=target_shape,
                interpolation="continuous",
                force_resample=True,
                copy_header=True,
            )
            for target, img in self.maps.items()
        }
        return ReferenceMapSet(
            name=self.name,
            maps=resampled,
            space=self.space,
            resolution=float(np.abs(target_affine[0, 0])),
            domain=self.domain,
            metadata=dict(self.metadata),
        )


class ParcelAtlas:
    """Not implemented in v1."""


class SurfaceAtlas:
    """Not implemented in v1."""
