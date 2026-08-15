"""Type definitions for the lacuna reference-map engine.

Defines ReferenceMapSet, ParcelAtlas, and SurfaceAtlas. ReferenceMapSet is
the primary concrete type used in v1; the others are reserved for future
releases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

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

    def subset(self, targets: list[str]) -> ReferenceMapSet:
        """Return a new set containing only the specified targets.

        Parameters
        ----------
        targets : list[str]
            Target names to keep.

        Returns
        -------
        ReferenceMapSet

        Raises
        ------
        KeyError
            If any requested target is absent from this set.
        """
        for t in targets:
            if t not in self.maps:
                raise KeyError(t)

        return ReferenceMapSet(
            name=self.name,
            maps={t: self.maps[t] for t in targets},
            space=self.space,
            resolution=self.resolution,
            domain=self.domain,
            metadata=dict(self.metadata),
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
