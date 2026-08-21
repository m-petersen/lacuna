"""Combine NiSpace's cortical and subcortical parcellations into one space.

The mRNA tables ship per parcellation: Schaefer400Parcels7Networks covers
cortex, TianS2 covers subcortex. Painting a whole-brain gene-set map needs
both in one label volume, which means offsetting the subcortical labels
above the cortical ones and resolving the voxels both atlases claim.

They overlap on roughly 1,076 voxels in the real data (0.1% of cortex, 1.7%
of subcortex). **Subcortex wins**: Tian's boundaries are the anatomically
specific ones there, and the loss to cortex is negligible. The count is
logged so the decision is visible rather than implicit in assignment order.
"""

from __future__ import annotations

import logging

import numpy as np

from lacuna.reference.errors import ReferenceSetError

logger = logging.getLogger(__name__)


def combine_parcellations(
    cortical_image,
    cortical_labels: list[str],
    subcortical_image,
    subcortical_labels: list[str],
):
    """Merge two label volumes into ``(image, labels)``.

    Returns
    -------
    tuple
        The combined ``nib.Nifti1Image`` (labels ``1..n``, cortical first)
        and the label names in index order.
    """
    import nibabel as nib

    cortex = np.asarray(cortical_image.dataobj).astype(int)
    subcortex = np.asarray(subcortical_image.dataobj).astype(int)
    if cortex.shape != subcortex.shape or not np.allclose(
        cortical_image.affine, subcortical_image.affine
    ):
        raise ReferenceSetError(
            f"Parcellation grid mismatch: cortical {cortex.shape} vs subcortical "
            f"{subcortex.shape}; both must be on the same grid."
        )
    for name, data, labels in (
        ("cortical", cortex, cortical_labels),
        ("subcortical", subcortex, subcortical_labels),
    ):
        present = len(set(data.ravel().tolist()) - {0})
        if present != len(labels):
            raise ReferenceSetError(
                f"The {name} parcellation has {present} label(s) in its image but "
                f"{len(labels)} name(s) in its label file."
            )

    offset = len(cortical_labels)
    combined = cortex.copy()
    contested = int(((cortex > 0) & (subcortex > 0)).sum())
    moved = subcortex > 0
    combined[moved] = subcortex[moved] + offset
    if contested:
        logger.info(
            "Parcellation merge: %d voxel(s) contested by both atlases; "
            "subcortex takes precedence.",
            contested,
        )

    image = nib.Nifti1Image(combined.astype(np.int16), cortical_image.affine)
    return image, [*cortical_labels, *subcortical_labels]
