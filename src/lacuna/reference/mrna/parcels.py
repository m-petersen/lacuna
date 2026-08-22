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
        # np.unique, not set(data.ravel().tolist()): the 1 mm volumes are
        # ~7.2M voxels and .tolist() materializes that many Python ints.
        present = int(np.count_nonzero(np.unique(data)))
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

    # Subcortex overwrites cortex, so a small cortical parcel could in
    # principle be swallowed whole. It would then paint as background and
    # that parcel's expression would vanish from every map with nothing
    # said. Cheap to check, invisible if it ever happened.
    labels = [*cortical_labels, *subcortical_labels]
    surviving = set(np.unique(combined).tolist()) - {0}
    lost = [labels[i - 1] for i in range(1, len(labels) + 1) if i not in surviving]
    if lost:
        raise ReferenceSetError(
            f"{len(lost)} parcel(s) have no voxel left after the merge "
            f"(subcortex takes precedence over cortex): {', '.join(lost[:5])}"
            f"{', ...' if len(lost) > 5 else ''}. Painting them would silently "
            "produce background, so their expression would be lost without trace."
        )

    image = nib.Nifti1Image(combined.astype(np.int16), cortical_image.affine)
    return image, labels


def combine_tables(cortical_table, subcortical_table, labels: list[str]):
    """Join two gene x parcel tables into one, columns in ``labels`` order.

    Only genes present in BOTH tables survive: a gene missing from either
    has no whole-brain profile, and carrying it with half its parcels
    silently NaN would bias every set it belongs to. Gene order follows the
    cortical table, so the result is deterministic. The dropped count is
    logged.
    """
    import pandas as pd

    subcortical_genes = set(subcortical_table.index)
    shared = [gene for gene in cortical_table.index if gene in subcortical_genes]
    if not shared:
        raise ReferenceSetError(
            "The cortical and subcortical expression tables share no genes; "
            "they are probably from different NiSpace releases."
        )
    dropped = len(set(cortical_table.index) | subcortical_genes) - len(shared)
    if dropped:
        logger.info(
            "Expression tables: %d gene(s) present in only one table were dropped; "
            "%d shared gene(s) retained.",
            dropped,
            len(shared),
        )

    table = pd.concat([cortical_table.loc[shared], subcortical_table.loc[shared]], axis=1)
    if list(table.columns) != list(labels):
        raise ReferenceSetError(
            f"Combined table has {len(table.columns)} column(s) that do not match the "
            f"{len(labels)} parcellation label(s) in order; the tables and the "
            f"parcellations must come from the same NiSpace commit."
        )
    return table
