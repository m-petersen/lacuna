"""Transcriptomic fingerprinting: a lesion against gene-set expression.

Everything about the scoring is inherited from
:class:`~lacuna.analysis.fingerprint.Fingerprint`. A gene set is a target
like any other, and the three lenses do not care whether a reference map
came from a PET scan or from AHBA transcriptomics -- the focal and
functional lenses read a target's z-scored pattern, the structural lens
reads its non-negative density, and a gene-set reference set carries both.

What differs is the reference data and the vocabulary in error messages,
both of which come from the pipeline registry.
"""

from __future__ import annotations

from lacuna.analysis.fingerprint import Fingerprint


class Transcriptome(Fingerprint):
    """Relate a lesion to gene-set expression through the three lenses."""

    pipeline_method = "tf"
