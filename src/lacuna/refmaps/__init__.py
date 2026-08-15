"""Reference-map engine: ingestion, normalization, caching, and scoring.

Relates lesions to named reference-map sets (bundled neurotransmitter PET
collection, custom NIfTI directories, or ROI tables painted onto a
parcellation).
"""

from __future__ import annotations

from lacuna.refmaps.errors import RefmapError
from lacuna.refmaps.store import build_reference_set, load_set, save_set
from lacuna.refmaps.types import ReferenceMapSet

__all__ = [
    "ReferenceMapSet",
    "RefmapError",
    "build_reference_set",
    "load_set",
    "save_set",
]
