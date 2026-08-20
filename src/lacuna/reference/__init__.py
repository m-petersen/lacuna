"""Reference-set engine: ingestion, normalization, caching, and scoring.

Shared by every fingerprint pipeline. A reference set holds one map per
target and answers two questions about each: its spatial PATTERN (z-scored,
used by the focal and functional lenses) and its DENSITY (non-negative, used
by the structural lens' endpoint products).
"""

from __future__ import annotations

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.products import iter_connectome_subject_keys, subject_key
from lacuna.reference.roi import build_set_from_roi_table
from lacuna.reference.store import build_reference_set, load_set, save_set
from lacuna.reference.types import ReferenceMapSet

__all__ = [
    "ReferenceMapSet",
    "ReferenceSetError",
    "build_reference_set",
    "build_set_from_roi_table",
    "iter_connectome_subject_keys",
    "load_set",
    "save_set",
    "subject_key",
]
