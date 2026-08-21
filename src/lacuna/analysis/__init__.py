"""
Analysis modules for lesion decoding.

This module provides the base infrastructure and specific analysis implementations
for processing lesion data.

Functions
---------
list_analyses()
    List all available analysis classes discovered via auto-discovery.
get_analysis(name)
    Get an analysis class by name.

Classes
-------
BaseAnalysis
    Abstract base class for all analyses.
FunctionalNetworkMapping
    Functional lesion network mapping analysis.
ParcelAggregation
    Aggregate voxel-wise results to parcels.
FocalDamage
    Focal damage analysis.
Fingerprint
    Lesion fingerprinting against reference-map sets.
StructuralNetworkMapping
    Structural lesion network mapping analysis.
Transcriptome
    Lesion fingerprinting against gene-set expression (a Fingerprint
    subclass; same three lenses, transcriptomic reference data).

Examples
--------
>>> from lacuna.analysis import list_analyses, get_analysis
>>> for name, cls in list_analyses():
...     print(f"{name}: {cls.batch_strategy}")
FunctionalNetworkMapping: vectorized
ParcelAggregation: parallel
FocalDamage: parallel
StructuralNetworkMapping: parallel

>>> FNM = get_analysis("FunctionalNetworkMapping")
>>> analysis = FNM(connectome_name="GSP1000")
"""

from lacuna.analysis.accelerated_functional_network_mapping import (
    AcceleratedFunctionalNetworkMapping,
)
from lacuna.analysis.base import BaseAnalysis
from lacuna.analysis.fingerprint import Fingerprint
from lacuna.analysis.focal_damage import FocalDamage
from lacuna.analysis.functional_network_mapping import FunctionalNetworkMapping
from lacuna.analysis.parcel_aggregation import ParcelAggregation
from lacuna.analysis.registry import get_analysis, list_analyses
from lacuna.analysis.structural_network_mapping import StructuralNetworkMapping
from lacuna.analysis.transcriptome import Transcriptome

__all__ = [
    # Functions
    "list_analyses",
    "get_analysis",
    # Classes
    "BaseAnalysis",
    "ParcelAggregation",
    "FunctionalNetworkMapping",
    "FocalDamage",
    "Fingerprint",
    "AcceleratedFunctionalNetworkMapping",
    "StructuralNetworkMapping",
    "Transcriptome",
]
