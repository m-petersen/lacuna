"""Group-level permutation statistics on lacuna outputs (MRtrix3-backed).

Modules:
    discovery - scan a derivatives tree for statistics-ready features
    design    - design TSV and contrast file parsing/validation
    scaffold  - materialize the MRtrix-ready analysis directory
    runner    - execute mrclusterstats/vectorstats and annotate results
"""

from lacuna.stats.errors import StatisticsError

__all__ = ["StatisticsError"]
