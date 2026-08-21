"""Parse NiSpace gene-set collection files into ``{set: {gene: weight}}``.

Two formats ship upstream and both reduce to the same shape:

- JSON ``{set: [gene, ...]}`` -- cell types, SynGO, GO terms, cortical
  layers, chromosomes, ProteinAtlas, HPO. Every gene weighs 1.
- CSV ``set,map,weight`` -- the ``*Weights`` variants (BrainSpan,
  GWASAtlas, ASDModules, FXSEditDiff).

Both use the ``.collect`` extension, so the format is detected from the
content rather than the filename.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from lacuna.reference.errors import ReferenceSetError

logger = logging.getLogger(__name__)

#: The header a weighted collection starts with.
_WEIGHTED_HEADER = "set,map,weight"

GeneSets = dict[str, dict[str, float]]


def parse_collection(path: str | Path) -> GeneSets:
    """Read a collection file into ``{set_name: {gene: weight}}``.

    Sets left empty (upstream, or after de-duplication) are dropped with a
    warning rather than carried as axes that can never score.
    """
    path = Path(path)
    if not path.is_file():
        raise ReferenceSetError(f"Collection file not found: {path}")

    text = path.read_text()
    if text.lstrip().startswith(_WEIGHTED_HEADER):
        sets = _parse_weighted(text, path)
    else:
        sets = _parse_json(text, path)

    empty = [name for name, genes in sets.items() if not genes]
    for name in empty:
        logger.warning("Collection %s: set %r lists no genes; dropped.", path.name, name)
        del sets[name]
    if not sets:
        raise ReferenceSetError(f"Collection {path} defines no non-empty gene sets")
    return sets


def _parse_json(text: str, path: Path) -> GeneSets:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise ReferenceSetError(
            f"Collection {path} is neither a '{_WEIGHTED_HEADER}' table nor JSON: {e}"
        ) from e
    if not isinstance(raw, dict):
        raise ReferenceSetError(f"Collection {path} is JSON but not an object of gene sets")
    return {str(name): dict.fromkeys((str(g) for g in genes), 1.0) for name, genes in raw.items()}


def _parse_weighted(text: str, path: Path) -> GeneSets:
    from io import StringIO

    import pandas as pd

    frame = pd.read_csv(StringIO(text))
    missing = {"set", "map", "weight"} - set(frame.columns)
    if missing:
        raise ReferenceSetError(f"Collection {path} lacks column(s): {', '.join(sorted(missing))}")
    weights = pd.to_numeric(frame["weight"], errors="coerce")
    if weights.isna().any():
        bad = frame.loc[weights.isna(), "weight"].head(3).tolist()
        raise ReferenceSetError(f"Collection {path} has non-numeric weight value(s): {bad}")

    sets: GeneSets = {}
    for name, gene, weight in zip(frame["set"], frame["map"], weights, strict=True):
        sets.setdefault(str(name), {})[str(gene)] = float(weight)
    return sets
