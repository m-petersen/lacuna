"""Parse gene-set collection files into ``{set: {gene: weight}}``.

Three formats are recognised, told apart by content rather than extension:

- CSV ``set,map,weight`` -- the NiSpace ``*Weights`` variants (BrainSpan,
  GWASAtlas, ASDModules, FXSEditDiff). Detected by its literal header line.
- JSON ``{set: [gene, ...]}`` -- the other NiSpace collections: cell types,
  SynGO, GO terms, cortical layers, chromosomes, ProteinAtlas, HPO. Every
  gene weighs 1. Detected by a leading ``{`` or ``[``.
- Plain gene list -- anything else: one gene symbol per line, ``#``
  comments, for a user's own gene set (e.g. from a paper's supplementary
  table). Every gene weighs 1 and the file becomes a single set named
  after the file's stem.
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

    Detects the format from the content, in order: a leading ``set,map,weight``
    header reads as the weighted CSV format; a leading ``{`` or ``[`` reads as
    the JSON format; anything else reads as a plain gene list, one symbol per
    line. See the module docstring for the three formats.

    Sets left empty (upstream, or after de-duplication) are dropped with a
    warning rather than carried as axes that can never score.
    """
    path = Path(path)
    if not path.is_file():
        raise ReferenceSetError(f"Collection file not found: {path}")

    text = path.read_text()
    stripped = text.lstrip()
    if stripped.startswith(_WEIGHTED_HEADER):
        sets = _parse_weighted(text, path)
    elif stripped.startswith("{") or stripped.startswith("["):
        sets = _parse_json(text, path)
    else:
        sets = _parse_gene_list(text, path)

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
    # Negative weights would silently break the density contract: the density
    # profile is a weighted mean of raw (non-negative) expression, and the
    # structural lens multiplies the values at a streamline's two endpoints.
    # Let a density go negative and two target-POOR endpoints score like two
    # rich ones -- the exact failure the density representation exists to
    # prevent. A set whose weights also summed to <= 0 would additionally
    # collapse to silent NaN in the weighted mean. Refuse both up front.
    if (weights < 0).any():
        offending = frame.loc[weights < 0, "set"].unique()[:3].tolist()
        raise ReferenceSetError(
            f"Collection {path} has negative weight(s), in set(s): "
            f"{', '.join(map(str, offending))}. lacuna's density profile is a "
            "weighted mean of non-negative expression values and the structural "
            "lens multiplies endpoint values, so a negative weight can flip a "
            "density's sign and corrupt that lens. Split a signed collection "
            "into separate up- and down-weighted sets, each with positive weights."
        )

    sets: GeneSets = {}
    for name, gene, weight in zip(frame["set"], frame["map"], weights, strict=True):
        sets.setdefault(str(name), {})[str(gene)] = float(weight)
    return sets


#: Gene-set collections lacuna ships itself, by name.
BUNDLED_COLLECTIONS = {"nt-genes": "nt_genes.json"}


def load_bundled_collection(name: str) -> GeneSets:
    """Load a collection lacuna ships rather than one fetched from NiSpace.

    Unlike :func:`parse_collection`, an EMPTY set is kept. ``nt-genes``
    deliberately carries six targets whose genes are absent from the AHBA
    table: dropping them would leave the transcriptomic fingerprint with
    fewer axes than the neurotransmitter one, so the two could no longer be
    overlaid. An empty set scores NaN, which a radar renders as a gap.
    """
    from lacuna.data.mrna import bundled_collection_path

    if name not in BUNDLED_COLLECTIONS:
        known = ", ".join(sorted(BUNDLED_COLLECTIONS))
        raise ReferenceSetError(f"Unknown bundled collection {name!r} (known: {known})")
    raw = json.loads(bundled_collection_path(BUNDLED_COLLECTIONS[name]).read_text())
    return {
        str(target): dict.fromkeys((str(g) for g in genes), 1.0)
        for target, genes in raw["sets"].items()
    }


def _parse_gene_list(text: str, path: Path) -> GeneSets:
    """One gene symbol per line, ``#`` comments, all weighted 1.

    The whole file becomes a single set named after ``path.stem`` -- the
    format a user hand-writes or pastes from a paper's supplementary table.
    """
    genes: dict[str, float] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if any(ch.isspace() for ch in line):
            raise ReferenceSetError(
                f"Collection {path} line {lineno}: {line!r} contains whitespace "
                "-- expected one gene symbol per line (a TSV, or a pasted "
                "table header?)"
            )
        genes[line] = 1.0
    if not genes:
        raise ReferenceSetError(f"Collection {path} lists no genes")
    return {path.stem: genes}
