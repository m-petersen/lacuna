"""Discover statistics-ready features in a lacuna derivatives tree.

A *feature* is a group-comparable output present across subjects. Every
feature is identified by a **measure** — the quantity being tested — and,
for atlas-based parcel data, an **element space** — the atlas whose
elements the measure is defined on. The measure is the CLI's
``<feature>`` token; the element space is ``--atlas``, needed only when
one measure exists on several atlases. This mirrors voxel data, where
the coordinate space defines the elements and the ``desc`` entity names
the measure.

- voxel features: NIfTI maps with ``method-`` and ``desc-`` entities,
  analyzed with ``mrclusterstats``. Measure = ``desc`` (e.g. fnm
  ``tmap``, snm ``disconnectionpct``); no element space.
- parcel features: ``*_parcelstats.tsv`` files with ``method-`` and
  ``atlas-`` entities, analyzed with ``vectorstats``. Measure = ``desc``
  (e.g. fd ``damagepct`` / ``damagebin``), element space = ``atlas``.
  If such a file carries no ``desc`` entity at all, the atlas name is
  used as the measure token as a fallback, so the feature stays
  addressable from the CLI (see ``discover_features``).
- profile (ntp) features: ``*_profile.tsv`` files with
  ``method-`` and ``lens-`` entities, also parcel-kind. Measure =
  ``lens`` (e.g. ``focal``, ``functional``); no element space. A
  ``source-`` entity (``pet``, ``mrna``) keeps the profiles of a
  multi-source atlas apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from lacuna.io.bids import _parse_bids_filename
from lacuna.stats.errors import StatisticsError

# subject -> list of (file path, parsed BIDS entities)
SubjectFiles = dict[str, list[tuple[Path, dict[str, str]]]]


@dataclass
class FeatureInfo:
    """One statistics-ready feature discovered in a derivatives tree."""

    analysis: str  # method entity: fd, fnm, snm, afnm, ...
    token: str  # CLI <feature> token: the MEASURE (desc, or lens for ntp)
    kind: str  # "voxel" or "parcel"
    desc: str | None  # desc entity (lens for ntp); None if absent
    atlas: str | None  # element space: the atlas; None for voxel and ntp
    source: str | None = None  # ntp reference-map source (pet, mrna); None if absent
    files: SubjectFiles = field(default_factory=dict)

    @property
    def tool(self) -> str:
        return "mrclusterstats" if self.kind == "voxel" else "vectorstats"

    @property
    def n_subjects(self) -> int:
        return len(self.files)


def discover_features(derivatives_dir: str | Path) -> list[FeatureInfo]:
    """Scan ``derivatives_dir`` for statistics-ready features.

    Files are grouped by BIDS entities into (analysis, measure, element
    space) features:

    - ``.nii.gz`` with ``method-`` and ``desc-`` → voxel feature, measure
      = ``desc``, no element space.
    - ``*_parcelstats.tsv`` with ``method-`` and ``atlas-`` → parcel
      feature, measure = ``desc``, element space = ``atlas``. **Edge
      case:** a parcelstats file with no ``desc`` entity has no measure
      name of its own, so the atlas name is used as the measure token
      instead (the element space still holds the atlas). Such a feature
      is addressed as ``lacuna statistics <dir> <analysis> <atlas>`` —
      the same string as before this file gained a ``desc`` entity.
    - ``*_profile.tsv`` with ``method-`` and ``lens-`` (ntp outputs)
      → parcel feature, measure = ``lens``, no element space; the
      ``source`` entity, when present, is part of the feature identity.

    Files without the required entities (e.g. lesion masks) are ignored.
    """
    derivatives_dir = Path(derivatives_dir)
    if not derivatives_dir.is_dir():
        raise StatisticsError(f"Derivatives directory not found: {derivatives_dir}")

    groups: dict[tuple[str, str, str | None, str, str | None, str | None], SubjectFiles] = {}

    for path in sorted(derivatives_dir.glob("sub-*/**/*")):
        if not path.is_file():
            continue
        name = path.name
        if name.endswith("_parcelstats.tsv"):
            entities = _parse_bids_filename(name)
            method, atlas, sub = entities.get("method"), entities.get("atlas"), entities.get("sub")
            if not (method and atlas and sub):
                continue
            desc = entities.get("desc")
            # the measure is the desc; with no desc there is no measure
            # name, so fall back to the atlas as the token. The key still
            # carries the atlas, so it stays unique per element space.
            key = (method, desc or atlas, desc, "parcel", atlas, None)
        elif name.endswith("_profile.tsv"):
            # Profiling (ntp) outputs: a lens-<lens> entity instead of
            # atlas/desc. The lens is the measure (the CLI token); there
            # is no element space; the source entity (pet/mrna) separates
            # the sets of a multi-source atlas.
            entities = _parse_bids_filename(name)
            method, lens, sub = (
                entities.get("method"),
                entities.get("lens"),
                entities.get("sub"),
            )
            if not (method and lens and sub):
                continue
            # The desc entity (the lens's method/aggregate, e.g. the
            # structural mean/share files) keeps variants of one lens
            # apart; collapsing them would leave subjects with several
            # candidate files per feature.
            key = (method, lens, entities.get("desc"), "parcel", None, entities.get("source"))
        elif name.endswith(".nii.gz"):
            entities = _parse_bids_filename(name)
            method, desc, sub = entities.get("method"), entities.get("desc"), entities.get("sub")
            if not (method and desc and sub):
                continue
            key = (method, desc, desc, "voxel", None, None)
        else:
            continue
        subject = f"sub-{entities['sub']}"
        groups.setdefault(key, {}).setdefault(subject, []).append((path, entities))

    features = [
        FeatureInfo(
            analysis=method,
            token=token,
            desc=desc,
            kind=kind,
            atlas=atlas,
            source=source,
            files=files,
        )
        for (method, token, desc, kind, atlas, source), files in groups.items()
    ]
    features.sort(key=lambda f: (f.analysis, f.token, f.atlas or "", f.source or ""))
    return features


def format_overview(features: list[FeatureInfo], derivatives_dir: str | Path) -> str:
    """Human-readable table of available features."""
    if not features:
        return (
            f"No statistics-ready features found in {derivatives_dir}.\n"
            "Expected lacuna outputs like '*_method-fnm_desc-tmap_*.nii.gz', "
            "'*_method-fd_*parcelstats.tsv', or "
            "'*_method-ntp_lens-*_profile.tsv' under sub-*/ directories."
        )

    # The variant column carries the desc entity when it names something the
    # measure does not (ntp --score variants of one lens); a desc that IS the
    # measure (fd damagepct, fnm tmap) would just repeat the column.
    # the source column (ntp pet/mrna) only appears when a profile has one
    show_source = any(f.source for f in features)
    header = ["analysis", "measure", "variant", "atlas", "kind", "subjects"]
    if show_source:
        header.insert(3, "source")
    rows = []
    for f in features:
        row = [
            f.analysis,
            f.token,
            f.desc if f.desc and f.desc != f.token else "-",
            f.atlas or "-",
            f.kind,
            str(f.n_subjects),
        ]
        if show_source:
            row.insert(3, f.source or "-")
        rows.append(row)
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]

    def fmt(row: list[str]) -> str:
        return "  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    lines = [f"Available features in {derivatives_dir}:", "", fmt(header)]
    lines += [fmt(r) for r in rows]
    lines += [
        "",
        "The <measure> column is the CLI feature token; the atlas, variant and source",
        "only have to be named when one measure exists in several. Ready-to-copy commands:",
        "",
    ]
    lines += [f"  {feature_command(f, derivatives_dir, features)}" for f in features]
    return "\n".join(lines)


def feature_command(
    feature: FeatureInfo,
    derivatives_dir: str | Path,
    features: list[FeatureInfo],
) -> str:
    """A copy-pasteable ``lacuna statistics`` command line for ``feature``.

    ``--atlas`` is included only when ``features`` holds the same
    analysis+measure on more than one atlas, i.e. exactly when the CLI
    would refuse the command as ambiguous.
    """
    parts = [
        "lacuna statistics",
        str(derivatives_dir),
        feature.analysis,
        feature.token,
        "<output_dir>",
    ]
    same_token = [
        f for f in features if f.analysis == feature.analysis and f.token == feature.token
    ]
    if len({f.atlas for f in same_token}) > 1 and feature.atlas:
        parts += ["--atlas", feature.atlas]
    # several desc variants of one lens (ntp --structural-score both) are
    # told apart by --score, not by the element-space flag
    if len({f.desc for f in same_token}) > 1 and feature.desc:
        parts += ["--score", feature.desc]
    if len({f.source for f in same_token}) > 1 and feature.source:
        parts += ["--source", feature.source]
    parts += ["--design design.tsv --contrasts contrasts.txt"]
    return " ".join(parts)
