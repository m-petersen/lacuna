"""Discover statistics-ready features in a lacuna derivatives tree.

A *feature* is a group-comparable output present across subjects:

- voxel features: NIfTI maps keyed by (method, desc) entities, analyzed
  with ``mrclusterstats`` (e.g. fnm tmap, snm disconnectionpct)
- parcel features: ``*_parcelstats.tsv`` files keyed by (method, atlas,
  desc) entities, analyzed with ``vectorstats`` (e.g. fd per atlas).
  Fingerprint (ntf) outputs are also parcel features: ``*_fingerprint.tsv``
  files keyed by (method, refmap, lens) entities instead of atlas/desc —
  the reference-map set name becomes the token, the lens becomes desc.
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
    token: str  # CLI feature token: desc (voxel) or atlas (parcel)
    kind: str  # "voxel" or "parcel"
    desc: str | None  # desc entity (None if absent)
    atlas: str | None  # atlas entity (parcel only)
    files: SubjectFiles = field(default_factory=dict)

    @property
    def tool(self) -> str:
        return "mrclusterstats" if self.kind == "voxel" else "vectorstats"

    @property
    def n_subjects(self) -> int:
        return len(self.files)


def discover_features(derivatives_dir: str | Path) -> list[FeatureInfo]:
    """Scan ``derivatives_dir`` for statistics-ready features.

    Files are grouped by BIDS entities: ``.nii.gz`` files with both
    ``method-`` and ``desc-`` entities become voxel features;
    ``*_parcelstats.tsv`` files with ``method-`` and ``atlas-`` entities
    become parcel features; ``*_fingerprint.tsv`` files with ``method-``,
    ``refmap-`` and ``lens-`` entities (Fingerprint/ntf outputs) also
    become parcel features, keyed by refmap set instead of atlas. Files
    without the required entities (e.g. lesion masks) are ignored.
    """
    derivatives_dir = Path(derivatives_dir)
    if not derivatives_dir.is_dir():
        raise StatisticsError(f"Derivatives directory not found: {derivatives_dir}")

    groups: dict[tuple[str, str, str | None, str, str | None], SubjectFiles] = {}

    for path in sorted(derivatives_dir.glob("sub-*/**/*")):
        if not path.is_file():
            continue
        name = path.name
        if name.endswith("_parcelstats.tsv"):
            entities = _parse_bids_filename(name)
            method, atlas, sub = entities.get("method"), entities.get("atlas"), entities.get("sub")
            if not (method and atlas and sub):
                continue
            key = (method, atlas, entities.get("desc"), "parcel", atlas)
        elif name.endswith("_fingerprint.tsv"):
            # Fingerprint (ntf) outputs: refmap-<set>_lens-<lens> entities
            # instead of atlas/desc. The refmap set is the CLI token (like
            # an atlas name); the lens is the desc (like an fnm/afnm desc
            # entity distinguishing sub-features of one token).
            entities = _parse_bids_filename(name)
            method, refmap, lens, sub = (
                entities.get("method"),
                entities.get("refmap"),
                entities.get("lens"),
                entities.get("sub"),
            )
            if not (method and refmap and lens and sub):
                continue
            key = (method, refmap, lens, "parcel", refmap)
        elif name.endswith(".nii.gz"):
            entities = _parse_bids_filename(name)
            method, desc, sub = entities.get("method"), entities.get("desc"), entities.get("sub")
            if not (method and desc and sub):
                continue
            key = (method, desc, desc, "voxel", None)
        else:
            continue
        subject = f"sub-{entities['sub']}"
        groups.setdefault(key, {}).setdefault(subject, []).append((path, entities))

    features = [
        FeatureInfo(analysis=method, token=token, desc=desc, kind=kind, atlas=atlas, files=files)
        for (method, token, desc, kind, atlas), files in groups.items()
    ]
    features.sort(key=lambda f: (f.analysis, f.token, f.desc or ""))
    return features


def format_overview(features: list[FeatureInfo], derivatives_dir: str | Path) -> str:
    """Human-readable table of available features."""
    if not features:
        return (
            f"No statistics-ready features found in {derivatives_dir}.\n"
            "Expected lacuna outputs like '*_method-fnm_desc-tmap_*.nii.gz', "
            "'*_method-fd_*parcelstats.tsv', or "
            "'*_method-ntf_refmap-*_lens-*_fingerprint.tsv' under sub-*/ directories."
        )

    header = ["analysis", "feature", "desc", "tool", "subjects"]
    rows = [[f.analysis, f.token, f.desc or "-", f.tool, str(f.n_subjects)] for f in features]
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]

    def fmt(row: list[str]) -> str:
        return "  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    lines = [f"Available features in {derivatives_dir}:", "", fmt(header)]
    lines += [fmt(r) for r in rows]
    lines += [
        "",
        "Run: lacuna statistics <derivatives_dir> <analysis> <feature> <output_dir> \\",
        "         --design design.tsv --contrasts contrasts.txt",
    ]
    return "\n".join(lines)
