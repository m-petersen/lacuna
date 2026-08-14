"""Discover what a derivatives tree offers for reporting.

Reuses ``lacuna.stats.discovery.discover_features`` for per-subject
renderable outputs (voxel/parcel features) and additionally locates
lesion masks and statistics scaffolds (directories with a
``provenance.json`` + ``results/``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from lacuna.io.bids import _parse_bids_filename
from lacuna.stats.discovery import FeatureInfo, discover_features
from lacuna.viz.errors import VizError


@dataclass
class ConnectivityMatrixInfo:
    """One per-subject connectivity-matrix TSV (SNM ``*_connmatrix.tsv``)."""

    path: Path
    analysis: str  # method entity: snm, ...
    atlas: str  # atlas entity (lacuna atlas slug)
    desc: str | None  # desc entity (e.g. disconnectionpct)


@dataclass
class TractogramInfo:
    """One per-subject tractogram (SNM ``*_tractogram.tck``,
    written with ``keep_intermediate=True``)."""

    path: Path
    analysis: str  # method entity: snm, ...
    desc: str | None  # desc entity (e.g. masktractogram)


@dataclass
class SubjectInputs:
    """Everything discovered for one subject."""

    subject: str
    lesion_mask: Path | None = None
    features: list[FeatureInfo] = field(default_factory=list)
    connectivity_matrices: list[ConnectivityMatrixInfo] = field(default_factory=list)
    tractograms: list[TractogramInfo] = field(default_factory=list)


@dataclass
class StatisticsRun:
    """One statistics scaffold directory."""

    scaffold_dir: Path
    provenance: dict


@dataclass
class ReportInputs:
    """Everything discovered in a derivatives tree, ready to report on."""

    root: Path
    subjects: dict[str, SubjectInputs]
    statistics_runs: list[StatisticsRun]


def discover_report_inputs(root: str | Path) -> ReportInputs:
    """Scan ``root`` for renderable subjects and statistics runs.

    Raises
    ------
    VizError
        If nothing renderable (no subject features/lesions, no
        statistics scaffolds) was found.
    """
    root = Path(root)
    subjects: dict[str, SubjectInputs] = {}

    try:
        features = discover_features(root)
    except Exception:
        features = []

    for feature in features:
        # warpedatlas* voxel outputs (SNM keep_intermediate: results
        # keyed "warped_atlas_<name>", exported as desc-warpedatlas<slug>)
        # are intermediate artifacts, not report material
        if feature.desc and feature.desc.startswith("warpedatlas"):
            continue
        for subject in feature.files:
            subjects.setdefault(subject, SubjectInputs(subject=subject)).features.append(feature)

    # lesion masks: *_mask.nii.gz files with a label- entity
    for path in sorted(root.glob("sub-*/**/*_mask.nii.gz")):
        entities = _parse_bids_filename(path.name)
        sub = entities.get("sub")
        if sub and entities.get("label"):
            entry = subjects.setdefault(f"sub-{sub}", SubjectInputs(subject=f"sub-{sub}"))
            if entry.lesion_mask is None:
                entry.lesion_mask = path

    # per-subject connectivity matrices: *_connmatrix.tsv with method- and
    # atlas- entities (SNM disconnectivity/connectivity matrix exports)
    for path in sorted(root.glob("sub-*/**/*_connmatrix.tsv")):
        entities = _parse_bids_filename(path.name)
        sub, method, atlas = entities.get("sub"), entities.get("method"), entities.get("atlas")
        if not (sub and method and atlas):
            continue
        entry = subjects.setdefault(f"sub-{sub}", SubjectInputs(subject=f"sub-{sub}"))
        entry.connectivity_matrices.append(
            ConnectivityMatrixInfo(
                path=path, analysis=method, atlas=atlas, desc=entities.get("desc")
            )
        )

    # per-subject tractograms: *_tractogram.tck with a method- entity
    # (SNM keep_intermediate exports). Only the lesion-associated MASK
    # tractogram (desc-masktractogram) is report material; the intact
    # (post-disconnection, desc-intacttractogram) complement is an
    # intermediate artifact and is excluded like warpedatlas.
    for path in sorted(root.glob("sub-*/**/*_tractogram.tck")):
        entities = _parse_bids_filename(path.name)
        sub, method = entities.get("sub"), entities.get("method")
        if not (sub and method):
            continue
        desc = entities.get("desc")
        if desc and desc.startswith("intact"):
            continue
        entry = subjects.setdefault(f"sub-{sub}", SubjectInputs(subject=f"sub-{sub}"))
        entry.tractograms.append(TractogramInfo(path=path, analysis=method, desc=desc))

    statistics_runs = []
    for prov_path in sorted(root.rglob("provenance.json")):
        scaffold = prov_path.parent
        if not (scaffold / "results").is_dir():
            continue
        try:
            provenance = json.loads(prov_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if "tool" in provenance:
            statistics_runs.append(StatisticsRun(scaffold_dir=scaffold, provenance=provenance))

    if not subjects and not statistics_runs:
        raise VizError(
            f"No renderable lacuna outputs found in {root} "
            f"(expected sub-*/ derivatives and/or statistics scaffolds)."
        )
    return ReportInputs(root=root, subjects=subjects, statistics_runs=statistics_runs)
