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
from lacuna.reference.pipelines import is_fingerprint
from lacuna.stats.discovery import FeatureInfo, discover_features
from lacuna.viz.errors import VizError

#: Fingerprint aggregates the report leaves out. ``diversity`` is a
#: per-lesion SCALAR, not a profile -- one number has nothing to show on a
#: page built around per-target radars, and it reads far better as a column
#: of the group table ``lacuna collect`` writes. The lateralized shares are
#: the whole-brain ``share`` split by hemisphere: a per-hemisphere follow-up
#: to a question the unsplit share already answers on the page. Both remain
#: on disk and reach ``lacuna statistics``/``collect`` untouched -- this is
#: a REPORT filter, not a pipeline one.
_SKIPPED_FINGERPRINT_DESCS = frozenset({"diversity", "shareleft", "shareright"})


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


def _label_hint(subj: SubjectInputs) -> str | None:
    """The ``label`` entity of one of this subject's analysis outputs, if any.

    Used to prefer a matching lesion mask when falling back to a BIDS root
    (a subject can in principle have masks for more than one label).
    """
    for feature in subj.features:
        for _path, entities in feature.files.get(subj.subject, []):
            label = entities.get("label")
            if label:
                return label
    return None


def _find_bids_lesion_mask(bids_dir: Path, subject: str, label_hint: str | None) -> Path | None:
    """Look for a lesion mask for ``subject`` under a raw BIDS root.

    Searches ``<bids_dir>/<subject>/[ses-*/]anat/*_mask.nii.gz``. When
    ``label_hint`` is given (the ``label`` entity of the subject's other
    analysis outputs), a matching ``label-`` file is preferred; otherwise
    the first sorted match is used.
    """
    candidates = sorted(bids_dir.glob(f"{subject}/**/anat/*_mask.nii.gz"))
    if not candidates:
        return None
    if label_hint:
        for path in candidates:
            if _parse_bids_filename(path.name).get("label") == label_hint:
                return path
    return candidates[0]


def discover_report_inputs(root: str | Path, bids_dir: str | Path | None = None) -> ReportInputs:
    """Scan ``root`` for renderable subjects and statistics runs.

    Parameters
    ----------
    root:
        A lacuna derivatives directory.
    bids_dir:
        Optional root of the original BIDS dataset. For any subject whose
        derivatives don't include a lesion mask copy (e.g. runs made with
        ``--no-lesion-copy``), a mask is looked up here instead
        (``<bids_dir>/sub-XX/[ses-YY/]anat/*_mask.nii.gz``). Subjects that
        still have no mask simply get no lesion section — this is not an
        error.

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
        if is_fingerprint(feature.analysis) and feature.desc in _SKIPPED_FINGERPRINT_DESCS:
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

    # Rescue lesion masks for subjects whose derivatives don't have one
    # (e.g. produced with --no-lesion-copy, or from before export-by-default).
    if bids_dir is not None:
        bids_dir = Path(bids_dir)
        for subject_name, subj in subjects.items():
            if subj.lesion_mask is not None:
                continue
            subj.lesion_mask = _find_bids_lesion_mask(bids_dir, subject_name, _label_hint(subj))

    if not subjects and not statistics_runs:
        raise VizError(
            f"No renderable lacuna outputs found in {root} "
            f"(expected sub-*/ derivatives and/or statistics scaffolds)."
        )
    return ReportInputs(root=root, subjects=subjects, statistics_runs=statistics_runs)
