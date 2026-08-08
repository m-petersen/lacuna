"""Materialize the MRtrix-ready statistics directory (scaffold).

The scaffold contains everything mrclusterstats/vectorstats need:
input file list (design row order), numeric design matrix, contrasts,
mask (voxel), per-subject vector files (parcel), an executable
command.sh, and provenance.json.
"""

from __future__ import annotations

import logging
from pathlib import Path

from lacuna.stats.design import Design
from lacuna.stats.discovery import FeatureInfo
from lacuna.stats.errors import StatisticsError

logger = logging.getLogger(__name__)

# resolved inputs: (subject_id, file path), in design row order
Inputs = list[tuple[str, Path]]


def resolve_inputs(
    feature: FeatureInfo,
    design: Design,
    session_id: str | None = None,
    label: str | None = None,
) -> Inputs:
    """Map each design subject to exactly one feature file.

    ``--session-id``/``--label`` filters and the design's ``session_id``
    column narrow the candidates *only for subjects with more than one
    candidate file* — a subject with a single unambiguous file keeps it.
    Raises if any subject is missing entirely or remains ambiguous.
    """
    missing: list[str] = []
    ambiguous: list[str] = []
    filtered_out: list[str] = []
    inputs: Inputs = []

    for i, subject in enumerate(design.subjects):
        candidates = feature.files.get(subject, [])
        had_candidates = bool(candidates)
        if len(candidates) > 1:
            filtered = candidates
            if session_id is not None:
                filtered = [c for c in filtered if c[1].get("ses") == session_id]
            if design.session_ids is not None:
                filtered = [c for c in filtered if c[1].get("ses") == design.session_ids[i]]
            if label is not None:
                filtered = [c for c in filtered if c[1].get("label") == label]
            rejected = candidates
            candidates = filtered
        else:
            rejected = candidates
        if not candidates:
            if had_candidates:
                names = ", ".join(c[0].name for c in rejected)
                filtered_out.append(f"{subject}: {names}")
            else:
                missing.append(subject)
        elif len(candidates) > 1:
            names = ", ".join(c[0].name for c in candidates)
            ambiguous.append(f"{subject}: {names}")
        else:
            inputs.append((subject, candidates[0][0]))

    if missing:
        raise StatisticsError(
            f"{len(missing)} design subject(s) have no "
            f"'{feature.analysis} {feature.token}' output: {', '.join(missing)}\n"
            f"Use 'lacuna check {feature.analysis}' to inspect completeness, or "
            f"remove these subjects from the design file."
        )
    if filtered_out:
        raise StatisticsError(
            "--session-id/--label filters (or the design's session_id column) matched "
            "none of the candidate files for some subjects:\n  " + "\n  ".join(filtered_out)
        )
    if ambiguous:
        raise StatisticsError(
            "Ambiguous feature files for some subjects — disambiguate with "
            "--session-id/--label or a session_id design column:\n  " + "\n  ".join(ambiguous)
        )
    return inputs
