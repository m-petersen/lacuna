"""Design TSV and contrast file parsing for `lacuna statistics`.

The design file is a BIDS-style TSV: first column ``participant_id``
(``sub-`` prefix optional), optional ``session_id`` column, remaining
columns are numeric covariates used as-is and in order. The design file
is the subject selector: it defines which subjects enter the analysis
and the row order of every generated MRtrix input.

No intercept column is added automatically (MRtrix convention); a
warning is emitted when no constant column is present.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lacuna.stats.errors import StatisticsError

logger = logging.getLogger(__name__)

RESERVED_COLUMNS = ("participant_id", "session_id")


@dataclass
class Design:
    """Parsed design: subjects, optional sessions, and the numeric matrix."""

    subjects: list[str]
    session_ids: list[str] | None
    columns: list[str]
    matrix: np.ndarray  # shape (n_subjects, n_columns), float


def load_design(path: str | Path) -> Design:
    """Load and validate a design TSV."""
    import pandas as pd

    path = Path(path)
    if not path.is_file():
        raise StatisticsError(f"Design file not found: {path}")
    df = pd.read_csv(path, sep="\t")

    if "participant_id" not in df.columns:
        raise StatisticsError(
            f"Design file {path} must have a 'participant_id' column "
            f"(found: {', '.join(df.columns)})"
        )
    if len(df) == 0:
        raise StatisticsError(f"Design file {path} has no data rows (empty)")

    subjects = [s if s.startswith("sub-") else f"sub-{s}" for s in df["participant_id"].astype(str)]
    duplicates = sorted({s for s in subjects if subjects.count(s) > 1})
    if duplicates:
        raise StatisticsError(f"Duplicate participant_id in {path}: {', '.join(duplicates)}")

    session_ids = None
    if "session_id" in df.columns:
        session_ids = [s.removeprefix("ses-") for s in df["session_id"].astype(str)]

    columns = [c for c in df.columns if c not in RESERVED_COLUMNS]
    if not columns:
        raise StatisticsError(f"Design file {path} has no covariate columns")

    for col in columns:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            bad_rows = df.index[values.isna()].tolist()
            raise StatisticsError(
                f"Design column '{col}' has non-numeric or missing values "
                f"(rows {bad_rows}) in {path}"
            )
    matrix = df[columns].to_numpy(dtype=float)

    if not any(np.ptp(matrix[:, j]) == 0 for j in range(matrix.shape[1])):
        logger.warning(
            "Design matrix has no constant column. MRtrix does not add an "
            "intercept automatically — add a column of ones if your model needs one."
        )

    return Design(subjects=subjects, session_ids=session_ids, columns=columns, matrix=matrix)


def load_contrasts(path: str | Path, n_columns: int) -> np.ndarray:
    """Load an MRtrix numeric contrast file and validate its width."""
    path = Path(path)
    if not path.is_file():
        raise StatisticsError(f"Contrast file not found: {path}")
    try:
        contrasts = np.loadtxt(path, ndmin=2)
    except ValueError as e:
        raise StatisticsError(f"Malformed contrast file {path}: {e}") from e
    if contrasts.shape[1] != n_columns:
        raise StatisticsError(
            f"Contrast file {path} has {contrasts.shape[1]} columns but the "
            f"design has {n_columns} columns; each contrast row needs exactly "
            f"{n_columns} column(s)"
        )
    return contrasts
