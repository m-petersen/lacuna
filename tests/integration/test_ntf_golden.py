"""Phase-1 regression guard: ntf fingerprints must not move.

The reference-core extraction is a refactor. This test pins the numeric
output of a full ntf run so any behavioural drift fails loudly rather than
being discovered later against real data.

Regenerate the expected values ONLY when a change is intended and reviewed:

    LACUNA_WRITE_GOLDEN=1 pytest tests/integration/test_ntf_golden.py -q
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from .test_fingerprint_e2e import ntf_pipeline  # noqa: F401  (fixture used by name)

GOLDEN_PATH = Path(__file__).parent / "ntf_golden_values.json"


def _write_requested() -> bool:
    """True when the golden file should be regenerated.

    Matches the repo's boolean-env-var convention: an explicit "0"/"false"
    means off, not on.
    """
    return os.environ.get("LACUNA_WRITE_GOLDEN", "") not in ("", "0", "false", "False")


def _collect(pipeline) -> dict[str, dict[str, dict[str, float]]]:
    """``{'<sub>|<lens part of the filename>': {element: {column: value}}}``.

    EVERY numeric column is pinned, not just ``value``: each lens also writes
    the aggregate it did not promote (``mean``/``share``), and the functional
    lens writes ``share_left``/``share_right``. Those are computed on their own
    paths, so a refactor could move one while leaving ``value`` untouched --
    which is exactly the drift this guard exists to catch.
    """
    output_dir = pipeline["output_dir"]
    collected: dict[str, dict[str, dict[str, float]]] = {}
    for path in sorted(output_dir.rglob("*_fingerprint.tsv")):
        assert "method-ntf_" in path.name, f"unexpected fingerprint filename: {path.name}"
        frame = pd.read_csv(path, sep="\t")
        key = path.name.split("_label-")[0] + "|" + path.name.split("method-ntf_")[1]
        numeric = [
            column
            for column in frame.columns
            if column != "element" and pd.api.types.is_numeric_dtype(frame[column])
        ]
        collected[key] = {
            str(row["element"]): {column: float(row[column]) for column in numeric}
            for _, row in frame.iterrows()
        }
    return collected


def test_ntf_fingerprints_match_golden(ntf_pipeline):  # noqa: F811 (redefines the imported fixture)
    actual = _collect(ntf_pipeline)
    assert actual, "the pipeline wrote no fingerprints"

    if _write_requested():
        GOLDEN_PATH.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        pytest.skip(f"wrote {GOLDEN_PATH}")

    expected = json.loads(GOLDEN_PATH.read_text())
    assert sorted(actual) == sorted(expected), "the set of written fingerprints changed"
    for key in expected:
        for element, columns in expected[key].items():
            for column, value in columns.items():
                assert actual[key][element][column] == pytest.approx(
                    value, rel=1e-9, nan_ok=True
                ), f"{key} / {element} / {column} moved"
