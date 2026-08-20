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

from .test_fingerprint_e2e import (  # noqa: F401  (fixtures used by name)
    REFSET_NAME,
    ntf_pipeline,
)

GOLDEN_PATH = Path(__file__).parent / "ntf_golden_values.json"


def _collect(pipeline) -> dict[str, dict[str, float]]:
    """{'<sub>|<lens part of the filename>': {target: value}} for every fingerprint."""
    output_dir = pipeline["output_dir"]
    collected: dict[str, dict[str, float]] = {}
    for path in sorted(output_dir.rglob("*_fingerprint.tsv")):
        frame = pd.read_csv(path, sep="\t")
        key = path.name.split("_label-")[0] + "|" + path.name.split("method-ntf_")[1]
        collected[key] = {
            str(row.element): float(row.value) for row in frame.itertuples()
        }
    return collected


def test_ntf_fingerprints_match_golden(ntf_pipeline):
    actual = _collect(ntf_pipeline)
    assert actual, "the pipeline wrote no fingerprints"

    if os.environ.get("LACUNA_WRITE_GOLDEN"):
        GOLDEN_PATH.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        pytest.skip(f"wrote {GOLDEN_PATH}")

    expected = json.loads(GOLDEN_PATH.read_text())
    assert sorted(actual) == sorted(expected), "the set of written fingerprints changed"
    for key in expected:
        for target, value in expected[key].items():
            assert actual[key][target] == pytest.approx(value, rel=1e-9, nan_ok=True), (
                f"{key} / {target} moved"
            )
