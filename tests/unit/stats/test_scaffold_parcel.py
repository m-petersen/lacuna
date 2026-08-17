"""Tests for parcel (vectorstats) scaffold construction."""

import numpy as np
import pandas as pd
import pytest

from lacuna.stats.design import load_design
from lacuna.stats.discovery import discover_features
from lacuna.stats.errors import StatisticsError
from lacuna.stats.scaffold import build_scaffold, resolve_inputs

from .conftest import REGIONS, write_parcelstats


@pytest.fixture
def parcel_setup(synth_derivatives, design_tsv, contrasts_txt, tmp_path):
    feature = next(
        f
        for f in discover_features(synth_derivatives)
        if (f.analysis, f.token, f.desc) == ("fd", "testatlas", None)
    )
    design = load_design(design_tsv)
    inputs = resolve_inputs(feature, design)
    return feature, design, inputs, contrasts_txt, tmp_path / "stats_out"


class TestBuildScaffoldParcel:
    def test_creates_vector_files_and_elements(self, parcel_setup):
        feature, design, inputs, contrasts, out = parcel_setup
        result = build_scaffold(feature, design, inputs, contrasts, out)
        assert result.tool == "vectorstats"
        for sub in ["sub-01", "sub-02", "sub-03"]:
            vec = np.loadtxt(out / "data" / f"{sub}.txt")
            assert vec.shape == (len(REGIONS),)
        elements = pd.read_csv(out / "elements.tsv", sep="\t")
        assert list(elements["element"]) == REGIONS
        assert list(elements["index"]) == list(range(len(REGIONS)))

    def test_vector_values_match_source(self, parcel_setup):
        feature, design, inputs, contrasts, out = parcel_setup
        build_scaffold(feature, design, inputs, contrasts, out)
        src = pd.read_csv(inputs[0][1], sep="\t")
        vec = np.loadtxt(out / "data" / "sub-01.txt")
        np.testing.assert_allclose(vec, src["value"].to_numpy())

    def test_input_files_reference_data_files(self, parcel_setup):
        feature, design, inputs, contrasts, out = parcel_setup
        build_scaffold(feature, design, inputs, contrasts, out)
        lines = (out / "input_files.txt").read_text().strip().splitlines()
        assert len(lines) == 3
        assert lines[0].endswith("data/sub-01.txt")

    def test_no_mask_in_scaffold_or_command(self, parcel_setup):
        feature, design, inputs, contrasts, out = parcel_setup
        build_scaffold(feature, design, inputs, contrasts, out)
        assert not (out / "mask.nii.gz").exists()
        assert "vectorstats" in (out / "command.sh").read_text()
        assert "mask" not in (out / "command.sh").read_text()

    def test_command_sh_has_no_mif_conversion(self, parcel_setup):
        # vectorstats outputs are CSVs — no .mif conversion needed for
        # parcel-level scaffolds.
        feature, design, inputs, contrasts, out = parcel_setup
        build_scaffold(feature, design, inputs, contrasts, out)
        assert "mrconvert" not in (out / "command.sh").read_text()

    def test_element_mismatch_raises(self, parcel_setup):
        feature, design, inputs, contrasts, out = parcel_setup
        write_parcelstats(inputs[1][1], regions=["regionA", "regionB", "OTHER"])
        with pytest.raises(StatisticsError, match="[Ee]lement names/order"):
            build_scaffold(feature, design, inputs, contrasts, out)

    def test_threshold_rejected_for_parcel(self, parcel_setup):
        feature, design, inputs, contrasts, out = parcel_setup
        with pytest.raises(StatisticsError, match="threshold"):
            build_scaffold(feature, design, inputs, contrasts, out, threshold=3.0)

    def test_missing_columns_raises(self, parcel_setup):
        feature, design, inputs, contrasts, out = parcel_setup
        pd.DataFrame({"name": ["a"], "val": [1.0]}).to_csv(inputs[1][1], sep="\t", index=False)
        with pytest.raises(StatisticsError, match="columns"):
            build_scaffold(feature, design, inputs, contrasts, out)

    def test_non_numeric_values_raise(self, parcel_setup):
        feature, design, inputs, contrasts, out = parcel_setup
        pd.DataFrame({"element": REGIONS, "value": ["a", "b", "c"]}).to_csv(
            inputs[1][1], sep="\t", index=False
        )
        with pytest.raises(StatisticsError, match="[Nn]on-numeric"):
            build_scaffold(feature, design, inputs, contrasts, out)
