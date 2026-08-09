"""Tests for lacuna.stats.design."""

import numpy as np
import pandas as pd
import pytest

from lacuna.stats.design import load_contrasts, load_design
from lacuna.stats.errors import StatisticsError


class TestLoadDesign:
    def test_basic(self, design_tsv):
        design = load_design(design_tsv)
        assert design.subjects == ["sub-01", "sub-02", "sub-03"]
        assert design.columns == ["intercept", "group"]
        assert design.matrix.shape == (3, 2)
        assert design.session_ids is None

    def test_participant_id_prefix_normalized(self, tmp_path):
        path = tmp_path / "d.tsv"
        pd.DataFrame({"participant_id": ["01", "sub-02"], "x": [1.0, 2.0]}).to_csv(
            path, sep="\t", index=False
        )
        assert load_design(path).subjects == ["sub-01", "sub-02"]

    def test_session_id_column_normalized(self, tmp_path):
        path = tmp_path / "d.tsv"
        pd.DataFrame(
            {"participant_id": ["sub-01", "sub-02"], "session_id": ["ses-01", "02"], "x": [1, 2]}
        ).to_csv(path, sep="\t", index=False)
        assert load_design(path).session_ids == ["01", "02"]

    def test_missing_participant_id_raises(self, tmp_path):
        path = tmp_path / "d.tsv"
        pd.DataFrame({"subject": ["a"], "x": [1]}).to_csv(path, sep="\t", index=False)
        with pytest.raises(StatisticsError, match="participant_id"):
            load_design(path)

    def test_duplicate_subjects_raise(self, tmp_path):
        path = tmp_path / "d.tsv"
        pd.DataFrame({"participant_id": ["sub-01", "sub-01"], "x": [1, 2]}).to_csv(
            path, sep="\t", index=False
        )
        with pytest.raises(StatisticsError, match="[Dd]uplicate"):
            load_design(path)

    def test_non_numeric_covariate_raises(self, tmp_path):
        path = tmp_path / "d.tsv"
        pd.DataFrame({"participant_id": ["sub-01"], "group": ["patient"]}).to_csv(
            path, sep="\t", index=False
        )
        with pytest.raises(StatisticsError, match="group"):
            load_design(path)

    def test_nan_raises(self, tmp_path):
        path = tmp_path / "d.tsv"
        pd.DataFrame({"participant_id": ["sub-01", "sub-02"], "age": [63.0, np.nan]}).to_csv(
            path, sep="\t", index=False
        )
        with pytest.raises(StatisticsError, match="age"):
            load_design(path)

    def test_no_covariates_raises(self, tmp_path):
        path = tmp_path / "d.tsv"
        pd.DataFrame({"participant_id": ["sub-01"]}).to_csv(path, sep="\t", index=False)
        with pytest.raises(StatisticsError, match="covariate"):
            load_design(path)

    def test_empty_design_raises(self, tmp_path):
        path = tmp_path / "d.tsv"
        pd.DataFrame({"participant_id": [], "x": []}).to_csv(path, sep="\t", index=False)
        with pytest.raises(StatisticsError, match="no data rows|empty"):
            load_design(path)

    def test_warns_without_constant_column(self, tmp_path, caplog):
        path = tmp_path / "d.tsv"
        pd.DataFrame({"participant_id": ["sub-01", "sub-02"], "group": [0, 1]}).to_csv(
            path, sep="\t", index=False
        )
        with caplog.at_level("WARNING"):
            load_design(path)
        assert "intercept" in caplog.text.lower()

    def test_no_warning_with_constant_column(self, design_tsv, caplog):
        with caplog.at_level("WARNING"):
            load_design(design_tsv)
        assert caplog.text == ""


class TestLoadContrasts:
    def test_basic(self, contrasts_txt):
        contrasts = load_contrasts(contrasts_txt, n_columns=2)
        assert contrasts.shape == (1, 2)

    def test_multiple_rows(self, tmp_path):
        path = tmp_path / "c.txt"
        path.write_text("0 1\n0 -1\n")
        assert load_contrasts(path, n_columns=2).shape == (2, 2)

    def test_width_mismatch_raises(self, contrasts_txt):
        with pytest.raises(StatisticsError, match="2 column"):
            load_contrasts(contrasts_txt, n_columns=3)

    def test_malformed_raises(self, tmp_path):
        path = tmp_path / "c.txt"
        path.write_text("0 banana\n")
        with pytest.raises(StatisticsError, match="contrast"):
            load_contrasts(path, n_columns=2)
