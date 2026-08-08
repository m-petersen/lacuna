"""Tests for input resolution in lacuna.stats.scaffold."""

import pandas as pd
import pytest

from lacuna.stats.design import load_design
from lacuna.stats.discovery import discover_features
from lacuna.stats.errors import StatisticsError
from lacuna.stats.scaffold import resolve_inputs

from .conftest import write_nifti


def _feature(derivs, analysis, token, desc=None):
    for f in discover_features(derivs):
        if f.analysis == analysis and f.token == token and (desc is None or f.desc == desc):
            return f
    raise AssertionError(f"feature {analysis}/{token} not found")


class TestResolveInputs:
    def test_design_order_preserved(self, synth_derivatives, tmp_path):
        design_path = tmp_path / "d.tsv"
        pd.DataFrame({"participant_id": ["sub-03", "sub-01"], "intercept": [1, 1]}).to_csv(
            design_path, sep="\t", index=False
        )
        design = load_design(design_path)
        inputs = resolve_inputs(_feature(synth_derivatives, "fnm", "tmap"), design)
        assert [s for s, _ in inputs] == ["sub-03", "sub-01"]

    def test_missing_subject_raises_with_hint(self, synth_derivatives, design_tsv):
        design = load_design(design_tsv)  # includes sub-03, which lacks snm
        feature = _feature(synth_derivatives, "snm", "disconnectionpct")
        with pytest.raises(StatisticsError, match="sub-03") as excinfo:
            resolve_inputs(feature, design)
        assert "lacuna check snm" in str(excinfo.value)

    def test_ambiguous_sessions_raise(self, synth_derivatives, design_tsv):
        # add a second tmap for sub-01 under a different session
        anat = synth_derivatives / "sub-01" / "anat"
        write_nifti(
            anat / "sub-01_ses-02_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz"
        )
        design = load_design(design_tsv)
        feature = _feature(synth_derivatives, "fnm", "tmap")
        with pytest.raises(StatisticsError, match="[Aa]mbiguous"):
            resolve_inputs(feature, design)

    def test_filter_matches_no_candidates_raises_distinct_error(
        self, synth_derivatives, design_tsv
    ):
        # sub-01 has two candidate sessions, but neither matches the requested filter
        anat = synth_derivatives / "sub-01" / "anat"
        write_nifti(
            anat / "sub-01_ses-02_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz"
        )
        design = load_design(design_tsv)
        feature = _feature(synth_derivatives, "fnm", "tmap")
        with pytest.raises(StatisticsError, match="sub-01") as excinfo:
            resolve_inputs(feature, design, session_id="03")
        message = str(excinfo.value)
        assert "--session-id" in message or "--label" in message
        assert "remove" not in message.lower()

    def test_session_filter_disambiguates(self, synth_derivatives, design_tsv):
        anat = synth_derivatives / "sub-01" / "anat"
        write_nifti(
            anat / "sub-01_ses-02_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz"
        )
        design = load_design(design_tsv)
        feature = _feature(synth_derivatives, "fnm", "tmap")
        inputs = resolve_inputs(feature, design, session_id="02")
        # sub-01 resolves to the ses-02 file; sub-02/03 have single sessionless files
        # → session filter only applies where the entity is present on >1 candidate,
        # so subjects with exactly one candidate keep it.
        assert len(inputs) == 3
        assert "ses-02" in inputs[0][1].name

    def test_label_filter(self, synth_derivatives, design_tsv):
        anat = synth_derivatives / "sub-01" / "anat"
        write_nifti(
            anat / "sub-01_label-wmh_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz"
        )
        design = load_design(design_tsv)
        feature = _feature(synth_derivatives, "fnm", "tmap")
        with pytest.raises(StatisticsError, match="[Aa]mbiguous"):
            resolve_inputs(feature, design)
        inputs = resolve_inputs(feature, design, label="wmh")
        assert "label-wmh" in inputs[0][1].name

    def test_design_session_column_used(self, synth_derivatives, tmp_path):
        anat = synth_derivatives / "sub-01" / "anat"
        write_nifti(
            anat / "sub-01_ses-02_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz"
        )
        design_path = tmp_path / "d.tsv"
        pd.DataFrame(
            {"participant_id": ["sub-01"], "session_id": ["ses-02"], "intercept": [1]}
        ).to_csv(design_path, sep="\t", index=False)
        design = load_design(design_path)
        inputs = resolve_inputs(_feature(synth_derivatives, "fnm", "tmap"), design)
        assert "ses-02" in inputs[0][1].name
