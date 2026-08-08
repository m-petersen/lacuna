"""Tests for lacuna.stats.discovery."""

import pytest

from lacuna.stats.discovery import discover_features, format_overview
from lacuna.stats.errors import StatisticsError


class TestDiscoverFeatures:
    def test_finds_voxel_and_parcel_features(self, synth_derivatives):
        features = discover_features(synth_derivatives)
        keys = {(f.analysis, f.token, f.desc, f.kind) for f in features}
        assert ("fnm", "tmap", "tmap", "voxel") in keys
        assert ("fnm", "rmap", "rmap", "voxel") in keys
        assert ("snm", "disconnectionpct", "disconnectionpct", "voxel") in keys
        assert ("fd", "testatlas", None, "parcel") in keys
        assert ("afnm", "testatlas", "afnmstatistics", "parcel") in keys
        assert ("afnm", "testatlas", "lesionweights", "parcel") in keys

    def test_subject_counts(self, synth_derivatives):
        features = {(f.analysis, f.token, f.desc): f for f in discover_features(synth_derivatives)}
        assert features[("fnm", "tmap", "tmap")].n_subjects == 3
        assert features[("snm", "disconnectionpct", "disconnectionpct")].n_subjects == 2

    def test_tool_property(self, synth_derivatives):
        features = {(f.analysis, f.token, f.desc): f for f in discover_features(synth_derivatives)}
        assert features[("fnm", "tmap", "tmap")].tool == "mrclusterstats"
        assert features[("fd", "testatlas", None)].tool == "vectorstats"

    def test_mask_files_ignored(self, synth_derivatives):
        # mask.nii.gz files have no method- entity and must not appear
        for f in discover_features(synth_derivatives):
            for candidates in f.files.values():
                for path, _ in candidates:
                    assert "_mask" not in path.name

    def test_missing_dir_raises(self, tmp_path):
        with pytest.raises(StatisticsError, match="not found"):
            discover_features(tmp_path / "nope")

    def test_files_map_subject_to_paths(self, synth_derivatives):
        features = {(f.analysis, f.token, f.desc): f for f in discover_features(synth_derivatives)}
        fnm = features[("fnm", "tmap", "tmap")]
        assert set(fnm.files) == {"sub-01", "sub-02", "sub-03"}
        path, entities = fnm.files["sub-01"][0]
        assert path.exists()
        assert entities["desc"] == "tmap"


class TestFormatOverview:
    def test_overview_lists_tokens_and_counts(self, synth_derivatives):
        text = format_overview(discover_features(synth_derivatives), synth_derivatives)
        assert "fnm" in text
        assert "tmap" in text
        assert "mrclusterstats" in text
        assert "vectorstats" in text
        assert "testatlas" in text

    def test_overview_empty(self, tmp_path):
        (tmp_path / "sub-01").mkdir()
        text = format_overview(discover_features(tmp_path), tmp_path)
        assert "No statistics-ready features" in text
