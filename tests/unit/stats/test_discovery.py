"""Tests for lacuna.stats.discovery."""

import pytest

from lacuna.stats.discovery import discover_features, feature_command, format_overview
from lacuna.stats.errors import StatisticsError


class TestDiscoverFeatures:
    def test_finds_voxel_and_parcel_features(self, synth_derivatives):
        features = discover_features(synth_derivatives)
        keys = {(f.analysis, f.token, f.atlas, f.kind) for f in features}
        assert ("fnm", "tmap", None, "voxel") in keys
        assert ("fnm", "rmap", None, "voxel") in keys
        assert ("snm", "disconnectionpct", None, "voxel") in keys
        # afnm parcel features are keyed by MEASURE, with the atlas as qualifier
        assert ("afnm", "afnmstatistics", "testatlas", "parcel") in keys
        assert ("afnm", "lesionweights", "testatlas", "parcel") in keys

    def test_parcel_without_desc_falls_back_to_atlas_token(self, synth_derivatives):
        # the fd fixture files carry no desc entity, so there is no measure
        # name — the atlas stands in as the token, and still qualifies it
        features = discover_features(synth_derivatives)
        fd = [f for f in features if f.analysis == "fd"]
        assert [(f.token, f.desc, f.atlas) for f in fd] == [("testatlas", None, "testatlas")]

    def test_measure_is_token_and_atlas_qualifies(self, two_atlas_derivatives):
        features = discover_features(two_atlas_derivatives)
        assert {(f.analysis, f.token, f.atlas) for f in features} == {
            ("fd", "damagepct", "atlasA"),
            ("fd", "damagebin", "atlasA"),
            ("fd", "damagepct", "atlasB"),
            ("fd", "damagebin", "atlasB"),
        }
        # one group per (analysis, measure, element space) — no collisions
        assert all(f.n_subjects == 2 for f in features)

    def test_subject_counts(self, synth_derivatives):
        features = {(f.analysis, f.token, f.atlas): f for f in discover_features(synth_derivatives)}
        assert features[("fnm", "tmap", None)].n_subjects == 3
        assert features[("snm", "disconnectionpct", None)].n_subjects == 2

    def test_tool_property(self, synth_derivatives):
        features = {(f.analysis, f.token, f.atlas): f for f in discover_features(synth_derivatives)}
        assert features[("fnm", "tmap", None)].tool == "mrclusterstats"
        assert features[("fd", "testatlas", "testatlas")].tool == "vectorstats"

    def test_ntf_features_have_no_element_space(self, tmp_path):
        import pandas as pd

        for sub in ("sub-01", "sub-02"):
            path = tmp_path / sub / "anat" / f"{sub}_method-ntf_lens-focal_fingerprint.tsv"
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"element": ["A", "B"], "value": [0.1, 0.2]}).to_csv(
                path, sep="\t", index=False
            )
        feature = next(f for f in discover_features(tmp_path) if f.analysis == "ntf")
        assert (feature.token, feature.atlas, feature.kind) == ("focal", None, "parcel")

    def test_tf_features_are_discovered_generically(self, tmp_path):
        """Pins the payoff of the fingerprint-pipeline registry: a second
        fingerprint pipeline (tf) is discovered by discover_features with
        zero code changes here, purely because its outputs follow the same
        method-/lens-/*_fingerprint.tsv shape ntf's do."""
        import pandas as pd

        for sub in ("sub-01", "sub-02"):
            path = tmp_path / sub / "anat" / f"{sub}_method-tf_lens-focal_fingerprint.tsv"
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"element": ["A", "B"], "value": [0.1, 0.2]}).to_csv(
                path, sep="\t", index=False
            )
        feature = next(f for f in discover_features(tmp_path) if f.analysis == "tf")
        assert (feature.token, feature.atlas, feature.kind) == ("focal", None, "parcel")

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
        features = {(f.analysis, f.token, f.atlas): f for f in discover_features(synth_derivatives)}
        fnm = features[("fnm", "tmap", None)]
        assert set(fnm.files) == {"sub-01", "sub-02", "sub-03"}
        path, entities = fnm.files["sub-01"][0]
        assert path.exists()
        assert entities["desc"] == "tmap"


class TestFormatOverview:
    def test_overview_lists_tokens_and_counts(self, synth_derivatives):
        text = format_overview(discover_features(synth_derivatives), synth_derivatives)
        assert "fnm" in text
        assert "tmap" in text
        # the overview describes features, it does not name the MRtrix
        # binaries that happen to implement the permutation testing
        assert "mrclusterstats" not in text
        assert "vectorstats" not in text
        assert "voxel" in text
        assert "parcel" in text
        assert "testatlas" in text

    def test_overview_columns_name_measure_and_element_space(self, two_atlas_derivatives):
        text = format_overview(discover_features(two_atlas_derivatives), two_atlas_derivatives)
        header = next(line for line in text.splitlines() if "analysis" in line)
        assert header.split() == [
            "analysis",
            "measure",
            "variant",
            "atlas",
            "kind",
            "subjects",
        ]

    def test_overview_distinguishes_variants_of_one_measure(self, tmp_path):
        """Two variants of one lens (--score) must not read as duplicate rows;
        the variant column carries the desc that tells them apart. A desc that
        IS the measure (fd damagepct) shows '-' instead of repeating it."""
        import pandas as pd

        root = tmp_path / "derivatives"
        for desc in ("temporal", "spatialmean"):
            for sub in ("sub-01", "sub-02"):
                path = (
                    root
                    / sub
                    / "anat"
                    / f"{sub}_method-ntf_lens-functional_desc-{desc}_fingerprint.tsv"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"element": ["A", "B"], "value": [0.1, 0.2]}).to_csv(
                    path, sep="\t", index=False
                )
        text = format_overview(discover_features(root), root)
        rows = [
            ln
            for ln in text.splitlines()
            if ln.strip().startswith("ntf ") and "lacuna statistics" not in ln
        ]
        assert len(rows) == 2
        assert any("temporal" in r for r in rows)
        assert any("spatialmean" in r for r in rows)

    def test_overview_prints_copyable_commands(self, two_atlas_derivatives):
        text = format_overview(discover_features(two_atlas_derivatives), two_atlas_derivatives)
        # every measure exists for both atlases here, so each command must
        # carry the --atlas qualifier that makes it unambiguous
        assert (
            f"lacuna statistics {two_atlas_derivatives} fd damagepct <output_dir> "
            "--atlas atlasA --design design.tsv --contrasts contrasts.txt"
        ) in text
        assert text.count("lacuna statistics ") == 4

    def test_command_omits_qualifier_when_unambiguous(self, synth_derivatives):
        features = discover_features(synth_derivatives)
        tmap = next(f for f in features if f.token == "tmap")
        cmd = feature_command(tmap, synth_derivatives, features)
        assert "--atlas" not in cmd
        assert f"lacuna statistics {synth_derivatives} fnm tmap <output_dir>" in cmd

    def test_overview_empty(self, tmp_path):
        (tmp_path / "sub-01").mkdir()
        text = format_overview(discover_features(tmp_path), tmp_path)
        assert "No statistics-ready features" in text
