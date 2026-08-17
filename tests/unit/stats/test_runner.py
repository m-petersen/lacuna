"""Tests for lacuna.stats.runner (execution mocked, annotation real)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lacuna.stats.errors import StatisticsError
from lacuna.stats.runner import annotate_vectorstats_results, convert_mif_results, run_scaffold
from lacuna.utils.mrtrix import MRtrixError


@pytest.fixture
def fake_scaffold(tmp_path):
    """Minimal vectorstats scaffold with provenance."""
    (tmp_path / "results").mkdir()
    pd.DataFrame({"index": [0, 1, 2], "element": ["a", "b", "c"]}).to_csv(
        tmp_path / "elements.tsv", sep="\t", index=False
    )
    (tmp_path / "provenance.json").write_text(
        json.dumps(
            {
                "tool": "vectorstats",
                "options": {
                    "nshuffles": 100,
                    "nthreads": None,
                    "threshold": None,
                    "extra_args": None,
                },
            }
        )
    )
    return tmp_path


@pytest.fixture
def fake_voxel_scaffold(tmp_path):
    """Minimal mrclusterstats scaffold with provenance."""
    (tmp_path / "results").mkdir()
    (tmp_path / "provenance.json").write_text(
        json.dumps(
            {
                "tool": "mrclusterstats",
                "options": {
                    "nshuffles": 100,
                    "nthreads": None,
                    "threshold": None,
                    "extra_args": None,
                },
            }
        )
    )
    return tmp_path


class TestRunScaffold:
    def test_builds_absolute_command_and_runs(self, fake_scaffold, monkeypatch):
        recorded = {}
        monkeypatch.setattr("lacuna.stats.runner.shutil.which", lambda t: f"/usr/bin/{t}")

        def fake_run(cmd, **kwargs):
            recorded["cmd"] = cmd

        monkeypatch.setattr("lacuna.stats.runner.run_mrtrix_command", fake_run)
        run_scaffold(fake_scaffold)
        cmd = recorded["cmd"]
        assert cmd[0] == "vectorstats"
        assert cmd[1] == str(fake_scaffold / "input_files.txt")
        assert cmd[-3:] == [f"{fake_scaffold}/results/", "-nshuffles", "100"]

    def test_force_passed_on_overwrite(self, fake_scaffold, monkeypatch):
        recorded = {}
        monkeypatch.setattr("lacuna.stats.runner.shutil.which", lambda t: f"/usr/bin/{t}")
        monkeypatch.setattr(
            "lacuna.stats.runner.run_mrtrix_command",
            lambda cmd, **kw: recorded.update(cmd=cmd),
        )
        run_scaffold(fake_scaffold, force=True)
        assert "-force" in recorded["cmd"]

    def test_missing_tool_raises(self, fake_scaffold, monkeypatch):
        monkeypatch.setattr("lacuna.stats.runner.shutil.which", lambda t: None)
        with pytest.raises(MRtrixError, match="vectorstats"):
            run_scaffold(fake_scaffold)

    def test_corrupt_provenance_raises(self, fake_scaffold):
        (fake_scaffold / "provenance.json").write_text("not valid json{")
        with pytest.raises(StatisticsError):
            run_scaffold(fake_scaffold)

    def test_unknown_tool_raises(self, fake_scaffold):
        (fake_scaffold / "provenance.json").write_text(
            json.dumps({"tool": "bogustats", "options": {}})
        )
        with pytest.raises(StatisticsError, match="bogustats"):
            run_scaffold(fake_scaffold)

    def test_run_scaffold_converts_for_mrclusterstats(self, fake_voxel_scaffold, monkeypatch):
        (fake_voxel_scaffold / "results" / "tvalue_t1.mif").write_bytes(b"fake mif data")
        monkeypatch.setattr("lacuna.stats.runner.shutil.which", lambda t: f"/usr/bin/{t}")
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if cmd[0] == "mrconvert":
                Path(cmd[2]).write_bytes(b"fake nifti data")

        monkeypatch.setattr("lacuna.stats.runner.run_mrtrix_command", fake_run)
        run_scaffold(fake_voxel_scaffold)

        mrconvert_calls = [c for c in calls if c[0] == "mrconvert"]
        assert mrconvert_calls, "expected an mrconvert call for mrclusterstats results"
        assert (fake_voxel_scaffold / "results" / "tvalue_t1.nii.gz").is_file()
        assert not (fake_voxel_scaffold / "results" / "tvalue_t1.mif").exists()

    def test_run_scaffold_no_convert_for_vectorstats(self, fake_scaffold, monkeypatch):
        (fake_scaffold / "results" / "Zstat_t1.csv").write_text("1.0\n2.0\n3.0\n")
        monkeypatch.setattr("lacuna.stats.runner.shutil.which", lambda t: f"/usr/bin/{t}")
        calls = []
        monkeypatch.setattr(
            "lacuna.stats.runner.run_mrtrix_command",
            lambda cmd, **kw: calls.append(cmd),
        )
        run_scaffold(fake_scaffold)
        assert not [c for c in calls if c[0] == "mrconvert"]


class TestConvertMifResults:
    def test_convert_mif_results_converts_and_removes(self, tmp_path, monkeypatch):
        results = tmp_path / "results"
        results.mkdir()
        (results / "Zstat_t1.mif").write_bytes(b"fake mif data")
        (results / "foo.mif.gz").write_bytes(b"fake compressed mif data")

        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            assert cmd[0] == "mrconvert"
            assert cmd[-1] == "-force"
            Path(cmd[2]).write_bytes(b"fake nifti data")

        monkeypatch.setattr("lacuna.stats.runner.run_mrtrix_command", fake_run)
        created = convert_mif_results(tmp_path)

        assert len(calls) == 2
        assert (results / "Zstat_t1.nii.gz").is_file()
        assert (results / "foo.nii.gz").is_file()
        assert not (results / "Zstat_t1.mif").exists()
        assert not (results / "foo.mif.gz").exists()
        assert sorted(created) == sorted([results / "Zstat_t1.nii.gz", results / "foo.nii.gz"])


class TestAnnotateVectorstatsResults:
    def _write_result(self, scaffold, name, values):
        np.savetxt(scaffold / "results" / name, np.asarray(values))

    def test_joins_results_with_regions(self, fake_scaffold):
        self._write_result(fake_scaffold, "Zstat_t1.csv", [1.0, 2.0, 3.0])
        self._write_result(fake_scaffold, "abs_effect_t1.csv", [0.1, 0.2, 0.3])
        out = annotate_vectorstats_results(fake_scaffold)
        df = pd.read_csv(out, sep="\t")
        assert list(df["element"]) == ["a", "b", "c"]
        assert "Zstat_t1" in df.columns
        assert "abs_effect_t1" in df.columns

    def test_1mpvalue_converted_to_pvalue(self, fake_scaffold):
        self._write_result(fake_scaffold, "fwe_1mpvalue_t1.csv", [0.99, 0.2, 0.0])
        df = pd.read_csv(annotate_vectorstats_results(fake_scaffold), sep="\t")
        assert "fwe_pvalue_t1" in df.columns
        assert "fwe_1mpvalue_t1" not in df.columns
        np.testing.assert_allclose(df["fwe_pvalue_t1"], [0.01, 0.8, 1.0], atol=1e-12)

    def test_uncorrected_pvalue_also_converted_from_1mp(self, fake_scaffold):
        # MRtrix stores uncorrected_pvalue as 1-p too — same convention
        # as fwe_1mpvalue, just without the explicit name (verified
        # empirically against 3.0.3: a planted overwhelming effect wrote
        # uncorrected_pvalue ~= 0.99, null elements ~= 0.4). The column
        # keeps its name because after conversion it genuinely is p.
        self._write_result(fake_scaffold, "uncorrected_pvalue_t1.csv", [0.99, 0.4, 0.0])
        df = pd.read_csv(annotate_vectorstats_results(fake_scaffold), sep="\t")
        assert "uncorrected_pvalue_t1" in df.columns
        np.testing.assert_allclose(df["uncorrected_pvalue_t1"], [0.01, 0.6, 1.0], atol=1e-12)

    def test_non_pvalue_columns_not_converted(self, fake_scaffold):
        self._write_result(fake_scaffold, "Zstat_t1.csv", [1.0, 2.0, 3.0])
        df = pd.read_csv(annotate_vectorstats_results(fake_scaffold), sep="\t")
        np.testing.assert_allclose(df["Zstat_t1"], [1.0, 2.0, 3.0], atol=1e-12)

    def test_wrong_length_files_skipped(self, fake_scaffold):
        self._write_result(fake_scaffold, "Zstat_t1.csv", [1.0, 2.0, 3.0])
        self._write_result(fake_scaffold, "weird.csv", [1.0, 2.0])
        df = pd.read_csv(annotate_vectorstats_results(fake_scaffold), sep="\t")
        assert "weird" not in df.columns

    def test_no_results_returns_none(self, fake_scaffold):
        assert annotate_vectorstats_results(fake_scaffold) is None

    def test_comma_separated_single_row_parsed(self, fake_scaffold):
        # MRtrix 3.0.3 writes some per-element result files (e.g.
        # fwe_1mpvalue_*) as a single comma-separated row instead of one
        # value per line.
        (fake_scaffold / "results" / "fwe_1mpvalue_t1.csv").write_text("0.99,0.2,0.0\n")
        df = pd.read_csv(annotate_vectorstats_results(fake_scaffold), sep="\t")
        assert "fwe_pvalue_t1" in df.columns
        np.testing.assert_allclose(df["fwe_pvalue_t1"], [0.01, 0.8, 1.0], atol=1e-12)

    def test_multi_row_csv_skipped(self, fake_scaffold):
        # e.g. betas.csv: one comma-separated row per design factor —
        # 2D data is not a per-element column, must not be misjoined.
        self._write_result(fake_scaffold, "Zstat_t1.csv", [1.0, 2.0, 3.0])
        (fake_scaffold / "results" / "betas.csv").write_text("1.0,2.0,3.0\n4.0,5.0,6.0\n")
        df = pd.read_csv(annotate_vectorstats_results(fake_scaffold), sep="\t")
        assert "betas" not in df.columns
