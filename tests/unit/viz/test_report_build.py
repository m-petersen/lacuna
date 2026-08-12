"""Tests for report discovery and building.

Fixtures (``derivatives``, ``stats_scaffold``) come from
``tests/unit/viz/conftest.py`` and are available automatically.
"""


class TestDiscovery:
    def test_finds_subjects_and_lesions(self, derivatives):
        from lacuna.viz.report.discovery import discover_report_inputs

        inputs = discover_report_inputs(derivatives)
        assert set(inputs.subjects) == {"sub-01", "sub-02"}
        assert inputs.subjects["sub-01"].lesion_mask is not None
        kinds = {(f.analysis, f.token) for f in inputs.subjects["sub-01"].features}
        assert ("fnm", "tmap") in kinds and ("fd", "testatlas") in kinds

    def test_finds_statistics_scaffolds(self, derivatives, stats_scaffold):
        from lacuna.viz.report.discovery import discover_report_inputs

        inputs = discover_report_inputs(derivatives)
        assert len(inputs.statistics_runs) == 1
        assert inputs.statistics_runs[0].provenance["analysis"] == "fd"

    def test_empty_tree_raises(self, tmp_path):
        import pytest

        from lacuna.viz.errors import VizError
        from lacuna.viz.report.discovery import discover_report_inputs

        (tmp_path / "empty").mkdir()
        with pytest.raises(VizError, match="[Nn]o renderable"):
            discover_report_inputs(tmp_path / "empty")
