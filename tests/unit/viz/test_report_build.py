"""Tests for report discovery and building.

Fixtures (``derivatives``, ``stats_scaffold``) come from
``tests/unit/viz/conftest.py`` and are available automatically.
"""

import json

from .conftest import AFFINE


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


class TestBuildReports:
    def test_subject_and_index_pages(self, derivatives):
        from lacuna.viz.report.build import build_reports

        result = build_reports(derivatives)
        reports = derivatives / "reports"
        assert (reports / "index.html").is_file()
        assert (reports / "sub-01_report.html").is_file()
        html = (reports / "sub-01_report.html").read_text()
        assert "fnm" in html and "fd" in html  # one section per analysis
        assert "parcel-table" in html  # fd table rendered
        assert "data-nv-config" in html  # niivue panel present
        assert (reports / "assets" / "report.css").is_file()
        assert (reports / "assets" / "niivue.umd.js").is_file()
        assert result.warnings is not None  # list, possibly empty

    def test_index_links_subjects(self, derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        index = (derivatives / "reports" / "index.html").read_text()
        assert "sub-01_report.html" in index and "sub-02_report.html" in index

    def test_renderer_failure_becomes_error_card(self, derivatives, monkeypatch):
        from lacuna.core.data_types import VoxelMap
        from lacuna.viz import registry as reg
        from lacuna.viz.errors import RendererUnavailable
        from lacuna.viz.report import build as build_mod

        def boom(*a, **k):
            raise RendererUnavailable("no GL for testing")

        monkeypatch.setitem(reg._REGISTRY, (VoxelMap, "slices"), boom)

        result = build_mod.build_reports(derivatives)
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        assert "no GL for testing" in html  # degradation card, not a crash
        assert any("no GL" in w for w in result.warnings)

    def test_relative_references_resolve(self, derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        # niivue volume URLs are relative to reports/ and the files exist
        import re

        for match in re.findall(r'"url": "([^"]+)"', html):
            assert (derivatives / "reports" / match).resolve().is_file()

    def test_incremental_rebuild_keeps_thumbnails(self, derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        first_index = (derivatives / "reports" / "index.html").read_text()
        first_thumb_count = first_index.count('<img class="thumb"')

        # second run without overwrite: every subject page is skipped, but
        # the index is always rewritten — thumbnails must survive.
        build_reports(derivatives)
        second_index = (derivatives / "reports" / "index.html").read_text()
        second_thumb_count = second_index.count('<img class="thumb"')

        assert first_thumb_count > 0
        assert second_thumb_count == first_thumb_count

    def test_niivue_config_ampersand_round_trips(self, tmp_path):
        # A literal "&" in a referenced file path must survive the
        # data-nv-config HTML attribute round trip (escape order matters:
        # '&' before "'", else "&#39;" gets corrupted into "&amp;#39;").
        import html as html_mod
        import os
        import re

        import nibabel as nib
        import numpy as np

        from lacuna.core.data_types import VoxelMap
        from lacuna.viz.report.build import _niivue_panel
        from lacuna.viz.style import Style

        img = nib.Nifti1Image(np.zeros((3, 3, 3), dtype="float32"), AFFINE)
        container = VoxelMap(name="v", data=img, space="MNI152NLin6Asym", resolution=2.0)

        source = tmp_path / "sub-01" / "anat" / "sub-01_desc-a&b_statmap.nii.gz"
        source.parent.mkdir(parents=True)
        nib.save(img, source)
        reports_dir = tmp_path / "reports"
        reports_dir.mkdir()

        panel_html = _niivue_panel(
            container,
            "stat",
            warnings=[],
            slot="test",
            style=Style(),
            source_file=source,
            reports_dir=reports_dir,
            bundle=False,
        )
        match = re.search(r"data-nv-config='([^']*)'", panel_html)
        assert match is not None
        config = json.loads(html_mod.unescape(match.group(1)))
        expected_url = os.path.relpath(source, reports_dir).replace(os.sep, "/")
        assert config["volumes"][0]["url"] == expected_url
        assert "&" in expected_url  # sanity: the test actually exercises escaping


class TestGroupReports:
    def test_vectorstats_group_page(self, derivatives, stats_scaffold):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        pages = list((derivatives / "reports").glob("group_*_report.html"))
        assert len(pages) == 1
        html = pages[0].read_text()
        assert "fd" in html and "testatlas" in html
        assert "fwe_pvalue_t1" in html  # annotated columns shown
        assert "0.040" in html  # significant value present
        assert "vectorstats" in html  # provenance summary

    def test_mrclusterstats_group_page(self, derivatives):
        import nibabel as nib
        import numpy as np

        scaffold = derivatives / "stats_voxel"
        results = scaffold / "results"
        results.mkdir(parents=True)
        (scaffold / "provenance.json").write_text(
            json.dumps(
                {
                    "analysis": "fnm",
                    "feature": "tmap",
                    "kind": "voxel",
                    "tool": "mrclusterstats",
                    "subjects": ["sub-01", "sub-02"],
                    "options": {},
                    "command": "mrclusterstats ...",
                }
            )
        )
        rng = np.random.default_rng(1)
        for name in ["Zstat_t1.nii.gz", "fwe_1mpvalue_t1.nii.gz"]:
            nib.save(
                nib.Nifti1Image(rng.random((5, 5, 5)).astype("float32"), AFFINE),
                results / name,
            )
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        page = next((derivatives / "reports").glob("group_*fnm*_report.html"))
        html = page.read_text()
        assert "Zstat_t1" in html
        assert "1−p" in html or "1-p" in html  # the FWE map is labeled as 1-p


class TestBundleMode:
    def test_bundle_self_contained(self, derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives, bundle=True)
        page = derivatives / "reports" / "sub-01_report.bundle.html"
        html = page.read_text()
        assert "data:application/octet-stream;base64," in html
        assert "niivue" in html.lower()  # JS inlined
        # no external local references
        assert 'src="assets/' not in html and 'href="assets/' not in html
