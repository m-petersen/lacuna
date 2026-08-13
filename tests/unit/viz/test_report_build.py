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

    def test_niivue_volume_names_carry_nifti_extension(self, derivatives):
        # niivue 0.45 sniffs the volume format from getFileExt(name || url):
        # the name wins over the url, and an extensionless name makes
        # loadVolumes throw ("p is undefined") — panels then never render.
        # So volume names need the .nii.gz suffix in reference mode too.
        import re

        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        names = re.findall(r'"name": "([^"]+)"', html)
        assert names, "no niivue volume names found"
        assert all(name.endswith(".nii.gz") for name in names), names

    def test_partial_rebuild_keeps_all_subjects_in_index(self, derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)  # full cohort
        build_reports(derivatives, subjects=["sub-01"])  # filtered rebuild

        index = (derivatives / "reports" / "index.html").read_text()
        assert "sub-01_report.html" in index
        assert "sub-02_report.html" in index  # must not vanish from the index

    def test_bad_subject_file_becomes_section_error_not_crash(self, derivatives):
        from lacuna.viz.report.build import build_reports

        # Corrupt sub-01's voxel feature file — loading it must not abort
        # the whole report run; it must degrade to an error card for that
        # subject's section only, and every other page still gets written.
        bad_file = next((derivatives / "sub-01").rglob("*_statmap.nii.gz"))
        bad_file.write_bytes(b"not a real nifti file")

        result = build_reports(derivatives)
        reports = derivatives / "reports"
        assert (reports / "index.html").is_file()
        assert (reports / "sub-01_report.html").is_file()
        assert (reports / "sub-02_report.html").is_file()

        html = (reports / "sub-01_report.html").read_text()
        assert "degraded" in html  # error card present for the bad section
        assert any("sub-01" in w for w in result.warnings)

        # sub-02 (unaffected) must still render its niivue panel normally
        html2 = (reports / "sub-02_report.html").read_text()
        assert "data-nv-config" in html2

    def test_snm_disconnection_feature_uses_load_semantic(self, tmp_path):
        import nibabel as nib
        import numpy as np

        from lacuna.viz.report.build import build_reports

        root = tmp_path / "derivatives"
        anat = root / "sub-01" / "anat"
        anat.mkdir(parents=True)
        rng = np.random.default_rng(0)
        nib.save(
            nib.Nifti1Image(rng.random((5, 5, 5)).astype("float32"), AFFINE),
            anat / "sub-01_space-MNI152NLin6Asym_method-snm_desc-disconnectionpct_statmap.nii.gz",
        )

        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        assert '"colormap": "redyell"' in html  # load semantic, not stat

    def test_fnm_pvalue_map_uses_pvalue_semantic(self, tmp_path):
        # FNM writes p-map descs "pmap"/"pfdrmap"/"pfdrthresholdmap"; they
        # must get the sequential pvalue colormap, not the diverging stat
        # (red/blue) one.
        import nibabel as nib
        import numpy as np

        from lacuna.viz.report.build import build_reports

        root = tmp_path / "derivatives"
        anat = root / "sub-01" / "anat"
        anat.mkdir(parents=True)
        rng = np.random.default_rng(0)
        nib.save(
            nib.Nifti1Image(rng.random((5, 5, 5)).astype("float32"), AFFINE),
            anat / "sub-01_space-MNI152NLin6Asym_method-fnm_desc-pfdrmap_statmap.nii.gz",
        )

        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        assert '"colormap": "magma"' in html  # pvalue semantic, not blue2red
        assert '"colormap": "blue2red"' not in html

    def test_voxel_semantic_heuristic(self):
        from lacuna.viz.report.build import _voxel_semantic

        assert _voxel_semantic("tmap") == "stat"
        assert _voxel_semantic("disconnectionpct") == "load"
        # pvalue tokens win even over load keywords
        for desc in ("pmap", "pfdrmap", "pfdrthresholdmap", "1mpvalue", "pvaluepct"):
            assert _voxel_semantic(desc) == "pvalue", desc

    def test_parcel_section_is_table_only(self, derivatives):
        # The report no longer attempts the yabplot parcel surface (and so
        # never emits its degradation card); the table alone is the section.
        from lacuna.viz.report.build import build_reports

        result = build_reports(derivatives)
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        assert "parcel-table" in html
        assert "_surface.png" not in html
        assert not any("surface" in w for w in result.warnings)

    def test_parcel_table_truncated_with_tsv_link(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        from .conftest import write_parcelstats

        root = tmp_path / "derivatives"
        regions = [f"region{i:02d}" for i in range(20)]
        write_parcelstats(
            root / "sub-01" / "anat" / "sub-01_atlas-testatlas_method-fd_parcelstats.tsv",
            regions=regions,
        )
        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        assert html.count("<tr><td>region") == 15  # top 15 rows only
        assert "showing top 15 of 20 regions" in html
        assert "parcelstats.tsv" in html  # relative href to the source TSV
        import re

        match = re.search(r'href="([^"]*parcelstats\.tsv)"', html)
        assert match is not None
        assert (root / "reports" / match.group(1)).resolve().is_file()

    def test_parcel_table_truncation_note_has_no_link_in_bundle(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        from .conftest import write_parcelstats

        root = tmp_path / "derivatives"
        regions = [f"region{i:02d}" for i in range(20)]
        write_parcelstats(
            root / "sub-01" / "anat" / "sub-01_atlas-testatlas_method-fd_parcelstats.tsv",
            regions=regions,
        )
        build_reports(root, bundle=True)
        html = (root / "reports" / "sub-01_report.bundle.html").read_text()
        assert "showing top 15 of 20 regions" in html
        assert 'href="../sub-01' not in html  # self-contained: no file link

    def test_parcel_table_not_truncated_when_small(self, derivatives):
        # 3 regions <= 15: full table, no truncation note
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        assert "showing top" not in html

    def test_lesion_section_uses_binary_semantic(self, derivatives, monkeypatch):
        from lacuna.core.data_types import VoxelMap
        from lacuna.viz import registry as reg
        from lacuna.viz.report.build import build_reports

        seen = {}
        real = reg._REGISTRY[(VoxelMap, "slices")]

        def spy(container, style, **kwargs):
            if container.name == "lesion":
                seen["semantic"] = kwargs.get("semantic")
            return real(container, style, **kwargs)

        monkeypatch.setitem(reg._REGISTRY, (VoxelMap, "slices"), spy)
        build_reports(derivatives)
        assert seen["semantic"] == "binary"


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

    def test_nonfinite_value_renders_as_en_dash(self, derivatives):
        from lacuna.viz.report.build import build_reports

        scaffold = derivatives / "stats_fd"
        results = scaffold / "results"
        results.mkdir(parents=True)
        (scaffold / "provenance.json").write_text(
            json.dumps(
                {
                    "analysis": "fd",
                    "feature": "testatlas",
                    "kind": "parcel",
                    "tool": "vectorstats",
                    "subjects": ["sub-01", "sub-02"],
                    "options": {},
                    "command": "vectorstats ...",
                }
            )
        )
        import pandas as pd

        regions = ["regionA", "regionB"]
        pd.DataFrame(
            {
                "index": range(len(regions)),
                "region": regions,
                "Zstat_t1": [1.0, float("nan")],
                "fwe_pvalue_t1": [0.9, 0.5],
            }
        ).to_csv(results / "annotated.tsv", sep="\t", index=False)

        build_reports(derivatives)
        page = next((derivatives / "reports").glob("group_*_report.html"))
        html = page.read_text()
        assert "<td class='num'>–</td>" in html
        assert "<td class='num'>nan</td>" not in html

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
