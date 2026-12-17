"""Tests for report discovery and building.

Fixtures (``derivatives``, ``stats_scaffold``) come from
``tests/unit/viz/conftest.py`` and are available automatically.
"""

import json

import pytest

from .conftest import AFFINE, write_nifti, write_parcelstats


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

    def test_missing_lesion_mask_falls_back_to_bids_dir(self, tmp_path):
        """A subject with no mask copy in derivatives (e.g. a run made with
        --no-lesion-copy) gets one from the raw BIDS tree when --bids-dir
        is supplied."""
        from lacuna.viz.report.discovery import discover_report_inputs

        derivatives = tmp_path / "derivatives"
        anat = derivatives / "sub-01" / "anat"
        write_parcelstats(anat / "sub-01_atlas-testatlas_method-fd_parcelstats.tsv")
        # deliberately no *_mask.nii.gz here

        bids_dir = tmp_path / "bids"
        raw_mask = bids_dir / "sub-01" / "anat" / "sub-01_space-MNI152NLin6Asym_mask.nii.gz"
        write_nifti(raw_mask)

        inputs_no_fallback = discover_report_inputs(derivatives)
        assert inputs_no_fallback.subjects["sub-01"].lesion_mask is None

        inputs = discover_report_inputs(derivatives, bids_dir=bids_dir)
        assert inputs.subjects["sub-01"].lesion_mask == raw_mask

    def test_bids_dir_prefers_matching_label(self, tmp_path):
        """When the BIDS root has masks for more than one label, the one
        matching the subject's analysis-output label entity wins."""
        from lacuna.viz.report.discovery import discover_report_inputs

        derivatives = tmp_path / "derivatives"
        anat = derivatives / "sub-01" / "anat"
        write_nifti(
            anat / "sub-01_label-WMH_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz"
        )

        bids_dir = tmp_path / "bids"
        raw_anat = bids_dir / "sub-01" / "anat"
        wmh_mask = raw_anat / "sub-01_label-WMH_space-MNI152NLin6Asym_mask.nii.gz"
        other_mask = raw_anat / "sub-01_label-acuteinfarct_space-MNI152NLin6Asym_mask.nii.gz"
        write_nifti(other_mask, seed=1)
        write_nifti(wmh_mask, seed=2)

        inputs = discover_report_inputs(derivatives, bids_dir=bids_dir)
        assert inputs.subjects["sub-01"].lesion_mask == wmh_mask

    def test_bids_dir_ignored_when_derivatives_mask_present(self, derivatives, tmp_path):
        """A derivatives copy always wins over the --bids-dir fallback."""
        from lacuna.viz.report.discovery import discover_report_inputs

        bids_dir = tmp_path / "bids"
        write_nifti(bids_dir / "sub-01" / "anat" / "sub-01_mask.nii.gz")

        inputs = discover_report_inputs(derivatives, bids_dir=bids_dir)
        assert inputs.subjects["sub-01"].lesion_mask.parent == derivatives / "sub-01" / "anat"


class TestBidsDirLesionAsset:
    """A --bids-dir lesion mask lives outside the report root, so
    `lacuna view` (rooted at the derivatives dir) can't serve it directly.
    Reference-mode builds must copy it into reports/assets/<subject>/ and
    point the niivue panel there; bundle mode embeds bytes directly and
    needs no copy."""

    def _tree(self, tmp_path):
        derivatives = tmp_path / "derivatives"
        anat = derivatives / "sub-01" / "anat"
        write_parcelstats(anat / "sub-01_atlas-testatlas_method-fd_parcelstats.tsv")
        # no lesion mask copy in derivatives

        bids_dir = tmp_path / "bids"
        raw_mask = bids_dir / "sub-01" / "anat" / "sub-01_space-MNI152NLin6Asym_mask.nii.gz"
        write_nifti(raw_mask)
        return derivatives, bids_dir, raw_mask

    def test_niivue_url_is_assets_relative_and_exists(self, tmp_path):
        import re

        from lacuna.viz.report.build import build_reports

        derivatives, bids_dir, _raw_mask = self._tree(tmp_path)

        build_reports(derivatives, bids_dir=bids_dir)

        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        urls = re.findall(r'"url": "([^"]+)"', html)
        lesion_urls = [u for u in urls if "lesion" in u]
        assert lesion_urls, "no lesion niivue volume found in the page"
        for url in lesion_urls:
            assert url.startswith("assets/sub-01/"), url
            assert ".." not in url, url
            assert (derivatives / "reports" / url).resolve().is_file()
        # the copy landed exactly where the fix specifies
        copied = derivatives / "reports" / "assets" / "sub-01" / "lesion_mask.nii.gz"
        assert copied.is_file()

    def test_bundle_mode_needs_no_copy(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        derivatives, bids_dir, _raw_mask = self._tree(tmp_path)

        build_reports(derivatives, bids_dir=bids_dir, bundle=True)

        # bundle mode embeds bytes as data URIs — no reports/assets/ dir at all
        assert not (derivatives / "reports" / "assets").exists()
        html = (derivatives / "reports" / "sub-01_report.bundle.html").read_text()
        assert "<h2>Lesion</h2>" in html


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
        assert '"colormap": "red"' in html  # load semantic (Reds family), not stat

    @staticmethod
    def _pvalue_tree(tmp_path):
        import nibabel as nib
        import numpy as np

        root = tmp_path / "derivatives"
        anat = root / "sub-01" / "anat"
        anat.mkdir(parents=True)
        p = np.full((5, 5, 5), 0.5, dtype="float32")
        p[1, 1, 1] = 0.01  # significant
        p[2, 2, 2] = 0.04  # significant
        p[0, 0, 0] = 0.0  # out-of-brain: stays 0, not "1 - 0"
        nib.save(
            nib.Nifti1Image(p, AFFINE),
            anat / "sub-01_space-MNI152NLin6Asym_method-fnm_desc-pfdrmap_statmap.nii.gz",
        )
        return root

    def test_subject_pvalue_map_derives_significance_volume(self, tmp_path):
        # Raw p-maps are unreadable (significant = near-0 = dark; the
        # non-significant mass paints a veil). The builder derives
        # sig = 1-p where 0 < p <= 0.05, else 0, and BOTH views render
        # the derived volume.
        import nibabel as nib
        import numpy as np

        from lacuna.viz.report.build import build_reports

        root = self._pvalue_tree(tmp_path)
        build_reports(root)

        sig_file = root / "reports" / "assets" / "sub-01" / "pfdrmap_sig.nii.gz"
        assert sig_file.is_file()
        sig = np.asarray(nib.load(sig_file).dataobj)
        assert sig[1, 1, 1] == pytest.approx(0.99)
        assert sig[2, 2, 2] == pytest.approx(0.96)
        assert sig[0, 0, 0] == 0.0  # p == 0 excluded
        assert sig[3, 3, 3] == 0.0  # non-significant zeroed

        html = (root / "reports" / "sub-01_report.html").read_text()
        configs = _panel_configs(html)
        assert configs
        overlay = configs[0]["volumes"][-1]
        # the niivue panel points at the DERIVED volume, forward magma,
        # ramp spanning the significant range only
        assert overlay["url"].endswith("pfdrmap_sig.nii.gz")
        assert overlay["colormap"] == "magma"
        assert overlay["cal_min"] == pytest.approx(0.95)
        assert overlay["cal_max"] == pytest.approx(1.0)
        # never the old reversed-magma custom map or the diverging stat map
        assert "lacuna_magma_r" not in html
        assert '"colormap": "blue2red"' not in html
        # the caption states the semantics
        assert "significance (1−p), thresholded at p ≤ 0.05" in html

    def test_subject_pvalue_map_bundle_embeds_derived_volume(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        root = self._pvalue_tree(tmp_path)
        build_reports(root, bundle=True)
        html = (root / "reports" / "sub-01_report.bundle.html").read_text()
        configs = _panel_configs(html)
        assert configs
        overlay = configs[0]["volumes"][-1]
        assert overlay["url"].startswith("data:application/octet-stream;base64,")
        assert overlay["colormap"] == "magma"
        assert overlay["cal_min"] == pytest.approx(0.95)
        # no derived files leak next to the self-contained page
        assert not (root / "reports" / "assets" / "sub-01").exists()

    def test_voxel_semantic_heuristic(self):
        from lacuna.viz.report.build import _voxel_semantic

        assert _voxel_semantic("tmap") == "stat"
        assert _voxel_semantic("disconnectionpct") == "load"
        # pvalue tokens win even over load keywords
        for desc in ("pmap", "pfdrmap", "pfdrthresholdmap", "1mpvalue", "pvaluepct"):
            assert _voxel_semantic(desc) == "pvalue", desc

    def test_parcel_section_is_table_only(self, derivatives):
        # The parcel section is the table alone — no surface figure, no
        # degradation card.
        from lacuna.viz.report.build import build_reports

        result = build_reports(derivatives)
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        assert "parcel-table" in html
        assert "_surface.png" not in html
        assert not any("surface" in w for w in result.warnings)

    def test_parcel_table_folded_full_with_tsv_link(self, tmp_path):
        # ROI tables fold into a collapsed <details>: the summary carries
        # the token + region count, the body is the FULL table (no top-N
        # truncation — the fold is the compactness) plus the TSV link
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
        assert '<details class="roi-fold">' in html
        assert "<details open" not in html  # collapsed by default
        assert "<summary>testatlas — 20 elements</summary>" in html
        assert html.count("<tr><td>region") == 20  # ALL rows, no truncation
        assert "showing top" not in html
        assert 'class="parcel-table-wrap"' in html  # scroll container
        import re

        match = re.search(r'href="([^"]*parcelstats\.tsv)"', html)
        assert match is not None  # TSV link in reference mode
        assert (root / "reports" / match.group(1)).resolve().is_file()

    def test_parcel_fold_has_no_tsv_link_in_bundle(self, tmp_path):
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
        assert "<summary>testatlas — 20 elements</summary>" in html
        assert html.count("<tr><td>region") == 20
        assert 'href="../sub-01' not in html  # self-contained: no file link

    def test_lesion_section_uses_lesion_semantic(self, derivatives, monkeypatch):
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
        assert seen["semantic"] == "lesion"

    def test_lesion_section_also_renders_fixed_standard_levels(self, derivatives, monkeypatch):
        """Two mosaics, not one: the default lets nilearn cut on this
        subject's lesion, the second cuts at the same seven levels for
        everybody so pages can be compared side by side."""
        from lacuna.core.data_types import VoxelMap
        from lacuna.viz import registry as reg
        from lacuna.viz.report.build import STANDARD_Z_CUTS, build_reports

        cuts = []
        real = reg._REGISTRY[(VoxelMap, "slices")]

        def spy(container, style, **kwargs):
            if container.name == "lesion":
                cuts.append(kwargs.get("cut_coords"))
            return real(container, style, **kwargs)

        monkeypatch.setitem(reg._REGISTRY, (VoxelMap, "slices"), spy)
        build_reports(derivatives)

        # one lesion-driven mosaic (no explicit cuts) + one fixed, per subject
        assert cuts.count(None) == 2
        assert cuts.count(STANDARD_Z_CUTS) == 2
        images = sorted(p.name for p in (derivatives / "reports").rglob("sub-01/lesion*.png"))
        assert images == ["lesion.png", "lesion_standard.png"]

    def test_standard_levels_span_the_brain_and_include_ac_pc(self):
        from lacuna.viz.report.build import STANDARD_Z_CUTS

        assert len(STANDARD_Z_CUTS) == 7
        assert STANDARD_Z_CUTS == sorted(STANDARD_Z_CUTS)
        # brainstem/cerebellum at the bottom, high convexity at the top,
        # and a cut ON the AC-PC plane rather than straddling it
        assert STANDARD_Z_CUTS[0] == -60
        assert STANDARD_Z_CUTS[-1] == 60
        assert 0 in STANDARD_Z_CUTS

    def test_the_two_views_sit_behind_one_toggle(self, derivatives):
        """Lesion-centred shows by default; the fixed view is one click
        away and carries `hidden` until then."""
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        assert 'class="slice-toggle"' in html
        assert 'data-view="lesion"' in html
        assert 'data-view="standard"' in html
        # the default view is visible, the standard one hidden
        assert 'data-view="lesion" hidden' not in html
        assert 'data-view="standard" hidden' in html
        # the button row is revealed by report.js, so it degrades to the
        # default figure alone without JS
        assert '<div class="slice-toggle-controls" hidden>' in html
        css = (derivatives / "reports" / "assets" / "report.css").read_text()
        assert ".slice-toggle img[hidden]" in css

    def test_lesion_niivue_panel_uses_red_overlay(self, derivatives):
        # the lesion section carries an interactive panel too; its overlay
        # uses niivue's "red" colormap at reduced opacity (light-red effect)
        import re

        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        lesion_at = html.index("<h2>Lesion</h2>")
        next_h2 = html.index("<h2>", lesion_at + 1)
        lesion_block = html[lesion_at:next_h2]
        match = re.search(r"data-nv-config='([^']*)'", lesion_block)
        assert match is not None, "lesion section has no niivue panel"
        import html as html_mod

        config = json.loads(html_mod.unescape(match.group(1)))
        overlay = config["volumes"][-1]
        assert overlay["colormap"] == "red"
        assert overlay["opacity"] == 0.6


class TestSectionOrdering:
    def test_lesion_first_then_canonical_analysis_order(self, derivatives):
        # first hierarchy: lesion section, then analyses in canonical
        # fd -> fnm -> snm -> afnm order (NOT discovery order)
        import re

        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        lesion_at = html.index("<h2>Lesion</h2>")
        fd_at = html.index("<h2>fd</h2>")
        fnm_at = html.index("<h2>fnm</h2>")
        assert lesion_at < fd_at < fnm_at
        # invariant: whenever a lesion mask exists, the lesion section is
        # the FIRST section on the page — before every analysis group
        headings = re.findall(r"<h2>([^<]+)</h2>", html)
        assert headings[0] == "Lesion"

    def test_volume_before_tabular_within_analysis(self, tmp_path):
        # second hierarchy: within one analysis, voxel-map (volume)
        # sections come before parcel-table (tabular) sections
        from lacuna.viz.report.build import build_reports

        from .conftest import write_nifti, write_parcelstats

        root = tmp_path / "derivatives"
        anat = root / "sub-01" / "anat"
        write_nifti(anat / "sub-01_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz")
        write_parcelstats(anat / "sub-01_atlas-testatlas_method-fnm_parcelstats.tsv")

        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        fnm_at = html.index("<h2>fnm</h2>")
        block = html[fnm_at:]
        assert "data-nv-config" in block and "parcel-table" in block
        assert block.index("data-nv-config") < block.index("parcel-table")

    def test_unknown_analyses_appended_alphabetically(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        from .conftest import write_nifti

        root = tmp_path / "derivatives"
        anat = root / "sub-01" / "anat"
        for method in ("zzz", "aaa", "fnm"):
            write_nifti(
                anat / f"sub-01_space-MNI152NLin6Asym_method-{method}_desc-tmap_statmap.nii.gz"
            )

        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        fnm_at = html.index("<h2>fnm</h2>")
        aaa_at = html.index("<h2>aaa</h2>")
        zzz_at = html.index("<h2>zzz</h2>")
        assert fnm_at < aaa_at < zzz_at

    def test_feature_headings_are_h3_under_analysis_h2(self, derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        assert "<h3>tmap</h3>" in html
        assert "<h3>testatlas</h3>" in html


def _panel_configs(page_html):
    import html as html_mod
    import re

    return [
        json.loads(html_mod.unescape(m)) for m in re.findall(r"data-nv-config='([^']*)'", page_html)
    ]


class TestMniUnderlay:
    def test_reference_mode_first_volume_is_template(self, derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        reports = derivatives / "reports"
        assert (reports / "assets" / "mni_t1_brain.nii.gz").is_file()
        configs = _panel_configs((reports / "sub-01_report.html").read_text())
        assert configs, "no niivue panels found"
        for config in configs:
            base = config["volumes"][0]
            assert base["url"].endswith("mni_t1_brain.nii.gz")
            assert base["colormap"] == "gray"
            assert base["opacity"] == 1.0
            assert "cal_min" not in base  # no cal clipping on anatomy
            assert len(config["volumes"]) == 2  # template + overlay

    def test_bundle_mode_embeds_template(self, derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives, bundle=True)
        page = derivatives / "reports" / "sub-01_report.bundle.html"
        configs = _panel_configs(page.read_text())
        assert configs
        for config in configs:
            base = config["volumes"][0]
            assert base["url"].startswith("data:application/octet-stream;base64,")
            assert base["name"].endswith(".nii.gz")

    def test_stale_skull_template_asset_replaced(self, derivatives):
        # trees built before the skull-strip fix carry an unmasked
        # assets/mni_t1.nii.gz forever (the copy used to be skipped when
        # the file existed). New builds must reference the NEW asset name,
        # refresh its content unconditionally, and clear the stale file
        # on --overwrite.
        import nibabel as nib
        import numpy as np

        from lacuna.viz.report.build import build_reports

        assets = derivatives / "reports" / "assets"
        assets.mkdir(parents=True)
        stale = assets / "mni_t1.nii.gz"
        stale.write_bytes(b"old skull-on template")
        # a stale copy under the NEW name must also be refreshed
        outdated_new = assets / "mni_t1_brain.nii.gz"
        outdated_new.write_bytes(b"outdated copy")

        build_reports(derivatives, overwrite=True)

        configs = _panel_configs((derivatives / "reports" / "sub-01_report.html").read_text())
        assert configs
        for config in configs:
            assert config["volumes"][0]["url"].endswith("mni_t1_brain.nii.gz")
        img = nib.load(outdated_new)  # refreshed: real masked template now
        data = np.asarray(img.dataobj)
        assert data[0, 0, 0] == 0.0  # corner voxel outside the head
        assert (data != 0).mean() < 0.3  # brain-only, not skull-on
        assert not stale.exists()  # leftover skull template removed

    def test_missing_template_degrades_with_note(self, derivatives, monkeypatch):
        from lacuna.viz.report import build as build_mod

        monkeypatch.setattr(build_mod, "_mni_t1_source", lambda: None)
        result = build_mod.build_reports(derivatives)
        configs = _panel_configs((derivatives / "reports" / "sub-01_report.html").read_text())
        assert configs
        for config in configs:
            assert len(config["volumes"]) == 1  # overlay only, no underlay
        assert any("template" in w.lower() for w in result.warnings)

    def test_template_source_is_masked_nilearn_cache_not_templateflow(self, monkeypatch, tmp_path):
        # lacuna deliberately does not read a TemplateFlow cache (that
        # made the underlay machine-dependent): the single source is
        # nilearn's wheel-bundled MNI152, skull-stripped with nilearn's
        # matching brain mask (the raw template includes the skull, which
        # niivue renders as-is) and cached under
        # <cache>/lacuna/viz/mni152_t1_2mm_brain.nii.gz
        import nibabel as nib
        import numpy as np

        from lacuna.viz.report import build as build_mod

        build_mod._mni_t1_source.cache_clear()
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        # a populated TemplateFlow cache must be IGNORED
        tf = tmp_path / "templateflow" / "tpl-MNI152NLin6Asym"
        tf.mkdir(parents=True)
        (tf / "tpl-MNI152NLin6Asym_res-02_T1w.nii.gz").write_bytes(b"not the template")
        try:
            source = build_mod._mni_t1_source()
            assert source == tmp_path / "lacuna" / "viz" / "mni152_t1_2mm_brain.nii.gz"
            assert source.is_file() and source.stat().st_size > 10_000

            img = nib.load(source)
            data = np.asarray(img.dataobj)
            assert img.get_data_dtype() == np.float32
            assert data[0, 0, 0] == 0.0  # corner voxel: outside the head
            # skull-stripped: nothing survives outside nilearn's brain mask
            from nilearn.datasets import load_mni152_brain_mask

            mask = np.asarray(load_mni152_brain_mask(resolution=2).dataobj) > 0
            assert not np.any(data[~mask])
            # the raw (skull-on) template is ~46% nonzero; the brain-only
            # volume is ~21% — a masked file must stay well below the raw
            assert (data != 0).mean() < 0.3
        finally:
            build_mod._mni_t1_source.cache_clear()

    def test_slices_receive_the_same_template_as_bg_img(self, derivatives, monkeypatch):
        # one brain everywhere: the SAME file that becomes the niivue
        # underlay is passed explicitly as bg_img to every slices render
        from pathlib import Path

        from lacuna.core.data_types import VoxelMap
        from lacuna.viz import registry as reg
        from lacuna.viz.report import build as build_mod

        template = derivatives / "fake_template.nii.gz"
        template.write_bytes(b"template bytes")
        monkeypatch.setattr(build_mod, "_mni_t1_source", lambda: template)

        seen = []

        def spy(container, style, *, output_path, **kwargs):
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"png")
            seen.append(kwargs.get("bg_img"))
            return out

        monkeypatch.setitem(reg._REGISTRY, (VoxelMap, "slices"), spy)
        build_mod.build_reports(derivatives)
        assert seen
        assert all(bg == template for bg in seen)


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
                "element": regions,
                "Zstat_t1": [1.0, float("nan")],
                "fwe_pvalue_t1": [0.9, 0.5],
            }
        ).to_csv(results / "annotated.tsv", sep="\t", index=False)

        build_reports(derivatives)
        page = next((derivatives / "reports").glob("group_*_report.html"))
        html = page.read_text()
        assert "<td class='num'>–</td>" in html
        assert "<td class='num'>nan</td>" not in html

    @staticmethod
    def _voxel_scaffold(derivatives):
        import nibabel as nib
        import numpy as np

        from .conftest import write_scaffold_model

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
        write_scaffold_model(scaffold)
        rng = np.random.default_rng(1)
        for name in ["Zstat_t1.nii.gz", "fwe_1mpvalue_t1.nii.gz"]:
            nib.save(
                nib.Nifti1Image(rng.random((5, 5, 5)).astype("float32"), AFFINE),
                results / name,
            )
        return scaffold

    def test_mrclusterstats_group_page(self, derivatives):
        from lacuna.viz.report.build import build_reports

        self._voxel_scaffold(derivatives)
        build_reports(derivatives)
        page = next((derivatives / "reports").glob("group_*fnm*_report.html"))
        html = page.read_text()
        assert "Zstat_t1" in html
        # the FWE 1-p map is a significance view: labeled with its
        # display threshold, forward magma, niivue ramp on [0.95, 1]
        assert "FWE 1−p ≥ 0.95" in html
        configs = _panel_configs(html)
        overlays = {c["volumes"][-1]["name"]: c["volumes"][-1] for c in configs}
        fwe = overlays["fwe_1mpvalue_t1.nii.gz"]
        assert fwe["colormap"] == "magma"
        assert fwe["cal_min"] == pytest.approx(0.95)
        assert fwe["cal_max"] == pytest.approx(1.0)
        # non-1mp maps keep their semantic colormap and epsilon floor
        zstat = overlays["Zstat_t1.nii.gz"]
        assert zstat["colormap"] != "magma"
        assert zstat["cal_min"] == pytest.approx(1e-6)

    def test_group_map_semantic_classifier(self):
        from lacuna.viz.report.build import _group_map_semantic

        assert _group_map_semantic("fwe_1mpvalue_t1.nii.gz") == "fwe1mp"
        assert _group_map_semantic("uncorrected_pvalue_t1.nii.gz") == "pvalue"
        for name in (
            "std_dev_t1.nii.gz",
            "tfce_t1.nii.gz",
            "abs_effect_t1.nii.gz",
            "null_contributions_t1.nii.gz",
        ):
            assert _group_map_semantic(name) == "load", name
        for name in (
            "beta_t1.nii.gz",
            "std_effect_t1.nii.gz",
            "Zstat_t1.nii.gz",
            "tvalue_t1.nii.gz",
            "anything_else.nii.gz",
        ):
            assert _group_map_semantic(name) == "stat", name

    def test_group_maps_classified_per_file(self, derivatives, monkeypatch):
        # every mrclusterstats output gets its OWN display class from its
        # filename — std_dev/tfce must not inherit the diverging stat
        # colors from the provenance feature token. MRtrix stores
        # uncorrected_pvalue as 1-p (verified empirically against 3.0.3,
        # same convention as fwe_1mpvalue) — so it is displayed RAW with
        # the same magma/0.95 treatment as the FWE map, never run through
        # the raw-p significance derivation (which would find nothing).
        import nibabel as nib
        import numpy as np

        from .conftest import write_scaffold_model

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
        write_scaffold_model(scaffold)
        rng = np.random.default_rng(2)
        for name in ["std_dev_t1.nii.gz", "tfce_t1.nii.gz", "Zstat_t1.nii.gz"]:
            nib.save(
                nib.Nifti1Image(rng.random((5, 5, 5)).astype("float32"), AFFINE),
                results / name,
            )
        # 1-p values, as MRtrix writes them: mostly non-significant
        # (1-p ~ 0.4), one significant voxel at 0.98
        omp = np.full((5, 5, 5), 0.4, dtype="float32")
        omp[1, 1, 1] = 0.98
        nib.save(nib.Nifti1Image(omp, AFFINE), results / "uncorrected_pvalue_t1.nii.gz")

        # spy on the slices renderer to capture semantic + threshold per
        # map — slices and niivue must derive from ONE classification
        from pathlib import Path

        from lacuna.core.data_types import VoxelMap
        from lacuna.viz import registry as reg

        slice_calls = {}
        real = reg._REGISTRY[(VoxelMap, "slices")]

        def spy(container, style, *, output_path, semantic="stat", **kwargs):
            slice_calls[Path(output_path).stem] = {
                "semantic": semantic,
                "threshold": kwargs.get("threshold"),
            }
            return real(container, style, output_path=output_path, semantic=semantic, **kwargs)

        monkeypatch.setitem(reg._REGISTRY, (VoxelMap, "slices"), spy)
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)

        page = next((derivatives / "reports").glob("group_*fnm*_report.html"))
        html = page.read_text()
        overlays = {c["volumes"][-1]["name"]: c["volumes"][-1] for c in _panel_configs(html)}

        # sequential load colors for spread/enhancement maps
        for stem in ("std_dev_t1", "tfce_t1"):
            assert overlays[f"{stem}.nii.gz"]["colormap"] == "red", stem
            assert "colormapNegative" not in overlays[f"{stem}.nii.gz"], stem
            assert slice_calls[stem]["semantic"] == "load", stem

        # signed stat keeps the diverging pair
        zstat = overlays["Zstat_t1.nii.gz"]
        assert zstat["colormap"] == "redyell"
        assert zstat["colormapNegative"] == "blue2cyan"
        assert slice_calls["Zstat_t1"]["semantic"] == "stat"

        # uncorrected p-map is ALREADY 1-p: displayed raw, identical
        # treatment to the FWE map (magma, thresholded at 0.95), with an
        # "uncorrected" caption — and NO derived _sig volume anywhere
        omp_overlay = overlays["uncorrected_pvalue_t1.nii.gz"]
        assert omp_overlay["colormap"] == "magma"
        assert omp_overlay["url"].endswith("uncorrected_pvalue_t1.nii.gz")
        assert omp_overlay["cal_min"] == pytest.approx(0.95)
        assert omp_overlay["cal_max"] == pytest.approx(1.0)
        assert slice_calls["uncorrected_pvalue_t1"]["semantic"] == "pvalue"
        assert slice_calls["uncorrected_pvalue_t1"]["threshold"] == pytest.approx(0.95)
        assert "uncorrected 1−p ≥ 0.95" in html
        assert "_sig.nii.gz" not in html
        assert not list((derivatives / "reports" / "assets").rglob("*_sig.nii.gz"))

    def test_group_map_sort_key(self):
        from lacuna.viz.report.build import _group_map_sort_key

        shuffled = [
            "Zstat_t1.nii.gz",
            "uncorrected_pvalue_t1.nii.gz",
            "tvalue_t2.nii.gz",
            "beta1.nii.gz",
            "std_dev_t1.nii.gz",
            "fwe_1mpvalue_t2.nii.gz",
            "abs_effect_t1.nii.gz",
            "tvalue_t1.nii.gz",
            "fwe_1mpvalue_t1.nii.gz",
            "beta0.nii.gz",
            "tfce.nii.gz",
            "tvalue.nii.gz",
        ]
        assert sorted(shuffled, key=_group_map_sort_key) == [
            "beta0.nii.gz",
            "beta1.nii.gz",
            "tvalue.nii.gz",  # suffixless before _t1
            "tvalue_t1.nii.gz",
            "tvalue_t2.nii.gz",
            "fwe_1mpvalue_t1.nii.gz",  # corrected before uncorrected
            "fwe_1mpvalue_t2.nii.gz",
            "uncorrected_pvalue_t1.nii.gz",
            "abs_effect_t1.nii.gz",  # the rest alphabetically
            "std_dev_t1.nii.gz",
            "tfce.nii.gz",
            "Zstat_t1.nii.gz",
        ]

    def test_group_map_sections_in_canonical_order(self, derivatives, monkeypatch):
        # glob order (alphabetical) buries the model coefficients and
        # shows Zstat before the p-maps; the page must order sections
        # beta -> tvalue -> corrected -> uncorrected -> rest
        import nibabel as nib
        import numpy as np

        from .conftest import write_scaffold_model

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
        write_scaffold_model(scaffold)
        rng = np.random.default_rng(3)
        stems = [
            "Zstat_t1",
            "abs_effect_t1",
            "beta0",
            "beta1",
            "fwe_1mpvalue_t1",
            "std_dev_t1",
            "tfce_t1",
            "tvalue_t1",
            "uncorrected_pvalue_t1",
        ]
        for stem in stems:
            nib.save(
                nib.Nifti1Image(rng.random((5, 5, 5)).astype("float32"), AFFINE),
                results / f"{stem}.nii.gz",
            )

        # stub the slices renderer: ordering is a page-structure concern,
        # real mosaics for 9 maps would only slow the test down
        from pathlib import Path

        from lacuna.core.data_types import VoxelMap
        from lacuna.viz import registry as reg

        def stub(container, style, *, output_path, **kwargs):
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"png")
            return out

        monkeypatch.setitem(reg._REGISTRY, (VoxelMap, "slices"), stub)
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        html = next((derivatives / "reports").glob("group_*fnm*_report.html")).read_text()
        expected = [
            "beta0",
            "beta1",
            "tvalue_t1",
            "fwe_1mpvalue_t1",
            "uncorrected_pvalue_t1",
            "abs_effect_t1",
            "std_dev_t1",
            "tfce_t1",
            "Zstat_t1",
        ]
        positions = [html.index(f"<h2>{stem}") for stem in expected]
        assert positions == sorted(positions), expected

    def test_group_provenance_summarizes_subjects(self, derivatives, stats_scaffold):
        # the provenance block shows a count, never the subject list or
        # per-subject source file paths
        import re

        from lacuna.viz.report.build import build_reports

        prov = json.loads((stats_scaffold / "provenance.json").read_text())
        prov["source_files"] = {
            "sub-01": "/abs/path/sub-01_parcelstats.tsv",
            "sub-02": "/abs/path/sub-02_parcelstats.tsv",
        }
        (stats_scaffold / "provenance.json").write_text(json.dumps(prov))

        build_reports(derivatives)
        html = next((derivatives / "reports").glob("group_*_report.html")).read_text()
        assert re.search(r"n = 2 subjects", html)
        assert "source_files" not in html
        assert "/abs/path" not in html
        # no listing of individual subject ids in the provenance block
        assert "[&#34;sub-01&#34;" not in html and '["sub-01"' not in html

    def test_group_contrast_table_uses_design_covariate_names(
        self, derivatives, stats_scaffold, tmp_path
    ):
        import numpy as np
        import pandas as pd

        from lacuna.viz.report.build import build_reports

        design = tmp_path / "design.tsv"
        pd.DataFrame(
            {"participant_id": ["sub-01", "sub-02"], "age": [60, 70], "intercept": [1, 1]}
        ).to_csv(design, sep="\t", index=False)
        prov = json.loads((stats_scaffold / "provenance.json").read_text())
        prov["design_file"] = str(design)
        (stats_scaffold / "provenance.json").write_text(json.dumps(prov))
        np.savetxt(stats_scaffold / "contrasts.txt", np.array([[1.0, 0.0], [-1.0, 0.0]]))

        build_reports(derivatives)
        html = next((derivatives / "reports").glob("group_*_report.html")).read_text()
        assert "contrast-table" in html
        assert "<th>age</th>" in html and "<th>intercept</th>" in html
        assert html.count("<tr><td>t") == 2  # one row per contrast

    def test_group_contrast_table_falls_back_to_generic_names(self, derivatives, stats_scaffold):
        # design_file missing (or width mismatch) -> c1..cN headers
        from lacuna.viz.report.build import build_reports

        prov = json.loads((stats_scaffold / "provenance.json").read_text())
        prov["design_file"] = "/nonexistent/design.tsv"
        (stats_scaffold / "provenance.json").write_text(json.dumps(prov))

        build_reports(derivatives)
        html = next((derivatives / "reports").glob("group_*_report.html")).read_text()
        assert "<th>c1</th>" in html and "<th>c2</th>" in html

    def test_group_design_matrix_details(self, derivatives, stats_scaffold):
        # the full design matrix renders as a heatmap PNG folded into a
        # collapsed <details> whose summary states the n × k shape
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)
        reports = derivatives / "reports"
        html = next(reports.glob("group_*_report.html")).read_text()
        assert '<details class="design-fold">' in html
        assert "<summary>design matrix — 2 × 2</summary>" in html
        assert "<details open" not in html
        png = reports / "assets" / f"group_{stats_scaffold.name}" / "design_matrix.png"
        assert png.is_file() and png.stat().st_size > 500

    def test_group_design_matrix_bundle_uses_data_uri(self, derivatives, stats_scaffold):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives, bundle=True)
        html = next((derivatives / "reports").glob("group_*_report.bundle.html")).read_text()
        assert "design matrix — 2 × 2" in html
        assert "data:image/png;base64," in html

    def test_group_missing_model_files_degrade_to_error_cards(self, derivatives, stats_scaffold):
        # a scaffold without contrasts.txt/design_matrix.txt (hand-built,
        # partially deleted) must not crash the report
        from lacuna.viz.report.build import build_reports

        (stats_scaffold / "contrasts.txt").unlink()
        (stats_scaffold / "design_matrix.txt").unlink()
        result = build_reports(derivatives)
        html = next((derivatives / "reports").glob("group_*_report.html")).read_text()
        assert html.count('class="degraded"') >= 2
        assert any("contrasts.txt" in w for w in result.warnings)
        assert any("design_matrix.txt" in w for w in result.warnings)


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


def _snm_matrix_tree(tmp_path, atlas="testatlas", regions=None):
    """Derivatives tree with the real SNM connectivity-matrix naming."""
    from .conftest import write_connmatrix, write_nifti, write_parcelstats

    root = tmp_path / "derivatives"
    anat = root / "sub-01" / "anat"
    write_nifti(anat / "sub-01_space-MNI152NLin6Asym_method-snm_desc-disconnectionpct.nii.gz")
    write_parcelstats(
        anat / f"sub-01_label-lesion_method-snm_atlas-{atlas}_desc-disconnectionpct_parcelstats.tsv"
    )
    write_connmatrix(
        anat / f"sub-01_label-lesion_method-snm_atlas-{atlas}_desc-disconnectionpct_connmatrix.tsv",
        regions=regions,
    )
    return root


class TestConnectivityMatrixDiscovery:
    def test_finds_connmatrix_tsvs(self, tmp_path):
        from lacuna.viz.report.discovery import discover_report_inputs

        root = _snm_matrix_tree(tmp_path)
        inputs = discover_report_inputs(root)
        matrices = inputs.subjects["sub-01"].connectivity_matrices
        assert len(matrices) == 1
        info = matrices[0]
        assert info.analysis == "snm"
        assert info.atlas == "testatlas"
        assert info.desc == "disconnectionpct"
        assert info.path.name.endswith("_connmatrix.tsv")

    def test_connmatrix_tsvs_are_not_parcel_features(self, tmp_path):
        # a *_connmatrix.tsv must never be mistaken for a parcelstats table
        from lacuna.viz.report.discovery import discover_report_inputs

        root = _snm_matrix_tree(tmp_path)
        inputs = discover_report_inputs(root)
        for feature in inputs.subjects["sub-01"].features:
            for path, _entities in feature.files.get("sub-01", []):
                assert not path.name.endswith("_connmatrix.tsv")


class TestConnectivityMatrixSections:
    def test_loader_reads_matrix_and_sidecar_labels(self, tmp_path):
        from lacuna.viz.report.build import _load_connectivity_matrix

        from .conftest import write_connmatrix

        path = write_connmatrix(tmp_path / "m_connmatrix.tsv", regions=["r1", "r2", "r3"])
        container = _load_connectivity_matrix(path, "disconnectionpct")
        assert container.matrix.shape == (3, 3)
        assert container.region_labels == ["r1", "r2", "r3"]

    def test_loader_survives_missing_sidecar(self, tmp_path):
        from lacuna.viz.report.build import _load_connectivity_matrix

        from .conftest import write_connmatrix

        path = write_connmatrix(
            tmp_path / "m_connmatrix.tsv", regions=["r1", "r2", "r3"], sidecar=False
        )
        container = _load_connectivity_matrix(path, "disconnectionpct")
        assert container.matrix.shape == (3, 3)
        assert container.region_labels == ["r1", "r2", "r3"]  # header row fallback

    def test_heatmap_section_in_owning_analysis_group(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        root = _snm_matrix_tree(tmp_path)
        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        snm_at = html.index("<h2>snm</h2>")
        block = html[snm_at:]
        assert "disconnectionpct (testatlas)" in block
        assert (root / "reports" / "assets" / "sub-01").glob("*heatmap*.png")
        heatmap_pngs = list((root / "reports" / "assets" / "sub-01").glob("*heatmap*.png"))
        assert len(heatmap_pngs) == 1

    def test_matrix_section_after_volumes_before_parcel_tables(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        root = _snm_matrix_tree(tmp_path)
        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        block = html[html.index("<h2>snm</h2>") :]
        volume_at = block.index("data-nv-config")
        matrix_at = block.index("disconnectionpct (testatlas)")
        table_at = block.index("parcel-table")
        assert volume_at < matrix_at < table_at

    def test_matrix_section_is_heatmap_only(self, tmp_path):
        # matrices render as a single heatmap figure — no 3-D companion
        # and no degradation card for any atlas
        from lacuna.viz.report.build import build_reports

        root = _snm_matrix_tree(tmp_path, atlas="testatlas")
        result = build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        block = html[html.index("disconnectionpct (testatlas)") :]
        section_block = block[: block.index("</section>")]
        assert 'class="degraded"' not in section_block
        assert section_block.count("<img") == 1
        assert not result.warnings

    def test_broken_matrix_tsv_degrades_to_error_card(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        root = _snm_matrix_tree(tmp_path)
        matrix_path = next((root / "sub-01" / "anat").glob("*_connmatrix.tsv"))
        matrix_path.write_text("not\ta\tmatrix\n1\t2\n")
        result = build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        assert 'class="degraded"' in html
        assert any("load" in w for w in result.warnings)

    def test_matrix_heatmap_embedded_in_bundle(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        root = _snm_matrix_tree(tmp_path)
        build_reports(root, bundle=True)
        html = (root / "reports" / "sub-01_report.bundle.html").read_text()
        assert "disconnectionpct (testatlas)" in html
        assert "data:image/png;base64," in html


def _snm_tck_tree(tmp_path):
    """Derivatives tree with the real SNM keep_intermediate tck naming."""
    from .conftest import write_nifti, write_tck

    root = tmp_path / "derivatives"
    anat = root / "sub-01" / "anat"
    write_nifti(anat / "sub-01_space-MNI152NLin6Asym_method-snm_desc-disconnectionpct.nii.gz")
    write_tck(anat / "sub-01_label-lesion_method-snm_desc-masktractogram_tractogram.tck")
    return root


class TestTractogramDiscovery:
    def test_finds_tck_files(self, tmp_path):
        from lacuna.viz.report.discovery import discover_report_inputs

        root = _snm_tck_tree(tmp_path)
        inputs = discover_report_inputs(root)
        tracts = inputs.subjects["sub-01"].tractograms
        assert len(tracts) == 1
        assert tracts[0].analysis == "snm"
        assert tracts[0].desc == "masktractogram"
        assert tracts[0].path.name.endswith("_tractogram.tck")


class TestTractogramSections:
    def test_panel_config_has_underlay_volume_and_tck_mesh(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        root = _snm_tck_tree(tmp_path)
        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        block = html[html.index("<h3>masktractogram</h3>") :]
        configs = _panel_configs(block)
        assert configs, "no niivue panel in the tractogram section"
        config = configs[0]
        assert config["volumes"][0]["url"].endswith("mni_t1_brain.nii.gz")
        meshes = config["meshes"]
        assert len(meshes) == 1
        assert meshes[0]["url"].endswith("_tractogram.tck")
        assert meshes[0]["name"].endswith(".tck")
        # relative reference must resolve from reports/
        assert (root / "reports" / meshes[0]["url"]).resolve().is_file()

    def test_tract_panel_after_volumes_before_matrices(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        from .conftest import write_connmatrix

        root = _snm_tck_tree(tmp_path)
        write_connmatrix(
            root
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-snm_atlas-testatlas_desc-disconnectionpct_connmatrix.tsv"
        )
        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        block = html[html.index("<h2>snm</h2>") :]
        assert (
            block.index("<h3>disconnectionpct</h3>")
            < block.index("<h3>masktractogram</h3>")
            < block.index("<h3>disconnectionpct (testatlas)</h3>")
        )

    def test_oversized_tck_degrades_to_note(self, tmp_path, monkeypatch):
        from lacuna.viz.report import build as build_module

        root = _snm_tck_tree(tmp_path)
        monkeypatch.setattr(build_module, "_TCK_MAX_BYTES", 10)
        build_module.build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        block = html[html.index("<h3>masktractogram</h3>") :]
        section_block = block[: block.index("</section>")]
        assert "tractogram too large for interactive display" in section_block
        assert "MB)" in section_block
        assert "data-nv-config" not in section_block

    def test_bundle_mode_skips_tck_with_note(self, tmp_path):
        from lacuna.viz.report.build import build_reports

        root = _snm_tck_tree(tmp_path)
        build_reports(root, bundle=True)
        html = (root / "reports" / "sub-01_report.bundle.html").read_text()
        block = html[html.index("<h3>masktractogram</h3>") :]
        section_block = block[: block.index("</section>")]
        assert "reference-mode only" in section_block
        assert "data-nv-config" not in section_block
        assert "_tractogram.tck" not in section_block  # no reference, no embedded data

    def test_report_js_loads_meshes_after_volumes(self):
        from pathlib import Path

        import lacuna.viz.report.build as build_module

        report_js = (Path(build_module.__file__).parent / "assets" / "report.js").read_text()
        assert "loadMeshes" in report_js
        assert report_js.index("loadVolumes") < report_js.index("loadMeshes")

    def test_tractogram_renderer_config(self, tmp_path):
        from lacuna.core.data_types import Tractogram
        from lacuna.viz.registry import render
        from lacuna.viz.style import Style

        from .conftest import write_tck

        tck = write_tck(tmp_path / "sub-01_method-snm_desc-masktractogram_tractogram.tck")
        container = Tractogram(name="snm-masktractogram", tractogram_path=tck)
        config = render(
            container, "niivue", Style(), data_ref="../sub-01/anat/x_tractogram.tck", bg_ref=None
        )
        assert config["volumes"] == []
        assert config["meshes"][0]["url"] == "../sub-01/anat/x_tractogram.tck"
        assert config["meshes"][0]["name"].endswith(".tck")


class TestMatrixFolds:
    def test_matrix_section_is_collapsed_fold(self, tmp_path):
        # matrices are reference material: folded into a collapsed
        # <details> exactly like the ROI tables, untoggled by default
        from lacuna.viz.report.build import build_reports

        root = _snm_matrix_tree(tmp_path)
        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        block = html[html.index("disconnectionpct (testatlas)") :]
        section_block = block[: block.index("</section>")]
        assert '<details class="roi-fold">' in section_block
        assert "<details open" not in section_block
        assert "disconnectionpct matrix — testatlas (3×3)" in section_block
        # the heatmap lives INSIDE the fold
        assert section_block.index("<details") < section_block.index("<img")


class TestIntermediateArtifactExclusion:
    def test_warpedatlas_outputs_excluded(self, tmp_path):
        # SNM keep_intermediate exports warped atlases as
        # desc-warpedatlas<slug> voxel maps — intermediates, never
        # report sections
        from lacuna.viz.report.build import build_reports
        from lacuna.viz.report.discovery import discover_report_inputs

        from .conftest import write_nifti

        root = tmp_path / "derivatives"
        anat = root / "sub-01" / "anat"
        write_nifti(anat / "sub-01_space-MNI152NLin6Asym_method-snm_desc-disconnectionpct.nii.gz")
        write_nifti(
            anat
            / (
                "sub-01_label-lesion_method-snm_space-MNI152NLin6Asym_"
                "desc-warpedatlasschaefer2018parcels100networks7.nii.gz"
            )
        )

        inputs = discover_report_inputs(root)
        descs = {f.desc for f in inputs.subjects["sub-01"].features}
        assert "disconnectionpct" in descs
        assert not any(d and d.startswith("warpedatlas") for d in descs)

        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        assert "warpedatlas" not in html

    def test_intact_tractogram_excluded(self, tmp_path):
        # only the lesion-associated MASK tractogram is visualized; the
        # intact (post-disconnection) complement is an intermediate
        from lacuna.viz.report.build import build_reports
        from lacuna.viz.report.discovery import discover_report_inputs

        from .conftest import write_tck

        root = _snm_tck_tree(tmp_path)
        write_tck(
            root
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-snm_desc-intacttractogram_tractogram.tck"
        )

        inputs = discover_report_inputs(root)
        descs = [t.desc for t in inputs.subjects["sub-01"].tractograms]
        assert descs == ["masktractogram"]

        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        assert "masktractogram" in html
        assert "intacttractogram" not in html
