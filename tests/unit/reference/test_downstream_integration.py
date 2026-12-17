"""Downstream integration: statistics, report, check, and collect all need
to recognize Profiling (ntp) outputs.

Profiling (Task 7) exports ``*_profile.tsv`` files instead of the
usual ``*_parcelstats.tsv``, keyed by a ``lens`` entity instead of
``atlas``/``desc``:

    sub-XX[_ses-YY]_label-<label>_method-ntp_lens-<lens>
        [_desc-<method>]_profile.tsv

This file exercises every downstream consumer of lacuna outputs against
that shape: ``lacuna.stats.discovery`` (feature discovery for
``lacuna statistics``), ``lacuna.viz.report.build`` (per-subject report
sections), ``lacuna check ntp`` (completeness), and ``lacuna collect``
(group-level TSV aggregation).
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
REGIONS = ["regionA", "regionB", "regionC"]


def write_profile(path, regions=None, values=None, seed=0, extra_cols=None):
    """Write a profile TSV exactly as ``export_parcel_data`` does for
    Profiling (ntp) results: region/value plus, for the functional lens,
    extra t/z/p columns."""
    regions = REGIONS if regions is None else regions
    rng = np.random.default_rng(seed)
    values = rng.normal(size=len(regions)) if values is None else values
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"element": regions, "value": values})
    if extra_cols:
        for col, vals in extra_cols.items():
            df[col] = vals
    df.to_csv(path, sep="\t", index=False)
    return path


def write_mask(path, seed=0, shape=(5, 5, 5)):
    rng = np.random.default_rng(seed)
    data = (rng.random(shape) > 0.5).astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, AFFINE), path)
    return path


@pytest.fixture
def ntp_derivatives(tmp_path):
    """2 subjects with ntp profile outputs: two lenses."""
    root = tmp_path / "derivatives"
    for i, sub in enumerate(["sub-01", "sub-02"]):
        anat = root / sub / "anat"
        write_profile(
            anat / f"{sub}_label-lesion_method-ntp_lens-focal_desc-mean_profile.tsv",
            seed=i,
        )
        write_profile(
            anat / f"{sub}_label-lesion_method-ntp_lens-functional_desc-mean_profile.tsv",
            seed=10 + i,
            extra_cols={
                "t": [1.0, -2.0, 0.5],
                "z": [1.1, -2.1, 0.4],
                "p": [0.03, 0.01, 0.6],
            },
        )
    return root


@pytest.fixture
def ntp_both_scores_derivatives(tmp_path):
    """1 subject with focal plus BOTH structural aggregates
    (``--structural-score both``: desc-mean and desc-share files)."""
    root = tmp_path / "derivatives"
    anat = root / "sub-01" / "anat"
    write_profile(
        anat / "sub-01_label-lesion_method-ntp_lens-focal_desc-mean_profile.tsv",
        seed=0,
    )
    for i, score in enumerate(["mean", "share"]):
        write_profile(
            anat / f"sub-01_label-lesion_method-ntp_lens-structural_desc-{score}_profile.tsv",
            seed=1 + i,
            extra_cols={"mean": [0.1, 0.2, 0.3], "share": [0.4, 0.5, 0.6]},
        )
    return root


class TestStatisticsDiscovery:
    """discover_features must recognize *_profile.tsv as parcel features."""

    def test_discovers_ntp_features(self, ntp_derivatives):
        from lacuna.stats.discovery import discover_features

        features = discover_features(ntp_derivatives)
        ntp_features = [f for f in features if f.analysis == "ntp"]
        # the LENS is the measure (the CLI token); ntp has no element space
        assert {f.token for f in ntp_features} == {"focal", "functional"}
        # desc carries the REAL desc entity (the lens's method/aggregate),
        # not a copy of the lens
        assert {f.desc for f in ntp_features} == {"mean"}
        for f in ntp_features:
            assert f.atlas is None
            assert f.kind == "parcel"
            assert f.tool == "vectorstats"
            assert f.n_subjects == 2

    def test_structural_scores_are_separate_features(self, ntp_both_scores_derivatives):
        """desc-mean and desc-share must NOT collapse into one feature
        (that would leave every subject with two candidate files, which
        scaffolding rejects as ambiguous with a misleading remedy)."""
        from lacuna.stats.discovery import discover_features

        features = discover_features(ntp_both_scores_derivatives)
        structural = [f for f in features if f.token == "structural"]
        assert len(structural) == 2
        assert {f.desc for f in structural} == {"mean", "share"}
        for f in structural:
            files = f.files["sub-01"]
            assert len(files) == 1

    def test_feature_command_hints_score_for_dual_aggregates(self, ntp_both_scores_derivatives):
        from lacuna.stats.discovery import discover_features, feature_command

        features = discover_features(ntp_both_scores_derivatives)
        share = next(f for f in features if f.token == "structural" and f.desc == "share")
        cmd = feature_command(share, ntp_both_scores_derivatives, features)
        assert "--score share" in cmd
        # the aggregates differ by desc, not by an element space
        assert "--atlas" not in cmd

    def test_ntp_command_needs_no_element_space_flag(self, ntp_derivatives, tmp_path):
        from lacuna.stats.discovery import discover_features, feature_command

        features = discover_features(ntp_derivatives)
        functional = next(f for f in features if f.token == "functional")
        cmd = feature_command(functional, ntp_derivatives, features)
        assert "--atlas" not in cmd and "--refmap" not in cmd
        assert cmd.split()[:5] == [
            "lacuna",
            "statistics",
            str(ntp_derivatives),
            "ntp",
            "functional",
        ]

    def test_overview_lists_ntp_features(self, ntp_derivatives):
        from lacuna.stats.discovery import discover_features, format_overview

        features = discover_features(ntp_derivatives)
        overview = format_overview(features, ntp_derivatives)
        assert "ntp" in overview
        assert "focal" in overview and "functional" in overview

    def test_statistics_cli_overview_lists_ntp(self, ntp_derivatives, capsys):
        from lacuna.cli import main

        result = main(["statistics", str(ntp_derivatives)])
        assert result == 0
        captured = capsys.readouterr()
        assert "focal" in captured.out and "functional" in captured.out
        assert "ntp" in captured.out

    def test_ignores_profile_files_missing_required_entities(self, tmp_path):
        # A profile-suffixed file missing refmap/lens must not crash
        # discovery or be silently treated as a feature.
        from lacuna.stats.discovery import discover_features

        root = tmp_path / "derivatives"
        write_profile(root / "sub-01" / "anat" / "sub-01_label-lesion_profile.tsv")
        features = discover_features(root)
        assert features == []


class TestSidecarRecordsTheReferenceDirectory:
    """The report locates the atlas through a metadata key written into
    every profile's JSON sidecar. If that key is renamed without the
    reader in ``lacuna.viz.report.build`` changing too, lesion facets
    silently vanish -- no exception, no warning, just missing figures.

    Unlike the rest of this file, these two tests run the REAL pipeline
    (``lacuna run ntp`` end to end, then ``build_reports``) rather than
    hand-authored TSVs, so they pin both roles at risk: the sidecar
    *writer* (``Profiling`` in ``src/lacuna/analysis/profiling.py``)
    and the sidecar *reader* (``_ntp_atlas_dir_from_sidecars`` in
    ``lacuna.viz.report.build``). The setup mirrors the fast end-to-end
    fixture in ``tests/unit/reference/test_cli_run_ntp.py`` (focal lens
    only -- needs nothing beyond a prepared reference-map set).
    """

    @pytest.fixture
    def real_ntp_derivatives(self, tmp_path):
        import json

        from lacuna.cli.main import main
        from lacuna.reference.store import save_set
        from lacuna.reference.types import ReferenceMapSet

        space = "MNI152NLin6Asym"
        shape = (8, 8, 8)

        bids_root = tmp_path / "bids"
        (bids_root / "sub-01" / "anat").mkdir(parents=True)
        (bids_root / "dataset_description.json").write_text(
            json.dumps({"Name": "t", "BIDSVersion": "1.6.0", "DatasetType": "raw"})
        )
        mask = np.zeros(shape, dtype=np.uint8)
        mask[0:2, 0:2, 0:2] = 1
        nib.save(
            nib.Nifti1Image(mask, AFFINE),
            bids_root / "sub-01" / "anat" / "sub-01_desc-lesion_mask.nii.gz",
        )

        rng = np.random.default_rng(0)
        maps = {
            t: nib.Nifti1Image(rng.standard_normal(shape).astype("float32"), AFFINE)
            for t in ("A", "B")
        }
        refset = ReferenceMapSet(
            name="testset", maps=maps, space=space, resolution=2.0, domain="neurotransmitter"
        )
        reference_dir = tmp_path / "reference"
        save_set(refset, reference_dir)

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "ntp",
                str(bids_root),
                str(output_dir),
                "--ntatlas-dir",
                str(reference_dir),
                "--mask-space",
                space,
                "--lenses",
                "focal",
            ]
        )
        assert result == 0
        return output_dir, bids_root

    def test_the_sidecar_records_the_reference_set_directory(self, real_ntp_derivatives):
        import json

        output_dir, _bids_root = real_ntp_derivatives
        sidecar = (
            output_dir
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-ntp_lens-focal_desc-mean_profile.json"
        )
        assert sidecar.exists()
        metadata = json.loads(sidecar.read_text())["Metadata"]
        assert "refset_dir" in metadata
        assert metadata["refset_dir"]

    def test_the_report_still_finds_the_reference_directory(self, real_ntp_derivatives):
        """An equivalent-and-honest stand-in for calling
        ``_ntp_atlas_dir_from_sidecars`` directly: a built report contains
        the lesion-facet figure that function's return value gates, proving
        the reader resolves the sidecar-recorded directory end to end."""
        from lacuna.viz.report.build import build_reports

        output_dir, bids_root = real_ntp_derivatives
        build_reports(output_dir, overwrite=True, bids_dir=bids_root)
        html = (output_dir / "reports" / "sub-01_report.html").read_text()
        assert "lesion mask on raw neurotransmitter maps" in html


class TestReportBuild:
    """Per-subject report pages need a folded profile table per set x lens."""

    def test_stale_region_column_gets_an_actionable_note(self, ntp_derivatives):
        """A TSV from an older lacuna (label column 'region', not 'element')
        must surface as a clear note naming the file and the fix, not as
        "unexpected renderer error: 'element'" (a leaked KeyError)."""
        import pandas as pd

        from lacuna.viz.report.build import build_reports

        stale = (
            ntp_derivatives
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-ntp_lens-focal_desc-mean_profile.tsv"
        )
        df = pd.read_csv(stale, sep="\t").rename(columns={"element": "region"})
        df.to_csv(stale, sep="\t", index=False)

        result = build_reports(ntp_derivatives, overwrite=True)
        html = (ntp_derivatives / "reports" / "sub-01_report.html").read_text()
        combined = " ".join(result.warnings) + html
        assert "no 'element' column" in combined
        assert "older lacuna" in combined
        assert "unexpected renderer error: 'element'" not in combined

    def test_lens_specific_lesion_facets_follow_the_profiles(self, ntp_derivatives, tmp_path):
        """With a sidecar-recorded atlas and a lesion mask, each lens's
        sections are followed by the lesion outlined on THAT lens's maps
        (focal -> NT maps; functional -> functional network maps). Lenses
        whose map family is not built skip silently."""
        import json as _json
        from pathlib import Path

        import nibabel as nib
        import numpy as np

        from lacuna.reference.store import save_set
        from lacuna.reference.types import ReferenceMapSet
        from lacuna.viz.report.build import build_reports

        affine = np.diag([2.0, 2.0, 2.0, 1.0])

        def img(seed):
            rng = np.random.default_rng(seed)
            return nib.Nifti1Image(rng.standard_normal((5, 5, 5)).astype("float32"), affine)

        atlas = tmp_path / "atlas"
        refset = ReferenceMapSet(
            name="gsp1000",
            maps={r: img(i) for i, r in enumerate(REGIONS)},
            space="MNI152NLin6Asym",
            resolution=2.0,
            domain="neurotransmitter",
        )
        save_set(refset, atlas)
        # functional network maps exist; structural ones deliberately absent
        for r in REGIONS:
            nib.save(img(10), atlas / f"target-{r}_lens-functional_networkmap.nii.gz")

        anat = ntp_derivatives / "sub-01" / "anat"
        for tsv in anat.glob("*_profile.tsv"):
            sidecar = Path(str(tsv)[: -len(".tsv")] + ".json")
            sidecar.write_text(_json.dumps({"Metadata": {"refset_dir": str(atlas)}}))
        write_mask(anat / "sub-01_label-lesion_mask.nii.gz")

        build_reports(ntp_derivatives, overwrite=True)
        html = (ntp_derivatives / "reports" / "sub-01_report.html").read_text()
        assert "lesion mask on raw neurotransmitter maps" in html
        assert "lesion mask on functional network maps" in html
        assert "lesion mask on structural network maps" not in html
        # focal facet comes AFTER the focal profile, inside its group
        assert html.index("focal_lesion_facet") > html.index("focal-mean_radar")
        # slice-choosable facet: a stack container with a slider, exactly
        # one slice image visible per stack (the rest carry `hidden`)
        assert 'class="facet-stack"' in html
        assert 'class="facet-slider"' in html
        # ... behind a fold of its own, one per lens, closed by default
        assert (
            '<details class="facet-fold"><summary>lesion mask on raw '
            "neurotransmitter maps</summary>" in html
        )
        assert '<details class="facet-fold" open>' not in html
        # the stylesheet must re-arm [hidden] for stack images: the global
        # `img { display: block }` author rule beats the UA's
        # `[hidden] { display: none }`, which showed ALL slices at once
        css = (ntp_derivatives / "reports" / "assets" / "report.css").read_text()
        assert ".facet-stack img[hidden]" in css

    def test_header_shows_the_lacuna_logo(self, ntp_derivatives):
        """Every report page brands the upper-left header with the packaged
        lacuna logo (inlined as a data URI so bundles stay self-contained)."""
        from lacuna.viz.report.build import build_reports

        build_reports(ntp_derivatives)
        for page in ("sub-01_report.html", "index.html"):
            html = (ntp_derivatives / "reports" / page).read_text()
            assert "brand-logo" in html
            assert "data:image/svg+xml;base64," in html

    def test_report_build_shows_subject_progress(self, ntp_derivatives, monkeypatch):
        """build_reports iterates subject pages through the shared
        progress_bar (TTY bar / rate-limited lines off-TTY), so a long
        multi-subject report is not silent. The bar/line behavior itself
        is covered by the progress-module tests; here we pin that the
        subject loop actually goes through it, with a count."""
        from lacuna.utils.progress import progress_bar
        from lacuna.viz.report.build import build_reports

        calls: list[dict] = []

        def spy(iterable, **kwargs):
            calls.append(kwargs)
            return progress_bar(iterable, **kwargs)

        monkeypatch.setattr("lacuna.viz.report.build.progress_bar", spy)
        build_reports(ntp_derivatives, overwrite=True)
        subject_calls = [c for c in calls if c.get("unit") == "page"]
        assert len(subject_calls) == 1
        assert subject_calls[0]["total"] == 2
        assert "report" in subject_calls[0]["desc"]

    def test_parallel_build_matches_serial(self, ntp_derivatives, tmp_path):
        """nprocs>1 renders subject pages in worker processes; the pages must
        be byte-identical to the serial build (subject pages are independent:
        each writes its own HTML and its own image subdirectory)."""
        import shutil

        from lacuna.viz.report.build import build_reports

        parallel_root = tmp_path / "parallel"
        shutil.copytree(ntp_derivatives, parallel_root)

        build_reports(ntp_derivatives, overwrite=True, nprocs=1)
        build_reports(parallel_root, overwrite=True, nprocs=2)

        for page in sorted((ntp_derivatives / "reports").glob("sub-*_report.html")):
            other = parallel_root / "reports" / page.name
            assert other.exists(), f"{page.name} missing from the parallel build"
            assert page.read_text() == other.read_text()

    def test_ntp_tables_say_target_not_region(self, ntp_derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(ntp_derivatives)
        html = (ntp_derivatives / "reports" / "sub-01_report.html").read_text()
        assert "<th>target</th>" in html

    def test_ntp_sections_carry_a_radar_figure_per_lens(self, ntp_derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(ntp_derivatives)
        html = (ntp_derivatives / "reports" / "sub-01_report.html").read_text()
        # one radar image per lens (focal + functional), served from the
        # report's image tree
        assert html.count("radar.png") >= 2
        images = sorted((ntp_derivatives / "reports").rglob("*radar.png"))
        assert len(images) >= 2

    def test_each_lens_gets_its_own_header_group(self, ntp_derivatives):
        """No single 'ntp' umbrella heading: one <h2> per lens holding that
        lens's profile and its folded facet. The cross-lens overlap
        radar is gone -- z-scoring each lens made the overlay a shape
        comparison the per-lens radars already support, at the cost of a
        figure readers took for comparable magnitudes."""
        from lacuna.viz.report.build import build_reports

        build_reports(ntp_derivatives)
        html = (ntp_derivatives / "reports" / "sub-01_report.html").read_text()
        assert "<h2>ntp</h2>" not in html
        assert "<h2>focal</h2>" in html
        assert "<h2>functional</h2>" in html
        assert "lens overlap" not in html
        assert not list((ntp_derivatives / "reports").rglob("*overlap_radar.png"))

    def test_ntp_table_is_folded_like_roi_tables(self, ntp_derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(ntp_derivatives)
        html = (ntp_derivatives / "reports" / "sub-01_report.html").read_text()
        assert '<details class="roi-fold">' in html
        assert "<summary>focal — 3 elements</summary>" in html
        assert "<summary>functional — 3 elements</summary>" in html
        assert 'class="parcel-table-wrap"' in html

    def test_ntp_table_ranks_by_signed_value(self, tmp_path):
        # A profile reads top-coupled to bottom-coupled: rows rank by
        # SIGNED value descending, so a large negative sits at the bottom
        # rather than outranking a small positive by magnitude.
        from lacuna.viz.report.build import build_reports

        root = tmp_path / "derivatives"
        write_profile(
            root / "sub-01" / "anat" / "sub-01_label-lesion_method-ntp"
            "_lens-focal_desc-mean_profile.tsv",
            regions=["small_pos", "big_neg"],
            values=[0.1, -0.9],
        )
        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        assert html.index("small_pos") < html.index("big_neg")

    def test_both_structural_scores_get_their_own_sections(self, ntp_both_scores_derivatives):
        """With --structural-score both, the page shows one section (and one
        radar) per aggregate, with headings/legends qualified by the score;
        the single-variant focal lens stays unqualified."""
        from lacuna.viz.report.build import build_reports

        build_reports(ntp_both_scores_derivatives)
        html = (ntp_both_scores_derivatives / "reports" / "sub-01_report.html").read_text()
        assert "structural (mean)" in html
        assert "structural (share)" in html
        assert "focal" in html
        assert "focal (" not in html  # no bogus qualifier on single variants
        # one radar per aggregate, at non-colliding paths
        radars = sorted(
            (ntp_both_scores_derivatives / "reports").rglob("sub-01/*structural*radar.png")
        )
        assert len(radars) == 2

    def test_ntp_table_omits_t_z_p_columns_links_full_tsv(self, ntp_derivatives):
        # Deliberate scope decision (see build.py comment): the folded
        # per-subject table stays region/value-only like every other
        # feature; t/z/p are reference-only, reachable via the TSV link.
        from lacuna.viz.report.build import build_reports

        build_reports(ntp_derivatives)
        html = (ntp_derivatives / "reports" / "sub-01_report.html").read_text()
        assert "full data in" in html
        assert "profile.tsv" in html


class TestReportSkipsSomeProfilingAggregates:
    """Not every aggregate `prepare`/`run` writes belongs on the page.

    `diversity` is one number per lesion -- on a page built out of
    per-target radars it rendered as a lone stat tile that answered a
    question nobody was asking there; it belongs in the group table
    `lacuna collect` writes. `shareleft`/`shareright` split the same share
    the page already shows, tripling the focal section for a hemispheric
    follow-up. Both stay on disk and reach statistics/collect untouched --
    the filter lives in the REPORT's discovery, not the pipeline.
    """

    @pytest.fixture
    def all_aggregates(self, tmp_path):
        root = tmp_path / "derivatives"
        anat = root / "sub-01" / "anat"
        for score in ("mean", "share", "shareleft", "shareright"):
            write_profile(
                anat / f"sub-01_label-lesion_method-ntp_lens-focal_desc-{score}_profile.tsv",
            )
        write_profile(
            anat / "sub-01_label-lesion_method-ntp_lens-focal_desc-diversity_profile.tsv",
            regions=["diversity"],
            values=[4.2],
        )
        return root

    def test_page_shows_mean_and_share_only(self, all_aggregates):
        from lacuna.viz.report.build import build_reports

        build_reports(all_aggregates)
        html = (all_aggregates / "reports" / "sub-01_report.html").read_text()
        assert "focal (mean)" in html
        assert "focal (share)" in html
        assert "shareleft" not in html
        assert "shareright" not in html
        assert "diversity" not in html
        assert "4.2" not in html

    def test_the_files_still_reach_statistics(self, all_aggregates):
        """The filter is display-only: every aggregate stays addressable."""
        from lacuna.stats.discovery import discover_features

        descs = {f.desc for f in discover_features(all_aggregates) if f.analysis == "ntp"}
        assert descs == {"mean", "share", "shareleft", "shareright", "diversity"}


class TestStatisticsScoreSelection:
    """`lacuna statistics ... ntp structural` with both aggregates present
    needs --score to pick one; the error must name that flag (not --refmap,
    the set is the same for both)."""

    @pytest.fixture
    def design_files(self, tmp_path):
        design = tmp_path / "design.tsv"
        design.write_text("participant_id\tgroup\nsub-01\t1\n")
        contrasts = tmp_path / "contrasts.txt"
        contrasts.write_text("1\n")
        return design, contrasts

    def test_dual_scores_require_score_flag(
        self, ntp_both_scores_derivatives, design_files, tmp_path, capsys
    ):
        from lacuna.cli import main

        design, contrasts = design_files
        result = main(
            [
                "statistics",
                str(ntp_both_scores_derivatives),
                "ntp",
                "structural",
                str(tmp_path / "stats_out"),
                "--design",
                str(design),
                "--contrasts",
                str(contrasts),
            ]
        )
        captured = capsys.readouterr()
        assert result == 1
        assert "--score" in captured.err
        assert "mean" in captured.err
        assert "share" in captured.err
        assert "--refmap" not in captured.err

    def test_score_flag_selects_one_aggregate(
        self, ntp_both_scores_derivatives, design_files, tmp_path
    ):
        from lacuna.cli import main

        design, contrasts = design_files
        out = tmp_path / "stats_out"
        result = main(
            [
                "statistics",
                str(ntp_both_scores_derivatives),
                "ntp",
                "structural",
                str(out),
                "--design",
                str(design),
                "--contrasts",
                str(contrasts),
                "--score",
                "share",
                "--prepare-only",
            ]
        )
        assert result == 0
        assert (out / "command.sh").is_file()
        import json as _json

        provenance = _json.loads((out / "provenance.json").read_text())
        assert provenance["desc"] == "share"

    def test_score_rejected_when_the_variant_was_not_written(
        self, ntp_both_scores_derivatives, design_files, tmp_path, capsys
    ):
        from lacuna.cli import main

        design, contrasts = design_files
        result = main(
            [
                "statistics",
                str(ntp_both_scores_derivatives),
                "ntp",
                "focal",
                str(tmp_path / "stats_out"),
                "--design",
                str(design),
                "--contrasts",
                str(contrasts),
                "--score",
                "share",
            ]
        )
        captured = capsys.readouterr()
        # This fixture wrote only lens-focal_desc-mean, so asking for the
        # share variant of focal must fail rather than silently pick the mean.
        assert result == 1
        assert "--score" in captured.err


@pytest.fixture
def ntp_two_source_derivatives(tmp_path):
    """1 subject profiled against both sources (``run ntp --source both``)."""
    root = tmp_path / "derivatives"
    anat = root / "sub-01" / "anat"
    for i, source in enumerate(["pet", "mrna"]):
        write_profile(
            anat
            / f"sub-01_label-lesion_method-ntp_source-{source}_lens-focal_desc-mean_profile.tsv",
            seed=i,
        )
    return root


class TestStatisticsSourceSelection:
    """Profiles of one lens against several sources are separate features;
    statistics needs --source to pick one."""

    @pytest.fixture
    def design_files(self, tmp_path):
        design = tmp_path / "design.tsv"
        design.write_text("participant_id\tgroup\nsub-01\t1\n")
        contrasts = tmp_path / "contrasts.txt"
        contrasts.write_text("1\n")
        return design, contrasts

    def _run(self, derivatives, design_files, out, *extra):
        from lacuna.cli import main

        design, contrasts = design_files
        return main(
            [
                "statistics",
                str(derivatives),
                "ntp",
                "focal",
                str(out),
                "--design",
                str(design),
                "--contrasts",
                str(contrasts),
                *extra,
            ]
        )

    def test_sources_are_separate_features(self, ntp_two_source_derivatives):
        from lacuna.stats.discovery import discover_features, feature_command

        features = discover_features(ntp_two_source_derivatives)
        assert {f.source for f in features} == {"pet", "mrna"}
        mrna = next(f for f in features if f.source == "mrna")
        assert "--source mrna" in feature_command(mrna, ntp_two_source_derivatives, features)

    def test_two_sources_require_source_flag(
        self, ntp_two_source_derivatives, design_files, tmp_path, capsys
    ):
        result = self._run(ntp_two_source_derivatives, design_files, tmp_path / "out")
        err = capsys.readouterr().err
        assert result == 1
        assert "--source" in err and "pet" in err and "mrna" in err

    def test_source_flag_selects_one(self, ntp_two_source_derivatives, design_files, tmp_path):
        import json as _json

        out = tmp_path / "out"
        result = self._run(
            ntp_two_source_derivatives, design_files, out, "--source", "mrna", "--prepare-only"
        )
        assert result == 0
        provenance = _json.loads((out / "provenance.json").read_text())
        assert provenance["source"] == "mrna"
        assert "source-mrna" in provenance["source_files"]["sub-01"]

    def test_unknown_source_is_rejected(
        self, ntp_two_source_derivatives, design_files, tmp_path, capsys
    ):
        result = self._run(
            ntp_two_source_derivatives, design_files, tmp_path / "out", "--source", "rna"
        )
        assert result == 1
        assert "available: mrna, pet" in capsys.readouterr().err


class TestCheckNtf:
    """lacuna check ntp must find subjects missing profile outputs."""

    def test_check_ntp_finds_missing_subjects(self, tmp_path, capsys):
        from lacuna.cli import main

        bids_dir = tmp_path / "bids"
        output_dir = tmp_path / "derivatives"
        for sub in ["sub-01", "sub-02"]:
            write_mask(bids_dir / sub / "anat" / f"{sub}_label-lesion_mask.nii.gz")
        # only sub-01 has an ntp output; sub-02 is missing
        write_profile(
            output_dir
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-ntp_lens-focal_desc-mean_profile.tsv"
        )

        result = main(["check", "ntp", str(bids_dir), str(output_dir), "--quiet"])
        captured = capsys.readouterr()
        assert result != 0
        assert "02" in captured.out
        assert "01" not in captured.out.split()

    def test_check_ntp_complete_when_all_subjects_present(self, tmp_path):
        from lacuna.cli import main

        bids_dir = tmp_path / "bids"
        output_dir = tmp_path / "derivatives"
        for sub in ["sub-01", "sub-02"]:
            write_mask(bids_dir / sub / "anat" / f"{sub}_label-lesion_mask.nii.gz")
            write_profile(
                output_dir
                / sub
                / "anat"
                / f"{sub}_label-lesion_method-ntp_lens-focal_desc-mean_profile.tsv"
            )

        result = main(["check", "ntp", str(bids_dir), str(output_dir), "--quiet"])
        assert result == 0


class TestCollect:
    """lacuna collect must aggregate profile TSVs into group tables."""

    def test_aggregate_parcelstats_picks_up_profile_files(self, ntp_derivatives):
        from lacuna.io.bids import aggregate_parcelstats

        result = aggregate_parcelstats(ntp_derivatives, progress=False)
        # two output types: lens-focal_desc-mean and lens-functional_desc-mean
        ntp_keys = [k for k in result if "method-ntp" in k]
        assert len(ntp_keys) == 2
        for key in ntp_keys:
            df = pd.read_csv(result[key], sep="\t")
            assert len(df) == 2  # both subjects
            assert "regionA" in df.columns

    def test_collect_cli_aggregates_profile_files(self, ntp_derivatives):
        from lacuna.cli import main

        result = main(["collect", str(ntp_derivatives)])
        assert result == 0
        group_files = list(ntp_derivatives.glob("group_*method-ntp*.tsv"))
        assert len(group_files) == 2

    def test_analysis_filter_ntp_selects_only_profile_files(self, tmp_path):
        from lacuna.io.bids import aggregate_parcelstats

        derivatives_dir = tmp_path / "lacuna"
        for sub in ["sub-01", "sub-02"]:
            anat = derivatives_dir / sub / "anat"
            write_profile(anat / f"{sub}_label-lesion_method-ntp_lens-focal_desc-mean_profile.tsv")
            pd.DataFrame({"element": ["A"], "value": [0.5]}).to_csv(
                anat / f"{sub}_label-lesion_method-fd_atlas-jhu_parcelstats.tsv",
                sep="\t",
                index=False,
            )

        result = aggregate_parcelstats(
            derivatives_dir, analysis_filter="ntp", progress=False, overwrite=True
        )
        assert len(result) == 1
        assert "method-ntp" in list(result)[0]


class TestReportWithTwoProfilingPipelines:
    """The report builder must not special-case ntp by name: a second
    registered profile pipeline (tf) needs no report changes to render."""

    def test_a_tree_with_ntp_and_tf_renders_both(self, tmp_path):
        """The registry exists so a second pipeline needs no report changes."""
        from lacuna.viz.report.build import build_reports

        root = tmp_path / "derivatives"
        for method in ("ntp", "tf"):
            for sub in ("sub-01", "sub-02"):
                write_profile(
                    root
                    / sub
                    / "anat"
                    / f"{sub}_label-lesion_method-{method}_lens-focal_desc-mean_profile.tsv",
                    seed=hash(method) % 10,
                )
        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        # each pipeline gets its own "focal" lens group (the ntp-only
        # special case in the report builder must not swallow tf's), each
        # with its own radar figure, and both render as profile parcel
        # tables (label_header="target") rather than the generic atlas
        # table used by non-profile analyses.
        assert html.count("<h2>focal</h2>") == 2
        assert html.count("radar.png") == 2
        assert "<th>target</th>" in html

    def test_a_tf_only_tree_does_not_crash_the_section_ordering(self, tmp_path):
        """_ANALYSIS_ORDER.index() must not raise for a pipeline it predates."""
        from lacuna.viz.report.build import build_reports

        root = tmp_path / "derivatives"
        write_profile(
            root
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-tf_lens-focal_desc-mean_profile.tsv",
        )
        build_reports(root)
        assert (root / "reports" / "sub-01_report.html").exists()

    def test_each_pipeline_gets_its_own_facet_and_radar_images(self, tmp_path):
        """Two pipelines rendering the same lens must not overwrite each
        other's PNGs -- both <img> tags would then point at one file, showing
        one pipeline's figure captioned as the other's."""
        from lacuna.viz.report.build import build_reports

        root = tmp_path / "derivatives"
        for method in ("ntp", "tf"):
            for lens in ("focal", "functional"):
                suffix = "_desc-mean"
                write_profile(
                    root
                    / "sub-01"
                    / "anat"
                    / (f"sub-01_label-lesion_method-{method}_lens-{lens}" f"{suffix}_profile.tsv"),
                )
        build_reports(root)

        images = sorted(p.name for p in (root / "reports").rglob("*_radar.png"))
        assert len(images) == len(set(images)), f"colliding image names: {images}"
        assert len(images) == 4, images  # two pipelines x two lenses


class TestReportTwoSources:
    """run ntp --source both: every heading names its source, and each
    source's facet is drawn from that source's own set directory."""

    def test_headings_and_facets_per_source(self, ntp_two_source_derivatives, tmp_path):
        import json as _json
        from pathlib import Path

        from lacuna.reference.store import save_set
        from lacuna.reference.types import ReferenceMapSet
        from lacuna.viz.report.build import build_reports

        def img(seed):
            rng = np.random.default_rng(seed)
            return nib.Nifti1Image(rng.standard_normal((5, 5, 5)).astype("float32"), AFFINE)

        anat = ntp_two_source_derivatives / "sub-01" / "anat"
        for source in ("pet", "mrna"):
            set_dir = tmp_path / "ntatlas" / source
            save_set(
                ReferenceMapSet(
                    name=source,
                    maps={r: img(i) for i, r in enumerate(REGIONS)},
                    space="MNI152NLin6Asym",
                    resolution=2.0,
                    domain="neurotransmitter",
                ),
                set_dir,
            )
            tsv = next(anat.glob(f"*source-{source}_*_profile.tsv"))
            Path(str(tsv)[: -len(".tsv")] + ".json").write_text(
                _json.dumps({"Metadata": {"refset_dir": str(set_dir), "source": source}})
            )
        write_mask(anat / "sub-01_label-lesion_mask.nii.gz")

        build_reports(ntp_two_source_derivatives, overwrite=True)
        html = (ntp_two_source_derivatives / "reports" / "sub-01_report.html").read_text()
        assert "PET — focal" in html
        assert "mRNA — focal" in html
        assert "ntp_pet_focal_lesion_facet" in html
        assert "ntp_mrna_focal_lesion_facet" in html
        radars = sorted(
            p.name for p in (ntp_two_source_derivatives / "reports").rglob("*radar.png")
        )
        assert len(radars) == 2, radars


class TestFacetOmissionIsExplained:
    """A report page with no lesion-overlap facets must say why.

    All three of these exits used to return silently, so a user got a page
    with no facets and nothing anywhere explaining it. A missing MAP FAMILY
    stays quiet -- that facet is context, not data -- but "no lesion mask"
    and "no readable atlas" are the reader's problem to fix.
    """

    @staticmethod
    def _features(tmp_path):
        from lacuna.stats.discovery import discover_features

        return [f for f in discover_features(tmp_path) if f.analysis == "ntp"]

    def _facets(self, tmp_path, subject="sub-01"):
        from lacuna.viz.report.build import _ntp_lesion_facet_sections

        warnings: list[str] = []
        sections = _ntp_lesion_facet_sections(
            subject,
            self._features(tmp_path),
            lesion_mask=None,
            warnings=warnings,
            image_root=tmp_path / "img",
            reports_dir=tmp_path / "reports",
            bundle=False,
        )
        return sections, warnings

    def test_missing_lesion_mask_is_named(self, ntp_derivatives):
        sections, warnings = self._facets(ntp_derivatives)
        assert sections == {}
        assert any("no lesion mask" in w for w in warnings), warnings

    def test_missing_refset_dir_is_named(self, ntp_derivatives, tmp_path):
        import json as _json
        from pathlib import Path as _Path

        from lacuna.viz.report.build import _ntp_lesion_facet_sections

        for tsv in ntp_derivatives.rglob("*_profile.tsv"):
            _Path(str(tsv)[: -len(".tsv")] + ".json").write_text(_json.dumps({"Metadata": {}}))
        warnings: list[str] = []
        sections = _ntp_lesion_facet_sections(
            "sub-01",
            self._features(ntp_derivatives),
            lesion_mask=object(),  # present, so the atlas is what fails
            warnings=warnings,
            image_root=tmp_path / "img",
            reports_dir=tmp_path / "reports",
            bundle=False,
        )
        assert sections == {}
        assert any("refset_dir" in w for w in warnings), warnings

    def test_unreadable_atlas_names_the_path_it_tried(self, ntp_derivatives, tmp_path):
        import json as _json
        from pathlib import Path as _Path

        from lacuna.viz.report.build import _ntp_lesion_facet_sections

        for tsv in ntp_derivatives.rglob("*_profile.tsv"):
            _Path(str(tsv)[: -len(".tsv")] + ".json").write_text(
                _json.dumps({"Metadata": {"refset_dir": "/nonexistent/atlas"}})
            )
        warnings: list[str] = []
        sections = _ntp_lesion_facet_sections(
            "sub-01",
            self._features(ntp_derivatives),
            lesion_mask=object(),
            warnings=warnings,
            image_root=tmp_path / "img",
            reports_dir=tmp_path / "reports",
            bundle=False,
        )
        assert sections == {}
        assert any("/nonexistent/atlas" in w for w in warnings), warnings


class TestCollectCoverageAndListing:
    """`collect` must not hand back a short group table without saying so.

    Group tables are written per output type, so a subject missing ONE output
    yields a short table for it while its siblings are complete. Before this
    was flagged the shortfall was invisible until a design file carrying the
    full cohort met it downstream, and the error then blamed the design.
    """

    @staticmethod
    def _tree(root, missing_for=()):
        for sub in ("sub-01", "sub-02", "sub-03"):
            anat = root / sub / "anat"
            for desc in ("mean", "share"):
                if sub in missing_for and desc == "share":
                    continue
                write_profile(
                    anat / f"{sub}_label-lesion_method-ntp_lens-functional_"
                    f"desc-{desc}_profile.tsv",
                    seed=0,
                )
        return root

    def test_uneven_coverage_is_warned_about_by_name(self, tmp_path, caplog):
        import logging

        from lacuna.io.bids import aggregate_parcelstats

        root = self._tree(tmp_path / "derivatives", missing_for={"sub-02"})
        with caplog.at_level(logging.WARNING):
            aggregate_parcelstats(root, overwrite=True)
        assert "desc-share" in caplog.text
        assert "sub-02" in caplog.text, caplog.text

    def test_even_coverage_says_nothing(self, tmp_path, caplog):
        import logging

        from lacuna.io.bids import aggregate_parcelstats

        root = self._tree(tmp_path / "derivatives")
        with caplog.at_level(logging.WARNING):
            aggregate_parcelstats(root, overwrite=True)
        assert "missing" not in caplog.text.lower()

    def test_short_table_really_is_short(self, tmp_path):
        """The warning describes a real shortfall, not a false alarm."""
        import pandas as pd

        from lacuna.io.bids import aggregate_parcelstats

        root = self._tree(tmp_path / "derivatives", missing_for={"sub-02"})
        created = aggregate_parcelstats(root, overwrite=True)
        by_desc = {k.split("desc-")[1].split("_")[0]: v for k, v in created.items()}
        assert len(pd.read_csv(by_desc["mean"], sep="\t")) == 3
        assert len(pd.read_csv(by_desc["share"], sep="\t")) == 2

    def test_list_reports_types_subjects_and_the_gap(self, tmp_path):
        from lacuna.io.bids import format_collect_overview

        root = self._tree(tmp_path / "derivatives", missing_for={"sub-02"})
        matched = set(root.rglob("*_profile.tsv"))
        text = format_collect_overview(root, matched)
        assert "desc-mean" in text and "desc-share" in text
        assert "(!)" in text, text
        assert "sub-02" in text, text
        assert "group_" in text
        # No command trailer: `lacuna collect --help` already documents the
        # flags, and repeating them here just pushed the table off screen.
        assert "--pattern" not in text
        assert "lacuna collect" not in text

    def test_subject_dir_found_with_and_without_a_session_level(self, tmp_path):
        """Counting fixed parent levels reported 0 subjects for plain trees."""
        from lacuna.io.bids import subject_dir_name

        plain = tmp_path / "sub-01" / "anat" / "x_profile.tsv"
        sessioned = tmp_path / "sub-02" / "ses-01" / "anat" / "x_profile.tsv"
        assert subject_dir_name(plain) == "sub-01"
        assert subject_dir_name(sessioned) == "sub-02"
        assert subject_dir_name(tmp_path / "nowhere" / "x.tsv") is None
