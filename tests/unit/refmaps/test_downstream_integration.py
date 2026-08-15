"""Downstream integration: statistics, report, check, and collect all need
to recognize Fingerprint (fp) outputs.

Fingerprint (Task 7) exports ``*_fingerprint.tsv`` files instead of the
usual ``*_parcelstats.tsv``, keyed by ``refmap``/``lens`` entities instead
of ``atlas``/``desc``:

    sub-XX[_ses-YY]_label-<label>_method-fp_refmap-<set>_lens-<lens>
        [_desc-<method>]_fingerprint.tsv

This file exercises every downstream consumer of lacuna outputs against
that shape: ``lacuna.stats.discovery`` (feature discovery for
``lacuna statistics``), ``lacuna.viz.report.build`` (per-subject report
sections), ``lacuna check fp`` (completeness), and ``lacuna collect``
(group-level TSV aggregation).
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
REGIONS = ["regionA", "regionB", "regionC"]


def write_fingerprint(path, regions=None, values=None, seed=0, extra_cols=None):
    """Write a fingerprint TSV exactly as ``export_parcel_data`` does for
    Fingerprint (fp) results: region/value plus, for the functional lens,
    extra t/z/p columns."""
    regions = REGIONS if regions is None else regions
    rng = np.random.default_rng(seed)
    values = rng.normal(size=len(regions)) if values is None else values
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"region": regions, "value": values})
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
def fp_derivatives(tmp_path):
    """2 subjects with fp fingerprint outputs: one refmap set, two lenses."""
    root = tmp_path / "derivatives"
    for i, sub in enumerate(["sub-01", "sub-02"]):
        anat = root / sub / "anat"
        write_fingerprint(
            anat / f"{sub}_label-lesion_method-fp_refmap-gsp1000_lens-focal_fingerprint.tsv",
            seed=i,
        )
        write_fingerprint(
            anat
            / f"{sub}_label-lesion_method-fp_refmap-gsp1000_lens-functional_desc-temporal_fingerprint.tsv",
            seed=10 + i,
            extra_cols={
                "t": [1.0, -2.0, 0.5],
                "z": [1.1, -2.1, 0.4],
                "p": [0.03, 0.01, 0.6],
            },
        )
    return root


class TestStatisticsDiscovery:
    """discover_features must recognize *_fingerprint.tsv as parcel features."""

    def test_discovers_fp_features(self, fp_derivatives):
        from lacuna.stats.discovery import discover_features

        features = discover_features(fp_derivatives)
        fp_features = [f for f in features if f.analysis == "fp"]
        assert {f.desc for f in fp_features} == {"focal", "functional"}
        for f in fp_features:
            assert f.token == "gsp1000"
            assert f.kind == "parcel"
            assert f.tool == "vectorstats"
            assert f.n_subjects == 2

    def test_overview_lists_fp_features(self, fp_derivatives):
        from lacuna.stats.discovery import discover_features, format_overview

        features = discover_features(fp_derivatives)
        overview = format_overview(features, fp_derivatives)
        assert "fp" in overview
        assert "gsp1000" in overview

    def test_statistics_cli_overview_lists_fp(self, fp_derivatives, capsys):
        from lacuna.cli import main

        result = main(["statistics", str(fp_derivatives)])
        assert result == 0
        captured = capsys.readouterr()
        assert "gsp1000" in captured.out
        assert "fp" in captured.out

    def test_ignores_fingerprint_files_missing_required_entities(self, tmp_path):
        # A fingerprint-suffixed file missing refmap/lens must not crash
        # discovery or be silently treated as a feature.
        from lacuna.stats.discovery import discover_features

        root = tmp_path / "derivatives"
        write_fingerprint(root / "sub-01" / "anat" / "sub-01_label-lesion_fingerprint.tsv")
        features = discover_features(root)
        assert features == []


class TestReportBuild:
    """Per-subject report pages need a folded fingerprint table per set x lens."""

    def test_fp_section_appears_under_fp_analysis_group(self, fp_derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(fp_derivatives)
        html = (fp_derivatives / "reports" / "sub-01_report.html").read_text()
        assert "<h2>fp</h2>" in html
        assert "gsp1000 — focal" in html
        assert "gsp1000 — functional" in html

    def test_fp_table_is_folded_like_roi_tables(self, fp_derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(fp_derivatives)
        html = (fp_derivatives / "reports" / "sub-01_report.html").read_text()
        assert '<details class="roi-fold">' in html
        assert "<summary>gsp1000 — 3 regions (focal)</summary>" in html
        assert "<summary>gsp1000 — 3 regions (functional)</summary>" in html
        assert 'class="parcel-table-wrap"' in html

    def test_fp_table_uses_stat_semantic_signed_sort(self, tmp_path):
        # "stat" semantic ranks rows by |value| (like SNM/afnm stat
        # features), not raw value like the default "load" semantic —
        # confirm a large-magnitude negative value outranks a small
        # positive one.
        from lacuna.viz.report.build import build_reports

        root = tmp_path / "derivatives"
        write_fingerprint(
            root / "sub-01" / "anat" / "sub-01_label-lesion_method-fp_refmap-gsp1000"
            "_lens-focal_fingerprint.tsv",
            regions=["small_pos", "big_neg"],
            values=[0.1, -0.9],
        )
        build_reports(root)
        html = (root / "reports" / "sub-01_report.html").read_text()
        assert html.index("big_neg") < html.index("small_pos")

    def test_fp_table_omits_t_z_p_columns_links_full_tsv(self, fp_derivatives):
        # Deliberate scope decision (see build.py comment): the folded
        # per-subject table stays region/value-only like every other
        # feature; t/z/p are reference-only, reachable via the TSV link.
        from lacuna.viz.report.build import build_reports

        build_reports(fp_derivatives)
        html = (fp_derivatives / "reports" / "sub-01_report.html").read_text()
        assert "full data in" in html
        assert "fingerprint.tsv" in html


class TestCheckFp:
    """lacuna check fp must find subjects missing fingerprint outputs."""

    def test_check_fp_finds_missing_subjects(self, tmp_path, capsys):
        from lacuna.cli import main

        bids_dir = tmp_path / "bids"
        output_dir = tmp_path / "derivatives"
        for sub in ["sub-01", "sub-02"]:
            write_mask(bids_dir / sub / "anat" / f"{sub}_label-lesion_mask.nii.gz")
        # only sub-01 has an fp output; sub-02 is missing
        write_fingerprint(
            output_dir
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-fp_refmap-gsp1000_lens-focal_fingerprint.tsv"
        )

        result = main(["check", "fp", str(bids_dir), str(output_dir), "--quiet"])
        captured = capsys.readouterr()
        assert result != 0
        assert "02" in captured.out
        assert "01" not in captured.out.split()

    def test_check_fp_complete_when_all_subjects_present(self, tmp_path):
        from lacuna.cli import main

        bids_dir = tmp_path / "bids"
        output_dir = tmp_path / "derivatives"
        for sub in ["sub-01", "sub-02"]:
            write_mask(bids_dir / sub / "anat" / f"{sub}_label-lesion_mask.nii.gz")
            write_fingerprint(
                output_dir
                / sub
                / "anat"
                / f"{sub}_label-lesion_method-fp_refmap-gsp1000_lens-focal_fingerprint.tsv"
            )

        result = main(["check", "fp", str(bids_dir), str(output_dir), "--quiet"])
        assert result == 0


class TestCollect:
    """lacuna collect must aggregate fingerprint TSVs into group tables."""

    def test_aggregate_parcelstats_picks_up_fingerprint_files(self, fp_derivatives):
        from lacuna.io.bids import aggregate_parcelstats

        result = aggregate_parcelstats(fp_derivatives, progress=False)
        # two output types: refmap-gsp1000_lens-focal and
        # refmap-gsp1000_lens-functional_desc-temporal
        fp_keys = [k for k in result if "method-fp" in k]
        assert len(fp_keys) == 2
        for key in fp_keys:
            df = pd.read_csv(result[key], sep="\t")
            assert len(df) == 2  # both subjects
            assert "regionA" in df.columns

    def test_collect_cli_aggregates_fingerprint_files(self, fp_derivatives):
        from lacuna.cli import main

        result = main(["collect", str(fp_derivatives)])
        assert result == 0
        group_files = list(fp_derivatives.glob("group_*method-fp*.tsv"))
        assert len(group_files) == 2

    def test_analysis_filter_fp_selects_only_fingerprint_files(self, tmp_path):
        from lacuna.io.bids import aggregate_parcelstats

        derivatives_dir = tmp_path / "lacuna"
        for sub in ["sub-01", "sub-02"]:
            anat = derivatives_dir / sub / "anat"
            write_fingerprint(
                anat / f"{sub}_label-lesion_method-fp_refmap-gsp1000_lens-focal_fingerprint.tsv"
            )
            pd.DataFrame({"region": ["A"], "value": [0.5]}).to_csv(
                anat / f"{sub}_label-lesion_method-fd_atlas-jhu_parcelstats.tsv",
                sep="\t",
                index=False,
            )

        result = aggregate_parcelstats(
            derivatives_dir, analysis_filter="fp", progress=False, overwrite=True
        )
        assert len(result) == 1
        assert "method-fp" in list(result)[0]
