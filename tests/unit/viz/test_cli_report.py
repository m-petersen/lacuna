"""CLI tests for `lacuna report`.

Uses the `derivatives`/`stats_scaffold` fixtures from tests/unit/viz/conftest.py
(moved there in Task 7 Step 1).
"""

from lacuna.cli.main import main

from .conftest import write_nifti, write_parcelstats


class TestReportCommand:
    def test_generates_reports(self, derivatives, capsys):
        exit_code = main(["report", str(derivatives)])
        assert exit_code == 0
        assert (derivatives / "reports" / "index.html").is_file()
        out = capsys.readouterr().out
        assert "reports" in out

    def test_warnings_reported_but_exit_zero(self, derivatives, capsys):
        # A section-level failure (here: a corrupt NIfTI) prints a "note:"
        # line but the command still exits 0.
        bad_file = next((derivatives / "sub-01").rglob("*_statmap.nii.gz"))
        bad_file.write_bytes(b"not a real nifti file")
        exit_code = main(["report", str(derivatives)])
        assert exit_code == 0
        assert "note:" in capsys.readouterr().out

    def test_missing_dir_errors(self, tmp_path, capsys):
        exit_code = main(["report", str(tmp_path / "nope")])
        assert exit_code == 1
        assert "Error" in capsys.readouterr().err

    def test_bundle_flag(self, derivatives):
        exit_code = main(["report", str(derivatives), "--bundle"])
        assert exit_code == 0
        assert list((derivatives / "reports").glob("*_report.bundle.html"))

    def test_pure_skip_notes_suggest_overwrite_not_rerun(self, derivatives, capsys):
        main(["report", str(derivatives)])
        capsys.readouterr()  # discard first run's output

        exit_code = main(["report", str(derivatives)])
        assert exit_code == 0
        out = capsys.readouterr().out
        assert "already exists, skipped" in out
        assert "Use --overwrite to rebuild existing pages." in out
        assert "rerun after fixing the noted issues" not in out


class TestBidsDirFallback:
    """`--bids-dir` rescues the lesion section for derivatives trees that
    have no mask copy (e.g. produced with `lacuna run --no-lesion-copy`)."""

    def test_bids_dir_recovers_lesion_section(self, tmp_path):
        derivatives = tmp_path / "derivatives"
        anat = derivatives / "sub-01" / "anat"
        write_parcelstats(anat / "sub-01_atlas-testatlas_method-fd_parcelstats.tsv")
        # no lesion mask copy in derivatives

        bids_dir = tmp_path / "bids"
        write_nifti(bids_dir / "sub-01" / "anat" / "sub-01_space-MNI152NLin6Asym_mask.nii.gz")

        exit_code = main(["report", str(derivatives), "--bids-dir", str(bids_dir)])
        assert exit_code == 0
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        assert "<h2>Lesion</h2>" in html

    def test_missing_mask_without_bids_dir_has_no_lesion_section(self, tmp_path):
        derivatives = tmp_path / "derivatives"
        anat = derivatives / "sub-01" / "anat"
        write_parcelstats(anat / "sub-01_atlas-testatlas_method-fd_parcelstats.tsv")
        # no lesion mask copy anywhere, and no --bids-dir

        exit_code = main(["report", str(derivatives)])
        assert exit_code == 0
        html = (derivatives / "reports" / "sub-01_report.html").read_text()
        assert "<h2>Lesion</h2>" not in html
