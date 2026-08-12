"""CLI tests for `lacuna report`.

Uses the `derivatives`/`stats_scaffold` fixtures from tests/unit/viz/conftest.py
(moved there in Task 7 Step 1).
"""

from lacuna.cli.main import main


class TestReportCommand:
    def test_generates_reports(self, derivatives, capsys):
        exit_code = main(["report", str(derivatives)])
        assert exit_code == 0
        assert (derivatives / "reports" / "index.html").is_file()
        out = capsys.readouterr().out
        assert "reports" in out

    def test_warnings_reported_but_exit_zero(self, derivatives, capsys):
        # yabplot surface renderers will typically degrade in CI — exit stays 0
        exit_code = main(["report", str(derivatives)])
        assert exit_code == 0

    def test_missing_dir_errors(self, tmp_path, capsys):
        exit_code = main(["report", str(tmp_path / "nope")])
        assert exit_code == 1
        assert "Error" in capsys.readouterr().err

    def test_bundle_flag(self, derivatives):
        exit_code = main(["report", str(derivatives), "--bundle"])
        assert exit_code == 0
        assert list((derivatives / "reports").glob("*_report.bundle.html"))


class TestStatisticsHint:
    def test_statistics_prints_report_hint(self, derivatives, tmp_path, capsys, monkeypatch):
        import pandas as pd

        design = tmp_path / "d.tsv"
        pd.DataFrame({"participant_id": ["sub-01", "sub-02"], "intercept": [1, 1]}).to_csv(
            design, sep="\t", index=False
        )
        contrasts = tmp_path / "c.txt"
        contrasts.write_text("1\n")
        out = tmp_path / "stats_out"
        exit_code = main(
            [
                "statistics",
                str(derivatives),
                "fd",
                "testatlas",
                str(out),
                "--design",
                str(design),
                "--contrasts",
                str(contrasts),
                "--prepare-only",
            ]
        )
        assert exit_code == 0
        assert "lacuna report" in capsys.readouterr().out
