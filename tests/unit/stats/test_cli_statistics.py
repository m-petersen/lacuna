"""End-to-end CLI tests for `lacuna statistics` (no MRtrix needed)."""

import json

import pandas as pd
import pytest

from lacuna.cli.main import main

from .conftest import write_nifti


class TestOverviewMode:
    def test_bare_invocation_prints_table(self, synth_derivatives, capsys):
        exit_code = main(["statistics", str(synth_derivatives)])
        assert exit_code == 0
        out = capsys.readouterr().out
        assert "tmap" in out
        assert "vectorstats" not in out
        assert "mrclusterstats" not in out

    def test_missing_dir_errors(self, tmp_path, capsys):
        exit_code = main(["statistics", str(tmp_path / "nope")])
        assert exit_code == 1
        assert "not found" in capsys.readouterr().err


class TestArgumentValidation:
    def test_analysis_without_feature_errors(self, synth_derivatives, capsys):
        exit_code = main(["statistics", str(synth_derivatives), "fnm"])
        assert exit_code == 1
        captured = capsys.readouterr()
        assert "feature" in captured.err.lower()
        assert "tmap" in captured.out  # overview shown to help

    def test_missing_design_errors(self, synth_derivatives, tmp_path, capsys):
        exit_code = main(
            ["statistics", str(synth_derivatives), "fnm", "tmap", str(tmp_path / "out")]
        )
        assert exit_code == 1
        assert "--design" in capsys.readouterr().err

    def test_unknown_feature_shows_overview(
        self, synth_derivatives, design_tsv, contrasts_txt, tmp_path, capsys
    ):
        exit_code = main(
            [
                "statistics",
                str(synth_derivatives),
                "fnm",
                "nosuchmap",
                str(tmp_path / "out"),
                "--design",
                str(design_tsv),
                "--contrasts",
                str(contrasts_txt),
            ]
        )
        assert exit_code == 1
        captured = capsys.readouterr()
        assert "nosuchmap" in captured.err
        assert "tmap" in captured.out

    def test_ambiguous_measure_requires_atlas_flag(
        self, two_atlas_derivatives, design_tsv, contrasts_txt, tmp_path, capsys
    ):
        # damagepct exists for atlasA and atlasB -> needs --atlas
        exit_code = main(
            [
                "statistics",
                str(two_atlas_derivatives),
                "fd",
                "damagepct",
                str(tmp_path / "out"),
                "--design",
                str(design_tsv),
                "--contrasts",
                str(contrasts_txt),
                "--prepare-only",
            ]
        )
        assert exit_code == 1
        err = capsys.readouterr().err
        assert "--atlas" in err
        assert "atlasA" in err and "atlasB" in err

    def test_atlas_rejected_for_ntp(self, synth_derivatives, design_tsv, contrasts_txt, tmp_path):
        exit_code = main(
            [
                "statistics",
                str(synth_derivatives),
                "ntp",
                "functional",
                str(tmp_path / "out"),
                "--design",
                str(design_tsv),
                "--contrasts",
                str(contrasts_txt),
                "--atlas",
                "testatlas",
            ]
        )
        assert exit_code == 1

    def test_refmap_flag_no_longer_exists(
        self, synth_derivatives, design_tsv, contrasts_txt, tmp_path
    ):
        # ntp runs against one reference-map set, so there is nothing to select
        with pytest.raises(SystemExit):
            main(
                [
                    "statistics",
                    str(synth_derivatives),
                    "ntp",
                    "focal",
                    str(tmp_path / "out"),
                    "--design",
                    str(design_tsv),
                    "--contrasts",
                    str(contrasts_txt),
                    "--refmap",
                    "gsp1000",
                ]
            )

    def test_atlas_rejected_for_voxel_feature(
        self, synth_derivatives, design_tsv, contrasts_txt, tmp_path, capsys
    ):
        exit_code = main(
            [
                "statistics",
                str(synth_derivatives),
                "fnm",
                "tmap",
                str(tmp_path / "out"),
                "--design",
                str(design_tsv),
                "--contrasts",
                str(contrasts_txt),
                "--atlas",
                "testatlas",
            ]
        )
        assert exit_code == 1
        assert "--atlas" in capsys.readouterr().err


class TestPrepareOnly:
    def test_parcel_prepare_only(
        self, synth_derivatives, design_tsv, contrasts_txt, tmp_path, capsys
    ):
        out = tmp_path / "stats_out"
        exit_code = main(
            [
                "statistics",
                str(synth_derivatives),
                "fd",
                "testatlas",
                str(out),
                "--design",
                str(design_tsv),
                "--contrasts",
                str(contrasts_txt),
                "--nshuffles",
                "100",
                "--prepare-only",
            ]
        )
        assert exit_code == 0
        assert (out / "command.sh").is_file()
        assert (out / "data" / "sub-01.txt").is_file()
        assert "command.sh" in capsys.readouterr().out

    def test_voxel_prepare_only_with_mask(
        self, synth_derivatives, design_tsv, contrasts_txt, tmp_path
    ):
        mask = write_nifti(tmp_path / "mask.nii.gz", seed=99)
        out = tmp_path / "stats_out"
        exit_code = main(
            [
                "statistics",
                str(synth_derivatives),
                "fnm",
                "tmap",
                str(out),
                "--design",
                str(design_tsv),
                "--contrasts",
                str(contrasts_txt),
                "--mask",
                str(mask),
                "--prepare-only",
            ]
        )
        assert exit_code == 0
        script = (out / "command.sh").read_text()
        assert "mrclusterstats" in script

    def test_measure_token_selects_afnm_feature(
        self, synth_derivatives, design_tsv, contrasts_txt, tmp_path
    ):
        # one atlas only, so the measure alone is enough — no qualifier
        out = tmp_path / "stats_out"
        exit_code = main(
            [
                "statistics",
                str(synth_derivatives),
                "afnm",
                "afnmstatistics",
                str(out),
                "--design",
                str(design_tsv),
                "--contrasts",
                str(contrasts_txt),
                "--prepare-only",
            ]
        )
        assert exit_code == 0

    def test_atlas_flag_disambiguates(self, two_atlas_derivatives, contrasts_txt, tmp_path):
        design_path = tmp_path / "d.tsv"
        pd.DataFrame(
            {"participant_id": ["sub-01", "sub-02"], "intercept": [1, 1], "group": [0, 1]}
        ).to_csv(design_path, sep="\t", index=False)

        out = tmp_path / "stats_out"
        exit_code = main(
            [
                "statistics",
                str(two_atlas_derivatives),
                "fd",
                "damagepct",
                str(out),
                "--design",
                str(design_path),
                "--contrasts",
                str(contrasts_txt),
                "--atlas",
                "atlasB",
                "--prepare-only",
            ]
        )
        assert exit_code == 0
        prov = json.loads((out / "provenance.json").read_text())
        assert prov["feature"] == "damagepct"
        assert prov["atlas"] == "atlasB"
        assert all("atlas-atlasB" in p for p in prov["source_files"].values())

    def test_mask_rejected_for_parcel(
        self, synth_derivatives, design_tsv, contrasts_txt, tmp_path, capsys
    ):
        mask = write_nifti(tmp_path / "mask.nii.gz", seed=99)
        exit_code = main(
            [
                "statistics",
                str(synth_derivatives),
                "fd",
                "testatlas",
                str(tmp_path / "out"),
                "--design",
                str(design_tsv),
                "--contrasts",
                str(contrasts_txt),
                "--mask",
                str(mask),
                "--prepare-only",
            ]
        )
        assert exit_code == 1
        assert "--mask" in capsys.readouterr().err

    def test_missing_subject_lists_and_hints(
        self, synth_derivatives, design_tsv, contrasts_txt, tmp_path, capsys
    ):
        mask = write_nifti(tmp_path / "mask.nii.gz", seed=99)
        exit_code = main(
            [
                "statistics",
                str(synth_derivatives),
                "snm",
                "disconnectionpct",
                str(tmp_path / "out"),
                "--design",
                str(design_tsv),
                "--contrasts",
                str(contrasts_txt),
                "--mask",
                str(mask),
                "--prepare-only",
            ]
        )
        assert exit_code == 1
        err = capsys.readouterr().err
        assert "sub-03" in err
        assert "lacuna check snm" in err


class TestExecuteAndNotes:
    def test_execute_flags_plumbed(
        self, synth_derivatives, design_tsv, contrasts_txt, tmp_path, monkeypatch
    ):
        recorded = {}

        def fake_run_scaffold(scaffold_dir, *, verbose=False, force=False):
            recorded["scaffold_dir"] = scaffold_dir
            recorded["verbose"] = verbose
            recorded["force"] = force

        monkeypatch.setattr("lacuna.stats.runner.run_scaffold", fake_run_scaffold)

        out = tmp_path / "stats_out"
        exit_code = main(
            [
                "statistics",
                str(synth_derivatives),
                "fd",
                "testatlas",
                str(out),
                "--design",
                str(design_tsv),
                "--contrasts",
                str(contrasts_txt),
                "--overwrite",
                "-v",
            ]
        )
        assert exit_code == 0
        assert recorded["force"] is True
        assert recorded["verbose"] is True

    def test_excluded_subjects_note(self, synth_derivatives, contrasts_txt, tmp_path, capsys):
        # Design covers only sub-01/sub-02; fd testatlas has outputs for all 3.
        design_path = tmp_path / "design_two.tsv"
        pd.DataFrame(
            {
                "participant_id": ["sub-01", "sub-02"],
                "intercept": [1, 1],
                "group": [0, 1],
            }
        ).to_csv(design_path, sep="\t", index=False)

        out = tmp_path / "stats_out"
        exit_code = main(
            [
                "statistics",
                str(synth_derivatives),
                "fd",
                "testatlas",
                str(out),
                "--design",
                str(design_path),
                "--contrasts",
                str(contrasts_txt),
                "--prepare-only",
            ]
        )
        assert exit_code == 0
        captured_out = capsys.readouterr().out
        assert "excluded" in captured_out
        assert "sub-03" in captured_out
