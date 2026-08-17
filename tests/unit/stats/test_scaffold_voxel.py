"""Tests for voxel (mrclusterstats) scaffold construction."""

import json
from pathlib import Path

import numpy as np
import pytest

from lacuna.stats.design import load_design
from lacuna.stats.discovery import discover_features
from lacuna.stats.errors import StatisticsError
from lacuna.stats.scaffold import build_command, build_scaffold, resolve_inputs

from .conftest import write_nifti


@pytest.fixture
def voxel_setup(synth_derivatives, design_tsv, contrasts_txt, tmp_path):
    feature = next(
        f for f in discover_features(synth_derivatives) if (f.analysis, f.token) == ("fnm", "tmap")
    )
    design = load_design(design_tsv)
    inputs = resolve_inputs(feature, design)
    mask = write_nifti(tmp_path / "mask.nii.gz", seed=99)
    out = tmp_path / "stats_out"
    return feature, design, inputs, contrasts_txt, mask, out


class TestBuildCommand:
    def test_relative_mrclusterstats(self):
        cmd = build_command("mrclusterstats", nshuffles=100)
        assert cmd == [
            "mrclusterstats",
            "input_files.txt",
            "design_matrix.txt",
            "contrasts.txt",
            "mask.nii.gz",
            "results/",
            "-nshuffles",
            "100",
        ]

    def test_vectorstats_has_no_mask(self):
        cmd = build_command("vectorstats")
        assert "mask.nii.gz" not in cmd
        assert cmd[-1] == "results/"

    def test_output_prefix_keeps_trailing_slash_absolute(self, tmp_path):
        cmd = build_command("vectorstats", scaffold_dir=tmp_path)
        assert cmd[-1] == f"{tmp_path}/results/"

    def test_all_options(self):
        cmd = build_command(
            "mrclusterstats",
            nshuffles=100,
            nthreads=4,
            threshold=3.1,
            extra_args="-ftests f.txt -strong",
            force=True,
        )
        assert ["-nshuffles", "100"] == cmd[cmd.index("-nshuffles") : cmd.index("-nshuffles") + 2]
        assert ["-nthreads", "4"] == cmd[cmd.index("-nthreads") : cmd.index("-nthreads") + 2]
        assert ["-threshold", "3.1"] == cmd[cmd.index("-threshold") : cmd.index("-threshold") + 2]
        assert "-force" in cmd
        assert ["-ftests", "f.txt"] == cmd[cmd.index("-ftests") : cmd.index("-ftests") + 2]
        assert "-strong" in cmd


class TestBuildScaffoldVoxel:
    def test_creates_all_files(self, voxel_setup):
        feature, design, inputs, contrasts, mask, out = voxel_setup
        result = build_scaffold(
            feature, design, inputs, contrasts, out, mask_path=mask, nshuffles=100
        )
        assert result.tool == "mrclusterstats"
        assert (out / "input_files.txt").is_file()
        assert (out / "design_matrix.txt").is_file()
        assert (out / "contrasts.txt").is_file()
        assert (out / "mask.nii.gz").is_file()
        assert (out / "command.sh").is_file()
        assert (out / "provenance.json").is_file()
        assert (out / "results").is_dir()

    def test_input_files_relative_in_design_order(self, voxel_setup):
        # entries are relative to output_dir (not absolute): MRtrix 3.0.3
        # naively prepends the list file's directory to every entry, so an
        # absolute entry there resolves to a bogus double path.
        feature, design, inputs, contrasts, mask, out = voxel_setup
        build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask)
        lines = (out / "input_files.txt").read_text().strip().splitlines()
        assert len(lines) == 3
        assert all(not Path(line).is_absolute() for line in lines)
        for line, (_, src) in zip(lines, inputs, strict=True):
            assert (out / line).resolve() == src.resolve()
        assert "sub-01" in lines[0] and "sub-03" in lines[2]

    def test_design_matrix_numeric(self, voxel_setup):
        feature, design, inputs, contrasts, mask, out = voxel_setup
        build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask)
        matrix = np.loadtxt(out / "design_matrix.txt", ndmin=2)
        assert matrix.shape == (3, 2)
        np.testing.assert_allclose(matrix, design.matrix)

    def test_command_sh_executable_and_correct(self, voxel_setup):
        feature, design, inputs, contrasts, mask, out = voxel_setup
        build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask, nshuffles=100)
        script = (out / "command.sh").read_text()
        assert "mrclusterstats input_files.txt design_matrix.txt contrasts.txt" in script
        assert "results/" in script
        assert "-nshuffles 100" in script
        assert (out / "command.sh").stat().st_mode & 0o111

    def test_command_sh_converts_mif_to_nifti(self, voxel_setup):
        # mrclusterstats hardcodes .mif output names; command.sh must
        # post-convert to .nii.gz so prepare-only/HPC runs also end up
        # with NIfTI outputs.
        feature, design, inputs, contrasts, mask, out = voxel_setup
        build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask, nshuffles=100)
        script = (out / "command.sh").read_text()
        assert "mrconvert" in script
        assert "nullglob" in script

    def test_provenance_content(self, voxel_setup):
        feature, design, inputs, contrasts, mask, out = voxel_setup
        build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask, nshuffles=100)
        prov = json.loads((out / "provenance.json").read_text())
        assert prov["analysis"] == "fnm"
        assert prov["feature"] == "tmap"
        assert prov["tool"] == "mrclusterstats"
        assert prov["subjects"] == ["sub-01", "sub-02", "sub-03"]
        assert prov["options"]["nshuffles"] == 100
        assert "lacuna_version" in prov

    def test_mask_required_for_voxel(self, voxel_setup, monkeypatch):
        """With no bundled mask available either, voxel stats demand --mask.

        The fixture inputs are ``space-MNI152NLin6Asym`` at 2mm, which IS a
        registered brain mask -- so leaving ``load_brain_mask`` unpatched makes
        this download the real asset from OSF. Stub it out (as
        ``test_resolve_mask.py`` does) to keep the assertion about scaffold
        validation rather than about the network.
        """

        def no_bundled_mask(space, resolution, **kwargs):
            raise KeyError(space)

        monkeypatch.setattr("lacuna.assets.masks.loader.load_brain_mask", no_bundled_mask)

        feature, design, inputs, contrasts, _, out = voxel_setup
        with pytest.raises(StatisticsError, match="mask"):
            build_scaffold(feature, design, inputs, contrasts, out, mask_path=None)

    def test_grid_mismatch_raises(self, voxel_setup):
        feature, design, inputs, contrasts, mask, out = voxel_setup
        # corrupt one input with a different shape
        bad = inputs[1][1]
        write_nifti(bad, seed=1, shape=(4, 4, 4))
        with pytest.raises(StatisticsError, match="grid|shape|affine"):
            build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask)

    def test_mask_grid_mismatch_raises(self, voxel_setup, tmp_path):
        feature, design, inputs, contrasts, mask, out = voxel_setup
        bad_mask = write_nifti(tmp_path / "bad_mask.nii.gz", seed=99, shape=(4, 4, 4))
        with pytest.raises(StatisticsError, match="grid|shape|affine"):
            build_scaffold(feature, design, inputs, contrasts, out, mask_path=bad_mask)

    def test_corrupt_provenance_raises(self, voxel_setup):
        feature, design, inputs, contrasts, mask, out = voxel_setup
        build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask)
        (out / "provenance.json").write_text("not valid json {{{")
        with pytest.raises(StatisticsError, match="overwrite"):
            build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask)

    def test_overwrite_clears_stale_results(self, voxel_setup):
        feature, design, inputs, contrasts, mask, out = voxel_setup
        build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask)
        stale = out / "results" / "stale_output.txt"
        stale.write_text("old result")
        build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask, overwrite=True)
        assert not stale.exists()

    def test_overwrite_clears_stale_cross_kind_artifacts(
        self, synth_derivatives, design_tsv, contrasts_txt, tmp_path
    ):
        out = tmp_path / "stats_out"
        design = load_design(design_tsv)

        parcel_feature = next(
            f
            for f in discover_features(synth_derivatives)
            if (f.analysis, f.token, f.desc) == ("fd", "testatlas", None)
        )
        parcel_inputs = resolve_inputs(parcel_feature, design)
        build_scaffold(parcel_feature, design, parcel_inputs, contrasts_txt, out)
        assert (out / "data").is_dir()
        assert (out / "elements.tsv").is_file()

        voxel_feature = next(
            f
            for f in discover_features(synth_derivatives)
            if (f.analysis, f.token) == ("fnm", "tmap")
        )
        voxel_inputs = resolve_inputs(voxel_feature, design)
        mask = write_nifti(tmp_path / "mask.nii.gz", seed=99)
        build_scaffold(
            voxel_feature, design, voxel_inputs, contrasts_txt, out, mask_path=mask, overwrite=True
        )
        assert not (out / "data").exists()
        assert not (out / "elements.tsv").exists()
        assert (out / "mask.nii.gz").is_file()

    def test_rerun_consistent_ok_inconsistent_raises(self, voxel_setup, tmp_path):
        feature, design, inputs, contrasts, mask, out = voxel_setup
        build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask)
        # same inputs → fine
        build_scaffold(feature, design, inputs, contrasts, out, mask_path=mask)
        # different subject set → error without overwrite
        import pandas as pd

        from lacuna.stats.design import load_design as _ld

        d2 = tmp_path / "d2.tsv"
        pd.DataFrame({"participant_id": ["sub-01", "sub-02"], "intercept": [1, 1]}).to_csv(
            d2, sep="\t", index=False
        )
        design2 = _ld(d2)
        inputs2 = inputs[:2]
        with pytest.raises(StatisticsError, match="overwrite"):
            build_scaffold(feature, design2, inputs2, contrasts, out, mask_path=mask)
        # with overwrite → rebuilt
        build_scaffold(feature, design2, inputs2, contrasts, out, mask_path=mask, overwrite=True)
        lines = (out / "input_files.txt").read_text().strip().splitlines()
        assert len(lines) == 2
