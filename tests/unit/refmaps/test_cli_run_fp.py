"""Tests for `lacuna run fp` (CLI parser, construction wiring, BIDS export naming).

Fixture patterns mirror ``tests/unit/cli/test_lesion_mask_export.py`` (BIDS
tree) and ``tests/unit/refmaps/test_fingerprint_analysis.py`` (synthetic
reference-map set). The end-to-end path uses the focal lens only, which
needs nothing beyond a prepared reference-map set (no connectome/tractogram
products), keeping the test fast.
"""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lacuna.refmaps.store import save_set
from lacuna.refmaps.types import ReferenceMapSet

SPACE = "MNI152NLin6Asym"
AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
SHAPE = (8, 8, 8)


def _make_bids_dataset(root, subjects=("sub-01",)):
    root.mkdir(parents=True, exist_ok=True)
    desc = {"Name": "Test", "BIDSVersion": "1.6.0", "DatasetType": "raw"}
    (root / "dataset_description.json").write_text(json.dumps(desc))

    for sub in subjects:
        sub_dir = root / sub / "anat"
        sub_dir.mkdir(parents=True)
        data = np.zeros(SHAPE, dtype=np.uint8)
        data[0:2, 0:2, 0:2] = 1
        nib.save(nib.Nifti1Image(data, AFFINE), sub_dir / f"{sub}_desc-lesion_mask.nii.gz")
    return root


def _make_refset(name: str = "testset") -> ReferenceMapSet:
    rng = np.random.default_rng(0)
    maps = {}
    for target in ("A", "B"):
        vals = rng.standard_normal(SHAPE).astype(np.float32)
        maps[target] = nib.Nifti1Image(vals, AFFINE)
    return ReferenceMapSet(name=name, maps=maps, space=SPACE, resolution=2.0, domain="custom")


@pytest.fixture
def bids_root(tmp_path):
    return _make_bids_dataset(tmp_path / "bids")


@pytest.fixture
def refmaps_dir(tmp_path):
    root = tmp_path / "refmaps"
    save_set(_make_refset(), root / "sets" / "testset")
    return root


# ----------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------


class TestParser:
    def test_requires_refmaps_dir(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["run", "fp", "/tmp/in", "/tmp/out"])

    def test_parses_shared_and_fp_args(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "fp",
                "/tmp/in",
                "/tmp/out",
                "--refmaps-dir",
                "/tmp/refmaps",
                "--reference-maps",
                "nt",
                "custom",
                "--lenses",
                "focal",
                "structural",
                "--connectome-path",
                "/tmp/connectome.h5",
                "--tractogram-path",
                "/tmp/tracto.tck",
                "--participant-label",
                "01",
                "--mask-space",
                "MNI152NLin6Asym",
                "--overwrite",
                "-v",
            ]
        )
        assert args.analysis == "fp"
        assert str(args.refmaps_dir) == "/tmp/refmaps"
        assert args.reference_maps == ["nt", "custom"]
        assert args.lenses == ["focal", "structural"]
        assert str(args.connectome_path) == "/tmp/connectome.h5"
        assert str(args.tractogram_path) == "/tmp/tracto.tck"
        assert args.participant_label == ["01"]
        assert args.mask_space == "MNI152NLin6Asym"
        assert args.overwrite is True
        assert args.verbose_count == 1

    def test_lenses_choices_validated(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "run",
                    "fp",
                    "/tmp/in",
                    "/tmp/out",
                    "--refmaps-dir",
                    "/tmp/refmaps",
                    "--lenses",
                    "bogus",
                ]
            )

    def test_fingerprint_alias(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "fingerprint",
                "/tmp/in",
                "/tmp/out",
                "--refmaps-dir",
                "/tmp/refmaps",
            ]
        )
        assert args.analysis == "fingerprint"

    def test_optional_args_default_none(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(
            ["run", "fp", "/tmp/in", "/tmp/out", "--refmaps-dir", "/tmp/refmaps"]
        )
        assert args.reference_maps is None
        assert args.lenses is None
        assert args.connectome_path is None
        assert args.tractogram_path is None
        # Shared run + performance args are present
        assert args.nprocs == -1
        assert args.batch_size == -1
        assert args.overwrite is False


# ----------------------------------------------------------------------
# RunConfig construction wiring
# ----------------------------------------------------------------------


class TestRunConfigWiring:
    def test_analysis_options_carry_fp_kwargs(self, tmp_path):
        from lacuna.cli.main import RunConfig
        from lacuna.cli.parser import build_parser

        refmaps = tmp_path / "refmaps"
        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "fp",
                str(tmp_path),
                str(tmp_path),
                "--refmaps-dir",
                str(refmaps),
                "--reference-maps",
                "nt",
                "--lenses",
                "focal",
            ]
        )
        config = RunConfig.from_args(args)
        assert config.analysis_options["refmaps_dir"] == refmaps
        assert config.analysis_options["sets"] == ["nt"]
        assert config.analysis_options["lenses"] == ["focal"]
        # Must NOT be routed through the FNM/SNM connectome-registration path.
        assert "_connectome_path" not in config.analysis_options

    def test_connectome_and_tractogram_pass_through_directly(self, tmp_path):
        from lacuna.cli.main import RunConfig
        from lacuna.cli.parser import build_parser

        refmaps = tmp_path / "refmaps"
        connectome = tmp_path / "connectome.h5"
        tractogram = tmp_path / "tracto.tck"
        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "fp",
                str(tmp_path),
                str(tmp_path),
                "--refmaps-dir",
                str(refmaps),
                "--connectome-path",
                str(connectome),
                "--tractogram-path",
                str(tractogram),
            ]
        )
        config = RunConfig.from_args(args)
        assert config.analysis_options["connectome_path"] == connectome
        assert config.analysis_options["tractogram_path"] == tractogram
        assert "_connectome_path" not in config.analysis_options
        assert "sets" not in config.analysis_options
        assert "lenses" not in config.analysis_options


# ----------------------------------------------------------------------
# End-to-end export naming
# ----------------------------------------------------------------------


class TestEndToEndExport:
    @pytest.mark.fast
    def test_run_fp_exports_expected_filename_and_columns(self, bids_root, refmaps_dir, tmp_path):
        from lacuna.cli.main import main

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "fp",
                str(bids_root),
                str(output_dir),
                "--refmaps-dir",
                str(refmaps_dir),
                "--mask-space",
                SPACE,
                "--lenses",
                "focal",
            ]
        )
        assert result == 0

        expected = (
            output_dir
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-fp_refmap-testset_lens-focal_fingerprint.tsv"
        )
        assert expected.exists(), sorted(p.name for p in output_dir.rglob("*"))

        df = pd.read_csv(expected, sep="\t")
        assert list(df.columns[:2]) == ["region", "value"]
        assert set(df["region"]) == {"A", "B"}
        assert df["value"].map(lambda v: np.isfinite(v)).all()

        sidecar = expected.with_suffix(".json")
        assert sidecar.exists()
        sidecar_data = json.loads(sidecar.read_text())
        assert sidecar_data["Metadata"]["set"] == "testset"
        assert sidecar_data["Metadata"]["lens"] == "focal"

    @pytest.mark.fast
    def test_lenses_focal_restricts_to_focal_output(self, bids_root, refmaps_dir, tmp_path):
        from lacuna.cli.main import main

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "fp",
                str(bids_root),
                str(output_dir),
                "--refmaps-dir",
                str(refmaps_dir),
                "--mask-space",
                SPACE,
                "--lenses",
                "focal",
            ]
        )
        assert result == 0
        fingerprint_files = list(output_dir.rglob("*_fingerprint.tsv"))
        assert len(fingerprint_files) == 1
        assert "lens-focal" in fingerprint_files[0].name

    @pytest.mark.fast
    def test_lenses_structural_without_tractogram_fails(self, bids_root, refmaps_dir, tmp_path):
        """Explicitly requesting a lens whose input/product is missing must
        hard-fail (Fingerprint's actionable-error contract), proving --lenses
        is actually threaded through to the analysis constructor."""
        from lacuna.cli.main import main

        output_dir = tmp_path / "output"
        result = main(
            [
                "run",
                "fp",
                str(bids_root),
                str(output_dir),
                "--refmaps-dir",
                str(refmaps_dir),
                "--mask-space",
                SPACE,
                "--lenses",
                "structural",
            ]
        )
        assert result != 0
        assert not list(output_dir.rglob("*_fingerprint.tsv"))


# ----------------------------------------------------------------------
# Extra t/z/p columns (functional lens) — unit-level export test
# ----------------------------------------------------------------------


class TestFunctionalExtraColumns:
    def test_functional_extras_added_as_columns(self, tmp_path):
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_parcel_data

        result = ParcelData(
            name="fingerprint_testset_functional",
            data={"A": 0.5, "B": -0.2},
            region_labels=["A", "B"],
            aggregation_method="mean",
            metadata={
                "set": "testset",
                "lens": "functional",
                "method": "temporal",
                "t": {"A": 2.1, "B": -1.0},
                "z": {"A": 2.0, "B": -0.9},
                "p": {"A": 0.03, "B": 0.4},
                "n_subjects": 12,
            },
        )
        tsv_path = export_parcel_data(
            result,
            tmp_path,
            subject_id="sub-01",
            desc="method-fp_refmap-testset_lens-functional_fingerprint",
        )
        df = pd.read_csv(tsv_path, sep="\t")
        assert list(df.columns) == ["region", "value", "t", "z", "p"]
        assert df.loc[df["region"] == "A", "t"].item() == pytest.approx(2.1)
        assert df.loc[df["region"] == "B", "p"].item() == pytest.approx(0.4)

    def test_focal_result_has_no_extra_columns(self, tmp_path):
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_parcel_data

        result = ParcelData(
            name="fingerprint_testset_focal",
            data={"A": 0.5, "B": -0.2},
            region_labels=["A", "B"],
            aggregation_method="mean",
            metadata={"set": "testset", "lens": "focal", "method": "mean"},
        )
        tsv_path = export_parcel_data(result, tmp_path, subject_id="sub-01", desc="fp-focal")
        df = pd.read_csv(tsv_path, sep="\t")
        assert list(df.columns) == ["region", "value"]

    def test_non_fingerprint_result_unaffected_by_extras_logic(self, tmp_path):
        """A ParcelData without set/lens metadata (e.g. FocalDamage output)
        must never pick up t/z/p columns even if such keys happen to exist."""
        from lacuna.core.data_types import ParcelData
        from lacuna.io.bids import export_parcel_data

        result = ParcelData(
            name="damage_scores",
            data={"A": 0.5, "B": -0.2},
            metadata={"t": {"A": 1.0, "B": 2.0}},
        )
        tsv_path = export_parcel_data(result, tmp_path, subject_id="sub-01", desc="fd-desc")
        df = pd.read_csv(tsv_path, sep="\t")
        assert list(df.columns) == ["region", "value"]
