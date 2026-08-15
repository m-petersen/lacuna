"""Unit tests for lesion-mask export defaults on `lacuna run`.

The lesion mask must be copied into derivatives by default so that
`lacuna report` can always show it (previously the CLI passed
export_lesion_mask=False unconditionally, so no analysis report ever
had a lesion section unless the tree happened to also hold an SNM
mask copy). --no-lesion-copy opts back out.
"""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pytest


def _make_bids_dataset(root, subjects=("sub-01",)):
    root.mkdir(parents=True, exist_ok=True)
    desc = {"Name": "Test", "BIDSVersion": "1.6.0", "DatasetType": "raw"}
    (root / "dataset_description.json").write_text(json.dumps(desc))

    affine = np.eye(4) * 2
    affine[3, 3] = 1.0
    for sub in subjects:
        sub_dir = root / sub / "anat"
        sub_dir.mkdir(parents=True)
        data = np.zeros((64, 64, 64), dtype=np.uint8)
        data[30:35, 30:35, 30:35] = 1
        nib.save(nib.Nifti1Image(data, affine), sub_dir / f"{sub}_desc-lesion_mask.nii.gz")
    return root


class TestParserFlag:
    def test_no_lesion_copy_flag_defaults_false(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(["run", "fd", "/tmp/in", "/tmp/out"])
        assert args.no_lesion_copy is False

    def test_no_lesion_copy_flag_settable(self):
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(["run", "fd", "/tmp/in", "/tmp/out", "--no-lesion-copy"])
        assert args.no_lesion_copy is True

    def test_runconfig_carries_no_lesion_copy(self):
        from lacuna.cli.main import RunConfig
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(["run", "fd", "/tmp/in", "/tmp/out", "--no-lesion-copy"])
        config = RunConfig.from_args(args)
        assert config.no_lesion_copy is True

    def test_runconfig_no_lesion_copy_defaults_false(self):
        from lacuna.cli.main import RunConfig
        from lacuna.cli.parser import build_parser

        parser = build_parser()
        args = parser.parse_args(["run", "fd", "/tmp/in", "/tmp/out"])
        config = RunConfig.from_args(args)
        assert config.no_lesion_copy is False


class TestSequentialExport:
    """`_run_analysis_workflow` covers the sequential (batch_size == full) path."""

    @pytest.mark.fast
    def test_default_run_exports_lesion_mask(self, tmp_path):
        from lacuna.cli.main import RunConfig, _run_analysis_workflow

        dataset_root = _make_bids_dataset(tmp_path / "bids")
        output_dir = tmp_path / "output"
        config = RunConfig(
            bids_dir=dataset_root,
            output_dir=output_dir,
            analysis="fd",
            space="MNI152NLin6Asym",
            analysis_options={"parcel_names": ["schaefer2018parcels100networks7"]},
        )

        result = _run_analysis_workflow(config)

        assert result == 0
        matches = list(output_dir.glob("sub-01/**/*_mask.nii.gz"))
        assert matches, "expected a lesion mask copy in derivatives by default"

    @pytest.mark.fast
    def test_no_lesion_copy_suppresses_export(self, tmp_path):
        from lacuna.cli.main import RunConfig, _run_analysis_workflow

        dataset_root = _make_bids_dataset(tmp_path / "bids")
        output_dir = tmp_path / "output"
        config = RunConfig(
            bids_dir=dataset_root,
            output_dir=output_dir,
            analysis="fd",
            space="MNI152NLin6Asym",
            no_lesion_copy=True,
            analysis_options={"parcel_names": ["schaefer2018parcels100networks7"]},
        )

        result = _run_analysis_workflow(config)

        assert result == 0
        matches = list(output_dir.glob("sub-01/**/*_mask.nii.gz"))
        assert not matches, "--no-lesion-copy should suppress the lesion mask export"


class TestBatchExport:
    """More than one subject routes through `_process_batch` (the other
    export_bids_derivatives call site)."""

    @pytest.mark.fast
    def test_default_batch_run_exports_lesion_masks(self, tmp_path):
        from lacuna.cli.main import RunConfig, _run_analysis_workflow

        dataset_root = _make_bids_dataset(tmp_path / "bids", subjects=("sub-01", "sub-02"))
        output_dir = tmp_path / "output"
        config = RunConfig(
            bids_dir=dataset_root,
            output_dir=output_dir,
            analysis="fd",
            space="MNI152NLin6Asym",
            analysis_options={"parcel_names": ["schaefer2018parcels100networks7"]},
        )

        result = _run_analysis_workflow(config)

        assert result == 0
        assert list(output_dir.glob("sub-01/**/*_mask.nii.gz"))
        assert list(output_dir.glob("sub-02/**/*_mask.nii.gz"))

    @pytest.mark.fast
    def test_no_lesion_copy_suppresses_batch_export(self, tmp_path):
        from lacuna.cli.main import RunConfig, _run_analysis_workflow

        dataset_root = _make_bids_dataset(tmp_path / "bids", subjects=("sub-01", "sub-02"))
        output_dir = tmp_path / "output"
        config = RunConfig(
            bids_dir=dataset_root,
            output_dir=output_dir,
            analysis="fd",
            space="MNI152NLin6Asym",
            no_lesion_copy=True,
            analysis_options={"parcel_names": ["schaefer2018parcels100networks7"]},
        )

        result = _run_analysis_workflow(config)

        assert result == 0
        assert not list(output_dir.glob("sub-01/**/*_mask.nii.gz"))
        assert not list(output_dir.glob("sub-02/**/*_mask.nii.gz"))
