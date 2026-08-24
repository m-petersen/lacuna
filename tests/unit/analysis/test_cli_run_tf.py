"""The `lacuna run tf` and `lacuna prepare tf` CLI targets.

Fixture pattern mirrors ``tests/unit/reference/test_cli_run_ntf.py`` (a
synthetic BIDS root, a saved reference-map set) and
``tests/unit/analysis/test_transcriptome.py`` (a gene-set-like reference set
carries both a pattern map and a non-negative density map). Only the focal
lens is exercised end to end, which needs nothing beyond the maps
themselves -- no connectome/tractogram products -- keeping the test fast.
"""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lacuna.cli.parser import build_parser
from lacuna.reference.store import save_set
from lacuna.reference.types import ReferenceMapSet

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


def _make_gene_set(name: str = "testgenes") -> ReferenceMapSet:
    """A gene-set-like reference set: pattern + non-negative density maps."""
    rng = np.random.default_rng(0)
    maps = {}
    density_maps = {}
    for target in ("SetA", "SetB"):
        pattern = rng.standard_normal(SHAPE).astype(np.float32)
        maps[target] = nib.Nifti1Image(pattern, AFFINE)
        density_maps[target] = nib.Nifti1Image(np.abs(pattern), AFFINE)
    return ReferenceMapSet(
        name=name,
        maps=maps,
        space=SPACE,
        resolution=2.0,
        domain="transcriptomic",
        density_maps=density_maps,
    )


@pytest.fixture
def bids_root(tmp_path):
    return _make_bids_dataset(tmp_path / "bids")


@pytest.fixture
def gene_set_dir(tmp_path):
    root = tmp_path / "gene_set"
    save_set(_make_gene_set(), root)
    return root


# ----------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------


class TestParser:
    def test_run_tf_is_a_known_analysis(self):
        args = build_parser().parse_args(["run", "tf", "/bids", "/out", "--mrna-dir", "/data/mrna"])
        assert args.analysis == "tf"
        assert str(args.mrna_dir) == "/data/mrna"

    def test_run_tf_requires_a_reference_directory(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["run", "tf", "/bids", "/out"])

    def test_run_tf_takes_the_same_lens_options_as_ntf(self):
        args = build_parser().parse_args(
            [
                "run",
                "tf",
                "/bids",
                "/out",
                "--mrna-dir",
                "/d",
                "--lenses",
                "focal",
                "structural",
                "--structural-score",
                "both",
                "--normalize-targets",
                "zscore",
            ]
        )
        assert args.lenses == ["focal", "structural"]
        assert args.structural_score == "both"
        assert args.normalize_targets == "zscore"

    def test_prepare_tf_is_a_known_target(self):
        args = build_parser().parse_args(["prepare", "tf", "--mrna-dir", "/data/mrna"])
        assert args.prepare_target == "tf"

    def test_statistics_accepts_tf(self):
        args = build_parser().parse_args(
            [
                "statistics",
                "/out",
                "tf",
                "focal",
                "/stats",
                "--design",
                "d.tsv",
                "--contrasts",
                "c.txt",
            ]
        )
        assert args.analysis == "tf"


# ----------------------------------------------------------------------
# RunConfig dispatch: --mrna-dir maps onto the same engine parameter as
# --ntatlas-dir.
# ----------------------------------------------------------------------


class TestDispatch:
    def test_the_mrna_dir_maps_onto_refset_dir(self, tmp_path):
        """Both pipelines' directory flags feed the same engine parameter."""
        from lacuna.cli.main import RunConfig

        reference = tmp_path / "reference"
        args = build_parser().parse_args(
            [
                "run",
                "tf",
                str(tmp_path),
                str(tmp_path),
                "--mrna-dir",
                str(reference),
                "--lenses",
                "focal",
            ]
        )
        config = RunConfig.from_args(args)
        assert config.analysis_options["refset_dir"] == reference
        assert config.analysis_options["lenses"] == ["focal"]
        assert "_connectome_path" not in config.analysis_options

    def test_run_tf_writes_a_tf_fingerprint(self, tmp_path, bids_root, gene_set_dir):
        """End to end through the CLI, not just the parser."""
        from lacuna.cli.main import main

        code = main(
            [
                "run",
                "tf",
                str(bids_root),
                str(tmp_path / "out"),
                "--mrna-dir",
                str(gene_set_dir),
                "--mask-space",
                SPACE,
                "--lenses",
                "focal",
            ]
        )
        assert code == 0
        written = (
            tmp_path
            / "out"
            / "sub-01"
            / "anat"
            / "sub-01_label-lesion_method-tf_lens-focal_desc-mean_fingerprint.tsv"
        )
        assert written.exists(), sorted(p.name for p in (tmp_path / "out").rglob("*"))

        df = pd.read_csv(written, sep="\t")
        assert set(df["element"]) == {"SetA", "SetB"}
        assert df["value"].map(lambda v: np.isfinite(v)).all()
