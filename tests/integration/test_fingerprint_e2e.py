"""End-to-end integration test for lesion fingerprinting (`lacuna prepare ntf`
+ `lacuna run ntf`), driven entirely through the CLI (:func:`lacuna.cli.main.main`)
over synthetic, offline data.

Pipeline exercised
-------------------
``lacuna prepare ntf`` (builds the reference-map set plus its functional and
structural products in one pass) -> ``lacuna run ntf`` (all three lenses) ->
``lacuna statistics`` (feature discovery) -> ``lacuna report`` (per-subject
HTML rendering).

MRtrix investigation (Task 9 requirement)
------------------------------------------
The structural lens (:meth:`Fingerprint._intersecting_streamline_ids` /
:meth:`Fingerprint._structural_result` in ``lacuna.analysis.fingerprint``)
loads the tractogram with ``nibabel.streamlines`` and tests voxel membership
with plain numpy -- it never shells out to ``tckedit`` or any other MRtrix
binary (see that module's docstring, "Structural intersection" section).
Nor does ``build_structural_product`` in ``lacuna.reference.products``. So,
unlike Structural Network Mapping, NOTHING in the ntf pipeline needs MRtrix3;
the whole test below (including the structural lens) runs unconditionally,
with no ``requires_mrtrix`` marker anywhere.

Synthetic design ("planted association")
------------------------------------------
A 4x4x4 grid at 2mm holds 8 "in-mask" voxels split into two groups of four:
GROUP_A (x-index 0) and GROUP_B (x-index 1) -- the same corner-block pattern
``tests/unit/reference/test_products.py`` and ``test_fingerprint_analysis.py``
use. Three target maps (TA/TB/TC) are painted so TA is large on GROUP_A and
small on GROUP_B, TB is the mirror image, and TC is a neutral, group-balanced
checkerboard (balances the groups without biasing either).

A fake functional connectome's BOLD is synthesized as an exact linear mixture
of three independent per-(connectome-)subject component timeseries weighted
by TA/TB/TC's *raw* voxel values plus small noise. Because the univariate
stage-1 correlation in ``build_functional_product`` demeans across voxels,
and z-scoring a target map is just a per-column affine transform, the
recovered per-target "reference timeseries" tracks (monotonically, with
positive association) the corresponding component timeseries -- see the
reasoning inline below. A patient lesion sitting on GROUP_A therefore has a
seed timecourse dominated by the TA component (weight 3.0) with only trace
TB/TC leakage (weight 0.3/1.5), while a GROUP_B lesion has the opposite
weighting -- so the functional lens's univariate correlation must recover a
systematically higher value on target TA for the GROUP_A patient than the
GROUP_B patient, for every connectome subject and hence in the cross-subject
mean too. The focal lens's
planted association is even more direct: it is just the mean z-scored TA map
value under each lesion, and TA is high under GROUP_A by construction.

Subject A (sub-01)'s lesion sits on GROUP_A ("target-A-high"); subject B
(sub-02)'s lesion sits on GROUP_B ("elsewhere").
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from nibabel.streamlines import Tractogram

from lacuna.cli.main import main

pytestmark = [pytest.mark.integration]

SPACE = "MNI152NLin6Asym"
MASK_SHAPE = (4, 4, 4)
MASK_AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
RESOLUTION = 2.0

# 8 in-mask voxels: a 2x2x2 corner block, split into two groups of 4 by the
# x index (mirrors tests/unit/reference/test_products.py & test_fingerprint_analysis.py).
VOXEL_COORDS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
GROUP_A_IDX = [0, 1, 2, 3]  # x == 0
GROUP_B_IDX = [4, 5, 6, 7]  # x == 1

TARGETS = ("TA", "TB", "TC")
# Within-group jitter is deliberate: a *pure* two-level (group A / group B)
# step function is, after the mean-centering both z-scoring and the stage-1
# regression apply, exactly an affine function of any other pure two-level
# step function -- so a perfectly mirrored TA/TB pair (e.g. [3]*4+[0.3]*4 vs
# [0.3]*4+[3]*4) collapses to an exactly rank-deficient design (confirmed
# empirically: matrix_rank drops from 3 to 2) and 'lacuna prepare ntf' hard-
# fails. The jitter breaks that degeneracy while leaving the group means
# (the quantity the focal lens and the functional lens's planted-association
# both key off) essentially unchanged: TA averages 3.0/0.3 and TB averages
# 0.35/3.05 over group A/B, TC stays neutral at ~1.5/~1.5 both groups.
TA_PATTERN = np.array([3.0, 2.8, 3.2, 3.0, 0.3, 0.4, 0.2, 0.3])
TB_PATTERN = np.array([0.4, 0.3, 0.2, 0.5, 3.1, 2.9, 3.0, 3.2])
TC_PATTERN = np.array([1.0, 2.0, 1.5, 1.8, 2.0, 1.0, 1.7, 1.3])  # neutral, both groups ~1.5
PATTERNS = {"TA": TA_PATTERN, "TB": TB_PATTERN, "TC": TC_PATTERN}

N_CONNECTOME_SUBJECTS = 8
T_TIMEPOINTS = 150
REFSET_NAME = "targetset"


# ----------------------------------------------------------------------
# Fixture builders
# ----------------------------------------------------------------------


def _make_target_volume(pattern: np.ndarray) -> nib.Nifti1Image:
    data = np.zeros(MASK_SHAPE, dtype=np.float32)
    for (x, y, z), v in zip(VOXEL_COORDS, pattern, strict=True):
        data[x, y, z] = v
    return nib.Nifti1Image(data, MASK_AFFINE)


def _make_lesion_mask(group_idx: list[int]) -> nib.Nifti1Image:
    data = np.zeros(MASK_SHAPE, dtype=np.uint8)
    for i in group_idx:
        x, y, z = VOXEL_COORDS[i]
        data[x, y, z] = 1
    return nib.Nifti1Image(data, MASK_AFFINE)


def _write_connectome_batch(path, timeseries):
    mask_indices = np.array(VOXEL_COORDS).T  # (3, 8)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("timeseries", data=timeseries)
        hf.create_dataset("mask_indices", data=mask_indices)
        hf.create_dataset("mask_affine", data=MASK_AFFINE)
        hf.attrs["mask_shape"] = np.asarray(MASK_SHAPE, dtype=np.int32)


def _synthesize_bold(rng: np.random.Generator, n_subjects: int, noise_scale: float = 0.02):
    """(n_subjects, T, 8) BOLD: exact linear mixture of 3 independent
    per-subject component timeseries weighted by the *raw* TA/TB/TC patterns.
    """
    n_vox = len(VOXEL_COORDS)
    ts = np.empty((n_subjects, T_TIMEPOINTS, n_vox), dtype=np.float32)
    for s in range(n_subjects):
        comp_a = rng.standard_normal(T_TIMEPOINTS)
        comp_b = rng.standard_normal(T_TIMEPOINTS)
        comp_c = rng.standard_normal(T_TIMEPOINTS)
        signal = (
            comp_a[:, None] * TA_PATTERN[None, :]
            + comp_b[:, None] * TB_PATTERN[None, :]
            + comp_c[:, None] * TC_PATTERN[None, :]
        )
        noise = noise_scale * rng.standard_normal((T_TIMEPOINTS, n_vox))
        ts[s] = (signal + noise).astype(np.float32)
    return ts


def _make_tiny_tractogram(path, rng: np.random.Generator, n_streamlines: int = 30) -> None:
    """Streamlines whose starts alternate between GROUP_A's and GROUP_B's
    world-mm extent (voxel index * 2mm), guaranteeing intersections with
    both lesions so the structural lens produces finite values for both.
    """
    streams = []
    for i in range(n_streamlines):
        if i % 2 == 0:
            start = rng.uniform([0.0, 0.0, 0.0], [1.9, 3.9, 3.9])  # GROUP_A block
        else:
            start = rng.uniform([2.1, 0.0, 0.0], [3.9, 3.9, 3.9])  # GROUP_B block
        end = rng.uniform([0.0, 0.0, 0.0], [3.9, 3.9, 3.9])
        pts = np.linspace(start, end, num=5).astype(np.float32)
        streams.append(pts)
    nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(path))


def _make_bids_dataset(root) -> None:
    root.mkdir(parents=True, exist_ok=True)
    desc = {"Name": "ntf-e2e", "BIDSVersion": "1.6.0", "DatasetType": "raw"}
    (root / "dataset_description.json").write_text(json.dumps(desc))

    for sub, group in (("sub-01", GROUP_A_IDX), ("sub-02", GROUP_B_IDX)):
        anat = root / sub / "anat"
        anat.mkdir(parents=True)
        nib.save(_make_lesion_mask(group), anat / f"{sub}_desc-lesion_mask.nii.gz")


# ----------------------------------------------------------------------
# Module-scoped pipeline: build everything, run prepare+run ntf exactly once.
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def ntf_pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("ntf_e2e")

    # 1. Reference-map source: a directory of 3 NIfTI maps, no 'space-'
    #    filename entity -> space passed explicitly to build_reference_set.
    refmap_source = root / REFSET_NAME
    refmap_source.mkdir()
    for name in TARGETS:
        nib.save(_make_target_volume(PATTERNS[name]), refmap_source / f"{name}.nii.gz")

    # 2. Fake functional connectome: 2 batch files (5 + 3 subjects).
    rng = np.random.default_rng(42)
    bold = _synthesize_bold(rng, N_CONNECTOME_SUBJECTS)
    connectome_dir = root / "connectome"
    connectome_dir.mkdir()
    _write_connectome_batch(connectome_dir / "batch0.h5", bold[:5])
    _write_connectome_batch(connectome_dir / "batch1.h5", bold[5:])

    # 3. Tiny tractogram.
    tractogram_path = root / "tiny.tck"
    _make_tiny_tractogram(tractogram_path, np.random.default_rng(7))

    # 4. 2-subject BIDS tree: sub-01 on GROUP_A ("target-A-high"), sub-02
    #    on GROUP_B ("elsewhere").
    bids_root = root / "bids"
    _make_bids_dataset(bids_root)

    # 5. Build the atlas via the library (`prepare ntf` is products-only and
    #    NT-domain-gated; this synthetic atlas models the NT one), then
    #    `lacuna prepare ntf` adds BOTH per-lens products.
    from lacuna.reference.store import build_reference_set, save_set

    reference_dir = root / "ntatlas"
    refset = build_reference_set(
        refmap_source, name=REFSET_NAME, domain="neurotransmitter", space=SPACE
    )
    save_set(refset, reference_dir)

    result = main(
        [
            "prepare",
            "ntf",
            "--ntatlas-dir",
            str(reference_dir),
            "--func-connectome-path",
            str(connectome_dir),
            "--struct-connectome-path",
            str(tractogram_path),
        ]
    )
    assert result == 0, "lacuna prepare ntf failed"

    # 6. `lacuna run ntf`: all three lenses.
    output_dir = root / "derivatives"
    result = main(
        [
            "run",
            "ntf",
            str(bids_root),
            str(output_dir),
            "--ntatlas-dir",
            str(reference_dir),
            "--mask-space",
            SPACE,
            "--struct-connectome-path",
            str(tractogram_path),
            "--lenses",
            "focal",
            "structural",
            "functional",
            "--structural-score",
            "all",
            "--functional-score",
            "all",
            "--focal-score",
            "all",
        ]
    )
    assert result == 0, "lacuna run ntf failed"

    return {"output_dir": output_dir, "reference_dir": reference_dir, "bids_root": bids_root}


def _tsv_path(output_dir: Path, sub: str, lens: str) -> Path:
    # Every lens carries its aggregate in a desc entity; this pipeline runs
    # all three with "both", so desc-mean is the mean file and a desc-share
    # sibling sits beside it.
    suffix = "_desc-mean"
    return (
        output_dir
        / sub
        / "anat"
        / f"{sub}_label-lesion_method-ntf_lens-{lens}{suffix}_fingerprint.tsv"
    )


# ----------------------------------------------------------------------
# TSV existence / shape / finiteness
# ----------------------------------------------------------------------


class TestOutputsExist:
    @pytest.mark.parametrize("sub", ["sub-01", "sub-02"])
    @pytest.mark.parametrize("lens", ["focal", "structural", "functional"])
    def test_tsv_exists_with_all_targets_and_finite_values(self, ntf_pipeline, sub, lens):
        path = _tsv_path(ntf_pipeline["output_dir"], sub, lens)
        assert path.exists(), sorted(
            p.name for p in (ntf_pipeline["output_dir"] / sub / "anat").iterdir()
        )
        df = pd.read_csv(path, sep="\t")
        assert set(df["element"]) == set(TARGETS)
        assert np.isfinite(df["value"]).all()
        # One file per aggregate, each holding ONLY element/value -- no
        # aggregate is duplicated as a column of another aggregate's file.
        assert list(df.columns) == ["element", "value"], df.columns.tolist()
        share_path = Path(str(path).replace("_desc-mean_", "_desc-share_"))
        assert share_path.exists(), f"{lens} has no desc-share sibling"
        if lens == "functional":
            anat = path.parent
            for desc in ("shareleft", "shareright"):
                sibling = Path(str(path).replace("_desc-mean_", f"_desc-{desc}_"))
                assert sibling.exists(), f"missing desc-{desc}"
            # The scalar is its own ONE-ROW table, never a 23rd target row.
            scalar = Path(str(path).replace("_desc-mean_", "_desc-diversity_"))
            assert scalar.exists()
            scalar_df = pd.read_csv(scalar, sep="\t")
            assert list(scalar_df["element"]) == ["diversity"]
            assert list(scalar_df.columns) == ["element", "value"]
            assert anat.is_dir()


# ----------------------------------------------------------------------
# Planted-association payoff: subject A (GROUP_A lesion) scores higher on
# target TA than subject B (GROUP_B lesion), in BOTH the focal and the
# functional lens.
# ----------------------------------------------------------------------


class TestPlantedAssociation:
    def test_focal_lens_recovers_target_a_association(self, ntf_pipeline):
        output_dir = ntf_pipeline["output_dir"]
        a = pd.read_csv(_tsv_path(output_dir, "sub-01", "focal"), sep="\t").set_index("element")
        b = pd.read_csv(_tsv_path(output_dir, "sub-02", "focal"), sep="\t").set_index("element")
        assert a.loc["TA", "value"] > b.loc["TA", "value"]

    def test_functional_lens_recovers_target_a_association(self, ntf_pipeline):
        output_dir = ntf_pipeline["output_dir"]
        a = pd.read_csv(_tsv_path(output_dir, "sub-01", "functional"), sep="\t").set_index(
            "element"
        )
        b = pd.read_csv(_tsv_path(output_dir, "sub-02", "functional"), sep="\t").set_index(
            "element"
        )
        assert a.loc["TA", "value"] > b.loc["TA", "value"]


# ----------------------------------------------------------------------
# Downstream: statistics overview + report rendering.
# ----------------------------------------------------------------------


class TestStatisticsAndReport:
    def test_statistics_overview_lists_fingerprint_features(self, ntf_pipeline, capsys):
        result = main(["statistics", str(ntf_pipeline["output_dir"])])
        assert result == 0
        captured = capsys.readouterr()
        assert "ntf" in captured.out
        for lens in ("focal", "structural", "functional"):
            assert lens in captured.out

    def test_report_renders_fingerprint_section(self, ntf_pipeline):
        result = main(["report", str(ntf_pipeline["output_dir"])])
        assert result == 0
        html = (ntf_pipeline["output_dir"] / "reports" / "sub-01_report.html").read_text()
        # one <h2> group per lens variant instead of an 'ntf' umbrella.
        # This pipeline runs every lens with "both", so each lens has two desc
        # variants and every heading is desc-qualified.
        assert "<h2>ntf</h2>" not in html
        for lens in ("focal", "functional", "structural"):
            for aggregate in ("mean", "share"):
                assert f"<h2>{lens} ({aggregate})</h2>" in html, (lens, aggregate)
