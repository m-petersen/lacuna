"""Shared fixtures: synthetic lacuna derivatives tree for statistics tests."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
REGIONS = ["regionA", "regionB", "regionC"]


def write_nifti(path, seed=0, shape=(5, 5, 5), affine=None):
    rng = np.random.default_rng(seed)
    img = nib.Nifti1Image(rng.random(shape).astype("float32"), AFFINE if affine is None else affine)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, path)
    return path


def write_parcelstats(path, seed=0, regions=None):
    rng = np.random.default_rng(seed)
    regions = REGIONS if regions is None else regions
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"element": regions, "value": rng.random(len(regions))}).to_csv(
        path, sep="\t", index=False
    )
    return path


@pytest.fixture
def synth_derivatives(tmp_path):
    """3 subjects with fnm tmap/rmap + fd/afnm parcelstats; snm only for sub-01/02."""
    root = tmp_path / "derivatives"
    for i, sub in enumerate(["sub-01", "sub-02", "sub-03"]):
        anat = root / sub / "anat"
        write_nifti(
            anat / f"{sub}_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz", seed=i
        )
        write_nifti(
            anat / f"{sub}_space-MNI152NLin6Asym_method-fnm_desc-rmap_statmap.nii.gz", seed=10 + i
        )
        write_parcelstats(anat / f"{sub}_atlas-testatlas_method-fd_parcelstats.tsv", seed=20 + i)
        write_parcelstats(
            anat / f"{sub}_atlas-testatlas_method-afnm_desc-afnmstatistics_parcelstats.tsv",
            seed=30 + i,
        )
        write_parcelstats(
            anat / f"{sub}_atlas-testatlas_method-afnm_desc-lesionweights_parcelstats.tsv",
            seed=40 + i,
        )
        # a mask file without method entity — must be ignored by discovery
        write_nifti(anat / f"{sub}_label-lesion_space-MNI152NLin6Asym_mask.nii.gz", seed=50 + i)
    for i, sub in enumerate(["sub-01", "sub-02"]):
        anat = root / sub / "anat"
        write_nifti(
            anat / f"{sub}_space-MNI152NLin6Asym_method-snm_desc-disconnectionpct_statmap.nii.gz",
            seed=60 + i,
        )
    return root


@pytest.fixture
def two_atlas_derivatives(tmp_path):
    """fd outputs for 2 atlases x 2 measures — the realistic fd layout.

    Every measure exists in both atlases, so every measure is ambiguous
    until an ``--atlas`` is named.
    """
    root = tmp_path / "derivatives"
    for i, sub in enumerate(["sub-01", "sub-02"]):
        for atlas in ["atlasA", "atlasB"]:
            for desc in ["damagepct", "damagebin"]:
                write_parcelstats(
                    root
                    / sub
                    / "anat"
                    / f"{sub}_atlas-{atlas}_method-fd_desc-{desc}_parcelstats.tsv",
                    seed=i,
                )
    return root


@pytest.fixture
def design_tsv(tmp_path):
    path = tmp_path / "design.tsv"
    pd.DataFrame(
        {
            "participant_id": ["sub-01", "sub-02", "sub-03"],
            "intercept": [1, 1, 1],
            "group": [0, 1, 0],
        }
    ).to_csv(path, sep="\t", index=False)
    return path


@pytest.fixture
def contrasts_txt(tmp_path):
    path = tmp_path / "contrasts.txt"
    path.write_text("0 1\n")
    return path
