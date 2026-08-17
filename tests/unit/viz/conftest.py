"""Shared fixtures for viz tests: synthetic derivatives trees.

Self-contained (does not import from tests.unit.stats.conftest) so that
tests/unit/viz can be run in isolation.
"""

from __future__ import annotations

import json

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


def write_connmatrix(path, seed=0, regions=None, sidecar=True):
    """Connectivity-matrix TSV exactly as ``export_connectivity_matrix``
    writes it: region labels as index AND header, JSON sidecar with
    ``RegionLabels``."""
    rng = np.random.default_rng(seed)
    regions = REGIONS if regions is None else regions
    n = len(regions)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rng.random((n, n)), index=regions, columns=regions).to_csv(path, sep="\t")
    if sidecar:
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "Description": "disconnectionpct",
                    "MatrixType": "structural",
                    "RegionLabels": regions,
                    "Shape": [n, n],
                }
            )
        )
    return path


def write_tck(path, n_streamlines=5, seed=0):
    """Tiny synthetic .tck tractogram (nibabel writes the MRtrix format)."""
    from nibabel.streamlines import Tractogram as NibTractogram
    from nibabel.streamlines.tck import TckFile

    rng = np.random.default_rng(seed)
    streamlines = [rng.random((4, 3)).astype("float32") * 10 for _ in range(n_streamlines)]
    path.parent.mkdir(parents=True, exist_ok=True)
    TckFile(NibTractogram(streamlines, affine_to_rasmm=np.eye(4))).save(str(path))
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
def derivatives(tmp_path):
    root = tmp_path / "derivatives"
    for i, sub in enumerate(["sub-01", "sub-02"]):
        anat = root / sub / "anat"
        write_nifti(
            anat / f"{sub}_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz", seed=i
        )
        write_parcelstats(anat / f"{sub}_atlas-testatlas_method-fd_parcelstats.tsv", seed=10 + i)
        write_nifti(anat / f"{sub}_label-lesion_space-MNI152NLin6Asym_mask.nii.gz", seed=20 + i)
    return root


def write_scaffold_model(scaffold, n_covariates=2, n_subjects=2):
    """contrasts.txt + design_matrix.txt, as build_scaffold writes them."""
    rng = np.random.default_rng(42)
    contrasts = np.eye(n_covariates)[:1]
    np.savetxt(scaffold / "contrasts.txt", contrasts, fmt="%.10g")
    matrix = np.column_stack(
        [rng.random(n_subjects) for _ in range(n_covariates - 1)] + [np.ones(n_subjects)]
    )
    np.savetxt(scaffold / "design_matrix.txt", matrix, fmt="%.10g")
    return matrix


@pytest.fixture
def stats_scaffold(derivatives):
    scaffold = derivatives / "stats_fd"
    results = scaffold / "results"
    results.mkdir(parents=True)
    (scaffold / "provenance.json").write_text(
        json.dumps(
            {
                "analysis": "fd",
                "feature": "testatlas",
                "kind": "parcel",
                "tool": "vectorstats",
                "subjects": ["sub-01", "sub-02"],
                "options": {"nshuffles": 100},
                "command": "vectorstats ...",
            }
        )
    )
    write_scaffold_model(scaffold)
    pd.DataFrame(
        {
            "index": range(len(REGIONS)),
            "element": REGIONS,
            "Zstat_t1": [1.0, 2.0, 3.0],
            "fwe_pvalue_t1": [0.9, 0.04, 0.5],
        }
    ).to_csv(scaffold / "results" / "annotated.tsv", sep="\t", index=False)
    return scaffold
