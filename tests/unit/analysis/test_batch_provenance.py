"""Every analysis that implements a batch path must record provenance there too.

The single-subject :meth:`BaseAnalysis.run` finalizes its results through
:meth:`BaseAnalysis._finalize_results`, which namespaces the results AND
records the provenance entry for the analysis. A vectorized ``run_batch()``
bypasses ``run()`` entirely, so it must call the same finalization tail --
otherwise batch results silently come back without provenance, and a cohort
processed in batch mode is not reproducible from its outputs.

This is a general contract test: it discovers every analysis class that
overrides ``run_batch`` and fails if one is not covered by a case below, so a
new vectorized analysis cannot quietly skip the check.
"""

from __future__ import annotations

import h5py
import nibabel as nib
import numpy as np
import pytest

from lacuna.analysis import list_analyses
from lacuna.core.spaces import REFERENCE_AFFINES, REFERENCE_SHAPES
from lacuna.core.subject_data import SubjectData

SPACE = "MNI152NLin6Asym"

# ----------------------------------------------------------------------
# FunctionalNetworkMapping case (batch_strategy = "vectorized")
# ----------------------------------------------------------------------

FNM_CONNECTOME = "batch_provenance_test_connectome"
# In-brain-mask connectome voxel, shared by the connectome and the lesion.
FNM_VOXEL = (45, 46, 47)


@pytest.fixture
def fnm_analysis(tmp_path):
    """A FunctionalNetworkMapping bound to a tiny 3-subject fake connectome."""
    from lacuna.analysis import FunctionalNetworkMapping
    from lacuna.assets.connectomes import (
        register_functional_connectome,
        unregister_functional_connectome,
    )

    affine = REFERENCE_AFFINES[(SPACE, 2)]
    shape = REFERENCE_SHAPES[(SPACE, 2)]
    path = tmp_path / "connectome.h5"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("timeseries", data=rng.standard_normal((3, 20, 3)).astype(np.float32))
        # (3, n_vox): three brain-mask voxels, all at FNM_VOXEL's coordinates.
        hf.create_dataset("mask_indices", data=np.array([[c] * 3 for c in FNM_VOXEL]))
        hf.create_dataset("mask_affine", data=affine)
        hf.attrs["mask_shape"] = shape

    register_functional_connectome(
        name=FNM_CONNECTOME,
        space=SPACE,
        resolution=2.0,
        data_path=path,
        n_subjects=3,
        description="batch provenance test connectome",
    )
    try:
        yield FunctionalNetworkMapping(connectome_name=FNM_CONNECTOME, method="boes", verbose=False)
    finally:
        unregister_functional_connectome(FNM_CONNECTOME)


def _fnm_subject(*, empty: bool) -> SubjectData:
    affine = REFERENCE_AFFINES[(SPACE, 2)]
    shape = REFERENCE_SHAPES[(SPACE, 2)]
    data = np.zeros(shape, dtype=np.uint8)
    if not empty:
        data[FNM_VOXEL] = 1
    return SubjectData(
        mask_img=nib.Nifti1Image(data, affine),
        space=SPACE,
        resolution=2,
        metadata={"subject_id": "sub-01"},
    )


@pytest.fixture
def fnm_case(fnm_analysis):
    return fnm_analysis, _fnm_subject(empty=False)


@pytest.fixture
def fnm_empty_case(fnm_analysis):
    """Empty masks take a separate short-circuit inside run_batch."""
    return fnm_analysis, _fnm_subject(empty=True)


# ----------------------------------------------------------------------
# Fingerprint case (batch_strategy = "vectorized")
# ----------------------------------------------------------------------

FP_SHAPE = (4, 4, 4)
FP_AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
FP_VOXELS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]


@pytest.fixture
def fingerprint_case(tmp_path):
    """A focal-lens Fingerprint over a tiny reference-map set."""
    from lacuna.analysis import Fingerprint
    from lacuna.refmaps.store import save_set
    from lacuna.refmaps.types import ReferenceMapSet

    rng = np.random.default_rng(1)
    maps = {}
    for target in ("T1", "T2"):
        data = np.zeros(FP_SHAPE, dtype=np.float32)
        for coord in FP_VOXELS:
            data[coord] = rng.standard_normal()
        maps[target] = nib.Nifti1Image(data, FP_AFFINE)
    refset = ReferenceMapSet(name="small", maps=maps, space=SPACE, resolution=2.0, domain="custom")
    refmaps_dir = tmp_path / "refmaps"
    save_set(refset, refmaps_dir / "sets" / refset.name)

    lesion = np.zeros(FP_SHAPE, dtype=np.float32)
    for coord in FP_VOXELS[:4]:
        lesion[coord] = 1.0
    subject = SubjectData(
        mask_img=nib.Nifti1Image(lesion, FP_AFFINE),
        space=SPACE,
        resolution=2.0,
        metadata={"subject_id": "sub-01"},
    )
    return Fingerprint(refmaps_dir=refmaps_dir, lenses=["focal"]), subject


# ----------------------------------------------------------------------
# The contract
# ----------------------------------------------------------------------

#: Analysis class name -> fixture providing (analysis instance, subject).
CASES = {
    "FunctionalNetworkMapping": ["fnm_case", "fnm_empty_case"],
    "Fingerprint": ["fingerprint_case"],
}

ALL_CASE_FIXTURES = [name for names in CASES.values() for name in names]


def _batch_capable_analyses() -> set[str]:
    """Names of discovered analyses that implement their own batch path."""
    return {name for name, cls in list_analyses() if "run_batch" in cls.__dict__}


def test_every_batch_capable_analysis_is_covered():
    """A new vectorized analysis must be added to CASES, not silently skipped."""
    assert _batch_capable_analyses() == set(CASES)


def _last_analysis_record(result: SubjectData, analysis) -> dict:
    expected = f"{type(analysis).__module__}.{type(analysis).__name__}"
    matching = [r for r in result.provenance if r.get("function") == expected]
    assert matching, (
        f"No provenance record for {expected}; "
        f"got {[r.get('function') for r in result.provenance]}"
    )
    return matching[-1]


@pytest.mark.parametrize("case_fixture", ALL_CASE_FIXTURES)
def test_batch_path_records_provenance_like_per_subject_path(case_fixture, request):
    """Batch results must carry the same provenance the per-subject path adds."""
    analysis, subject = request.getfixturevalue(case_fixture)

    single = analysis.run(subject)
    (batched,) = analysis.run_batch([subject])

    single_record = _last_analysis_record(single, analysis)
    batch_record = _last_analysis_record(batched, analysis)

    # Timestamps differ by construction; everything else must match.
    assert {k: v for k, v in batch_record.items() if k != "timestamp"} == {
        k: v for k, v in single_record.items() if k != "timestamp"
    }
    # Provenance accumulated before the analysis (e.g. spatial transforms)
    # must be preserved identically too.
    assert len(batched.provenance) == len(single.provenance)


@pytest.mark.parametrize("case_fixture", ALL_CASE_FIXTURES)
def test_batch_path_produces_the_same_result_keys(case_fixture, request):
    """Guard: the provenance fix must not change what the batch path computes."""
    analysis, subject = request.getfixturevalue(case_fixture)
    namespace = type(analysis).__name__

    single = analysis.run(subject)
    (batched,) = analysis.run_batch([subject])

    assert set(batched.results[namespace]) == set(single.results[namespace])
