"""Tests for reference-map scoring functions."""

import nibabel as nib
import numpy as np
import pytest

from lacuna.reference.scoring import score_focal
from lacuna.reference.types import ReferenceMapSet


@pytest.fixture
def simple_refset():
    """Reference-map set with known values for predictable scoring."""
    affine = np.eye(4) * 2
    affine[3, 3] = 1
    shape = (10, 10, 10)

    # 5HT1a: value 2.0 everywhere except zeros at edges
    data_5ht = np.full(shape, 2.0, dtype=np.float32)
    data_5ht[0, :, :] = 0.0

    # D1: value 1.0 everywhere, no zeros
    data_d1 = np.full(shape, 1.0, dtype=np.float32)

    maps = {
        "5HT1a": nib.Nifti1Image(data_5ht, affine),
        "D1": nib.Nifti1Image(data_d1, affine),
    }
    return ReferenceMapSet(
        name="nt",
        maps=maps,
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="neurotransmitter",
    )


class TestScoreFocal:
    def test_mean_score(self, simple_refset):
        mask = np.zeros((10, 10, 10), dtype=bool)
        mask[5, 5, 5] = True
        mask[5, 5, 6] = True
        scores = score_focal(simple_refset, mask)
        assert scores["D1"] == pytest.approx(1.0)
        assert scores["5HT1a"] == pytest.approx(2.0)

    def test_zeros_excluded(self, simple_refset):
        mask = np.zeros((10, 10, 10), dtype=bool)
        mask[0, 5, 5] = True  # this is a zero voxel in 5HT1a
        mask[5, 5, 5] = True  # this is 2.0 in 5HT1a
        scores = score_focal(simple_refset, mask)
        # Zero excluded, so mean of [2.0] = 2.0
        assert scores["5HT1a"] == pytest.approx(2.0)
        # D1 has no zeros, mean of [1.0, 1.0] = 1.0
        assert scores["D1"] == pytest.approx(1.0)

    def test_sum_aggregation(self, simple_refset):
        mask = np.zeros((10, 10, 10), dtype=bool)
        mask[5, 5, 5] = True
        mask[5, 5, 6] = True
        scores = score_focal(simple_refset, mask, aggregation="sum")
        assert scores["D1"] == pytest.approx(2.0)
        assert scores["5HT1a"] == pytest.approx(4.0)

    def test_empty_mask_returns_nan(self, simple_refset):
        mask = np.zeros((10, 10, 10), dtype=bool)
        scores = score_focal(simple_refset, mask)
        assert np.isnan(scores["D1"])

    def test_parcel_mask_restricts_scoring(self, simple_refset):
        lesion_mask = np.zeros((10, 10, 10), dtype=bool)
        lesion_mask[5, 5, 5] = True
        lesion_mask[5, 5, 6] = True
        parcel_mask = np.zeros((10, 10, 10), dtype=bool)
        parcel_mask[5, 5, 5] = True  # only one voxel overlaps
        scores = score_focal(simple_refset, lesion_mask, parcel_mask=parcel_mask)
        assert scores["D1"] == pytest.approx(1.0)


def test_nan_voxels_do_not_poison_the_focal_score():
    """One NaN voxel must not make a target's whole score NaN.

    `NaN != 0` is True, so filtering on zeros alone let NaN through and the
    mean of anything containing it is NaN -- silently, on every lesion.
    """
    import nibabel as nib
    import numpy as np

    from lacuna.reference.scoring import score_focal
    from lacuna.reference.types import ReferenceMapSet

    data = np.array([[[1.0, 3.0, np.nan, 0.0]]], dtype=np.float32)
    refset = ReferenceMapSet(
        name="n",
        maps={"A": nib.Nifti1Image(data, np.eye(4))},
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="custom",
    )
    mask = np.ones((1, 1, 4), dtype=bool)
    assert score_focal(refset, mask)["A"] == pytest.approx(2.0)


def test_all_nan_target_scores_nan_not_a_number():
    import nibabel as nib
    import numpy as np

    from lacuna.reference.scoring import score_focal
    from lacuna.reference.types import ReferenceMapSet

    data = np.full((1, 1, 3), np.nan, dtype=np.float32)
    refset = ReferenceMapSet(
        name="n",
        maps={"A": nib.Nifti1Image(data, np.eye(4))},
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="custom",
    )
    assert np.isnan(score_focal(refset, np.ones((1, 1, 3), dtype=bool))["A"])
