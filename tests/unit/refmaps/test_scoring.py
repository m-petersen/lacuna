"""Tests for reference-map scoring functions."""

import nibabel as nib
import numpy as np
import pytest

from lacuna.refmaps.scoring import (
    score_focal,
    score_functional_temporal,
    score_structural_endpoints,
)
from lacuna.refmaps.types import ReferenceMapSet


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


class TestScoreStructuralEndpoints:
    def test_default_aggregation_is_mean(self, simple_refset):
        # 3 streamlines, each with 2 endpoints (start, end) in (x,y,z)
        endpoints_start = np.array([[5, 5, 5], [5, 5, 6], [5, 5, 7]], dtype=np.int32)
        endpoints_end = np.array([[5, 5, 8], [5, 5, 9], [5, 5, 5]], dtype=np.int32)
        intersecting_ids = np.array([0, 2])  # streamlines 0 and 2 intersect lesion

        scores, count = score_structural_endpoints(
            simple_refset, endpoints_start, endpoints_end, intersecting_ids
        )
        assert count == 2
        # D1 is 1.0 everywhere -> each streamline mean = 1.0 -> mean of 2 = 1.0
        assert scores["D1"] == pytest.approx(1.0)

    def test_sum_aggregation_preserved_as_option(self, simple_refset):
        endpoints_start = np.array([[5, 5, 5], [5, 5, 6], [5, 5, 7]], dtype=np.int32)
        endpoints_end = np.array([[5, 5, 8], [5, 5, 9], [5, 5, 5]], dtype=np.int32)
        intersecting_ids = np.array([0, 2])

        scores, count = score_structural_endpoints(
            simple_refset,
            endpoints_start,
            endpoints_end,
            intersecting_ids,
            aggregation="sum",
        )
        assert count == 2
        # D1 is 1.0 everywhere -> each streamline mean = 1.0 -> sum of 2 = 2.0
        assert scores["D1"] == pytest.approx(2.0)

    def test_returns_streamline_count(self, simple_refset):
        endpoints_start = np.array([[5, 5, 5]], dtype=np.int32)
        endpoints_end = np.array([[5, 5, 6]], dtype=np.int32)
        intersecting_ids = np.array([0])
        _, count = score_structural_endpoints(
            simple_refset, endpoints_start, endpoints_end, intersecting_ids
        )
        assert count == 1

    def test_empty_intersecting_returns_zero(self, simple_refset):
        endpoints_start = np.array([[5, 5, 5]], dtype=np.int32)
        endpoints_end = np.array([[5, 5, 6]], dtype=np.int32)
        intersecting_ids = np.array([], dtype=np.int32)
        scores, count = score_structural_endpoints(
            simple_refset, endpoints_start, endpoints_end, intersecting_ids
        )
        assert count == 0
        assert scores["D1"] == 0.0


class TestScoreFunctionalTemporal:
    def test_joint_betas_recover_planted_signal(self):
        rng = np.random.default_rng(0)
        T = 200
        ts_a = rng.standard_normal(T)
        ts_b = rng.standard_normal(T)
        lesion = 2.0 * ts_a + 0.5 * ts_b + 0.1 * rng.standard_normal(T)
        betas = score_functional_temporal({"A": ts_a, "B": ts_b}, lesion_timeseries=lesion)
        # Betas are in standardized units (per-SD-of-lesion, per-SD-of-target),
        # so the planted raw coefficients are recovered only after rescaling
        # by each target's own SD divided by the lesion timeseries' SD.
        assert betas["A"] == pytest.approx(2.0 * ts_a.std() / lesion.std(), abs=0.01)
        assert betas["B"] == pytest.approx(0.5 * ts_b.std() / lesion.std(), abs=0.01)
        # Scale-free sanity check: the ratio between betas is scale-invariant.
        assert betas["A"] / betas["B"] == pytest.approx(4.0, rel=0.1)

    def test_joint_not_marginal(self):
        # correlated regressors: joint betas must partition variance
        rng = np.random.default_rng(1)
        T = 500
        shared = rng.standard_normal(T)
        ts_a = shared + 0.1 * rng.standard_normal(T)
        ts_b = shared + 0.1 * rng.standard_normal(T)
        lesion = ts_a  # driven by A only
        betas = score_functional_temporal({"A": ts_a, "B": ts_b}, lesion_timeseries=lesion)
        assert betas["A"] > 5 * abs(betas["B"])  # marginal corr would be ~equal

    def test_zero_variance_lesion_returns_zeros(self):
        betas = score_functional_temporal({"A": np.ones(10)}, lesion_timeseries=np.zeros(10))
        assert betas == {"A": 0.0}
