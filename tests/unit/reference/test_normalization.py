"""Tests for the explicit normalization domain of a reference-map set.

Covers :mod:`lacuna.reference.normalization` directly, its use by both
ingestion paths (:func:`~lacuna.reference.store.build_reference_set` and
:func:`~lacuna.reference.roi.build_set_from_roi_table`), and the two documented
consequences of the choice:

* focal/structural-style readouts (plain means of map values) DO change with
  the domain, because a domain change is a per-target affine transform;
* the functional lens does NOT, because stage-1 column-demeans the design and
  ``score_functional_temporal`` standardizes every reference timeseries.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest
import pandas as pd
import pytest

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.normalization import (
    DEFAULT_NORMALIZE,
    NORMALIZE_CHOICES,
    _zscore_excluding_zeros,
    apply_normalization,
    common_support,
    raw_from_normalized,
    validate_normalize,
)
from lacuna.reference.products import _stage1_timeseries
from lacuna.reference.roi import build_set_from_roi_table
from lacuna.reference.scoring import score_focal, score_functional_temporal
from lacuna.reference.store import build_reference_set, load_set, save_set

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
SHAPE = (4, 4, 4)


def _write_maps(src, arrays: dict[str, np.ndarray]) -> None:
    """Write one NIfTI per target; the filename stem becomes the target name."""
    src.mkdir(parents=True, exist_ok=True)
    for target, data in arrays.items():
        img = nib.Nifti1Image(data.astype(np.float32), AFFINE)
        nib.save(img, str(src / f"{target}.nii.gz"))


def _build(src, **kwargs):
    """build_reference_set with the space these synthetic filenames lack."""
    return build_reference_set(src, name="s", space="MNI152NLin6Asym", **kwargs)


def _unequal_support_maps(seed: int = 0) -> dict[str, np.ndarray]:
    """Two maps whose nonzero supports differ, as PET tracers' do.

    ``WIDE`` covers the whole volume; ``NARROW`` covers only half of it, so
    the set's common support is NARROW's support and the two normalization
    domains are genuinely different for WIDE.
    """
    rng = np.random.default_rng(seed)
    wide = rng.random(SHAPE) + 0.5
    narrow = rng.random(SHAPE) + 0.5
    narrow[2:] = 0.0
    return {"WIDE": wide, "NARROW": narrow}


# ---------------------------------------------------------------------------
# The normalization module itself
# ---------------------------------------------------------------------------


class TestValidateNormalize:
    def test_accepts_every_documented_choice(self):
        for choice in NORMALIZE_CHOICES:
            assert validate_normalize(choice) == choice

    def test_default_is_common_support(self):
        assert DEFAULT_NORMALIZE == "common-support"
        assert DEFAULT_NORMALIZE in NORMALIZE_CHOICES

    def test_unknown_choice_raises_naming_the_alternatives(self):
        with pytest.raises(ReferenceSetError, match="common-support"):
            validate_normalize("zscore")


class TestZscoreExcludingZeros:
    def test_stats_mask_selects_the_voxels_the_stats_come_from(self):
        data = np.array([1.0, 2.0, 3.0, 10.0])
        stats_mask = np.array([True, True, True, False])
        result, mean, sd = _zscore_excluding_zeros(data, stats_mask=stats_mask)
        sub = data[:3]
        assert mean == pytest.approx(sub.mean())
        assert sd == pytest.approx(sub.std())
        np.testing.assert_allclose(result[:3], (sub - sub.mean()) / sub.std(), rtol=1e-12)
        # The out-of-domain voxel is still transformed -- by the domain's stats.
        assert result[3] == pytest.approx((10.0 - sub.mean()) / sub.std())

    def test_zeros_stay_zero_even_when_inside_the_stats_mask(self):
        data = np.array([0.0, 1.0, 2.0, 3.0])
        result, _mean, _sd = _zscore_excluding_zeros(data, stats_mask=np.ones(4, dtype=bool))
        assert result[0] == 0.0


class TestApplyNormalization:
    def test_none_returns_values_unchanged(self):
        arrays = _unequal_support_maps()
        out, params = apply_normalization(arrays, "none", context="test")
        for t in arrays:
            np.testing.assert_array_equal(out[t], arrays[t])

    def test_own_support_gives_every_map_unit_variance_over_its_own_support(self):
        arrays = _unequal_support_maps()
        out, _params = apply_normalization(arrays, "own-support", context="test")
        for data in out.values():
            nz = data[data != 0]
            assert nz.mean() == pytest.approx(0.0, abs=1e-10)
            assert nz.std() == pytest.approx(1.0, abs=1e-10)

    def test_common_support_uses_the_intersection_for_the_stats(self):
        arrays = _unequal_support_maps()
        mask = common_support(arrays)
        out, _params = apply_normalization(arrays, "common-support", context="test")
        for target, data in out.items():
            inside = data[mask]
            assert inside.mean() == pytest.approx(0.0, abs=1e-10), target
            assert inside.std() == pytest.approx(1.0, abs=1e-10), target

    def test_common_support_leaves_broad_maps_off_unit_variance_over_own_support(self):
        """The whole point: WIDE is standardized over NARROW's territory."""
        arrays = _unequal_support_maps()
        out, _params = apply_normalization(arrays, "common-support", context="test")
        wide = out["WIDE"]
        nz = wide[wide != 0]
        assert abs(nz.mean()) > 1e-6 or abs(nz.std() - 1.0) > 1e-6

    def test_common_support_equals_own_support_when_supports_match(self):
        rng = np.random.default_rng(3)
        arrays = {"A": rng.random(SHAPE) + 0.5, "B": rng.random(SHAPE) + 0.5}
        common, _cp = apply_normalization(arrays, "common-support", context="test")
        own, _op = apply_normalization(arrays, "own-support", context="test")
        for t in arrays:
            np.testing.assert_allclose(common[t], own[t], rtol=1e-12, atol=1e-12)

    def test_disjoint_supports_raise_with_an_actionable_message(self):
        a = np.zeros(SHAPE)
        a[0] = 1.0
        b = np.zeros(SHAPE)
        b[1] = 1.0
        with pytest.raises(ReferenceSetError, match="own-support"):
            apply_normalization({"A": a, "B": b}, "common-support", context="somewhere")

    def test_unknown_domain_raises(self):
        with pytest.raises(ReferenceSetError):
            apply_normalization({"A": np.ones(SHAPE)}, "bogus", context="test")


class TestNormalizationParameters:
    """The per-target mean/SD are reported (and persisted) so consumers can
    invert the transform -- the structural product stores RAW map values."""

    def test_reported_params_match_the_transform_applied(self):
        arrays = _unequal_support_maps()
        out, params = apply_normalization(arrays, "common-support", context="test")
        assert set(params) == set(arrays)
        for target, data in arrays.items():
            mean, sd = params[target]["mean"], params[target]["sd"]
            nz = data != 0
            np.testing.assert_allclose(out[target][nz], (data[nz] - mean) / sd, rtol=1e-12)

    def test_none_reports_the_identity(self):
        arrays = _unequal_support_maps()
        _out, params = apply_normalization(arrays, "none", context="test")
        for p in params.values():
            assert (p["mean"], p["sd"]) == (0.0, 1.0)

    def test_raw_from_normalized_round_trips(self):
        arrays = _unequal_support_maps()
        out, params = apply_normalization(arrays, "own-support", context="test")
        for target, data in arrays.items():
            recovered = raw_from_normalized(
                out[target], params[target]["mean"], params[target]["sd"]
            )
            np.testing.assert_allclose(recovered, data, rtol=1e-10, atol=1e-10)

    def test_raw_from_normalized_keeps_background_at_zero(self):
        values = np.array([0.0, 1.0, -1.0])
        recovered = raw_from_normalized(values, mean=50.0, sd=10.0)
        # Zero is background, not a measurement: it was never shifted.
        assert recovered[0] == 0.0
        assert recovered[1] == pytest.approx(60.0)
        assert recovered[2] == pytest.approx(40.0)

    def test_degenerate_target_reports_zero_sd(self):
        constant = np.zeros(SHAPE)
        constant[:2] = 3.0
        other = np.ones(SHAPE)
        _out, params = apply_normalization(
            {"CONST": constant, "OTHER": other}, "own-support", context="test"
        )
        assert params["CONST"]["sd"] == 0.0


# ---------------------------------------------------------------------------
# build_reference_set
# ---------------------------------------------------------------------------


class TestBuildReferenceSetNormalize:
    def test_default_domain_is_common_support_and_is_recorded(self, tmp_path):
        _write_maps(tmp_path / "src", _unequal_support_maps())
        refset = _build(tmp_path / "src")
        assert refset.metadata["normalize"] == "common-support"

    def test_domains_produce_different_maps(self, tmp_path):
        _write_maps(tmp_path / "src", _unequal_support_maps())
        common = _build(tmp_path / "src", normalize="common-support")
        own = _build(tmp_path / "src", normalize="own-support")
        wide_common = np.asarray(common.get_map("WIDE").dataobj)
        wide_own = np.asarray(own.get_map("WIDE").dataobj)
        assert not np.allclose(wide_common, wide_own, atol=1e-4)
        # NARROW's support IS the common support, so it is unchanged.
        np.testing.assert_allclose(
            np.asarray(common.get_map("NARROW").dataobj),
            np.asarray(own.get_map("NARROW").dataobj),
            atol=1e-5,
        )

    def test_domain_change_is_a_per_target_affine_transform(self, tmp_path):
        """Which is exactly why the focal lens moves and the functional one does not."""
        _write_maps(tmp_path / "src", _unequal_support_maps())
        common = _build(tmp_path / "src", normalize="common-support")
        own = _build(tmp_path / "src", normalize="own-support")
        c = np.asarray(common.get_map("WIDE").dataobj)
        o = np.asarray(own.get_map("WIDE").dataobj)
        nz = o != 0
        slope, intercept = np.polyfit(o[nz], c[nz], 1)
        assert slope > 0
        np.testing.assert_allclose(c[nz], slope * o[nz] + intercept, atol=1e-4)

    def test_focal_scores_differ_between_domains(self, tmp_path):
        _write_maps(tmp_path / "src", _unequal_support_maps())
        common = _build(tmp_path / "src", normalize="common-support")
        own = _build(tmp_path / "src", normalize="own-support")
        lesion = np.zeros(SHAPE, dtype=bool)
        lesion[0, :2, :2] = True
        s_common = score_focal(common, lesion)
        s_own = score_focal(own, lesion)
        assert s_common["WIDE"] != pytest.approx(s_own["WIDE"], abs=1e-6)

    def test_normalize_none_leaves_raw_values(self, tmp_path):
        arrays = _unequal_support_maps()
        _write_maps(tmp_path / "src", arrays)
        refset = _build(tmp_path / "src", normalize="none")
        np.testing.assert_allclose(
            np.asarray(refset.get_map("WIDE").dataobj), arrays["WIDE"], rtol=1e-5
        )

    def test_unknown_domain_raises_before_reading_anything(self, tmp_path):
        with pytest.raises(ReferenceSetError, match="Unknown normalize"):
            _build(tmp_path / "missing", normalize="zscore")

    def test_domain_survives_save_load(self, tmp_path):
        _write_maps(tmp_path / "src", _unequal_support_maps())
        refset = _build(tmp_path / "src", normalize="own-support")
        save_set(refset, tmp_path / "cache")
        assert load_set(tmp_path / "cache").metadata["normalize"] == "own-support"


# ---------------------------------------------------------------------------
# build_set_from_roi_table
# ---------------------------------------------------------------------------


@pytest.fixture
def parcellation(tmp_path):
    data = np.zeros(SHAPE, dtype="int16")
    data[0] = 1
    data[1] = 2
    data[2] = 3
    nii = tmp_path / "parc.nii.gz"
    nib.save(nib.Nifti1Image(data, AFFINE), str(nii))
    labels = tmp_path / "labels.txt"
    labels.write_text("1 regionA\n2 regionB\n3 regionC\n")
    return nii, labels


@pytest.fixture
def roi_table(tmp_path):
    path = tmp_path / "expr.tsv"
    pd.DataFrame(
        {
            "region": ["regionA", "regionB", "regionC"],
            "G1": [1.0, 2.0, 3.0],
            "G2": [10.0, 20.0, 60.0],
        }
    ).to_csv(path, sep="\t", index=False)
    return path


def _paint(table, parcellation, normalize):
    nii, labels = parcellation
    return build_set_from_roi_table(
        table,
        parcellation_img=nii,
        parcellation_labels=labels,
        name="t",
        space="MNI152NLin6Asym",
        resolution=2.0,
        normalize=normalize,
    )


class TestRoiTableNormalize:
    def test_default_domain_is_common_support_and_is_recorded(self, roi_table, parcellation):
        refset = build_set_from_roi_table(
            roi_table,
            parcellation_img=parcellation[0],
            parcellation_labels=parcellation[1],
            name="t",
            space="MNI152NLin6Asym",
            resolution=2.0,
        )
        assert refset.metadata["normalize"] == DEFAULT_NORMALIZE

    def test_common_support_is_the_parcellation_footprint(self, roi_table, parcellation):
        refset = _paint(roi_table, parcellation, "common-support")
        painted = np.asarray(refset.get_map("G1").dataobj)
        footprint = np.asarray(nib.load(str(parcellation[0])).dataobj) > 0
        inside = painted[footprint]
        assert inside.mean() == pytest.approx(0.0, abs=1e-5)
        assert inside.std() == pytest.approx(1.0, abs=1e-5)
        # ... and nothing outside the parcellation was touched.
        assert np.all(painted[3] == 0.0)

    def test_normalize_none_keeps_already_normalized_values(self, roi_table, parcellation):
        """The documented path for tables summarized from normalized voxel maps."""
        refset = _paint(roi_table, parcellation, "none")
        painted = np.asarray(refset.get_map("G1").dataobj)
        assert np.all(painted[0] == 1.0)
        assert np.all(painted[1] == 2.0)
        assert np.all(painted[2] == 3.0)

    def test_renormalizing_re_references_relative_to_none(self, roi_table, parcellation):
        raw = _paint(roi_table, parcellation, "none")
        renorm = _paint(roi_table, parcellation, "common-support")
        lesion = np.zeros(SHAPE, dtype=bool)
        lesion[0] = True  # entirely inside regionA
        s_raw = score_focal(raw, lesion)
        s_renorm = score_focal(renorm, lesion)
        # G1 and G2 rank the same way before renormalization but not after:
        # each target is re-referenced to its own footprint mean/SD.
        assert s_raw["G1"] < s_raw["G2"]
        assert s_renorm["G1"] != pytest.approx(s_renorm["G2"], abs=1e-6)

    def test_unknown_domain_raises(self, roi_table, parcellation):
        with pytest.raises(ReferenceSetError, match="Unknown normalize"):
            _paint(roi_table, parcellation, "yes")


# ---------------------------------------------------------------------------
# Functional-lens invariance
# ---------------------------------------------------------------------------


class TestFunctionalLensIsDomainInvariant:
    def test_betas_identical_under_per_target_affine_change(self):
        """Stage-1 demeaning + timeseries standardization cancel the transform.

        Measured in the ROI-vs-voxel experiment at 6.7e-16 for the real 22
        target NT set; asserted here on synthetic data at the same scale.
        """
        rng = np.random.default_rng(7)
        n_vox, n_time = 200, 40
        x = rng.standard_normal((3, n_vox))
        bold = rng.standard_normal((n_time, n_vox))
        mask = np.ones(n_vox, dtype=bool)
        lesion_ts = rng.standard_normal(n_time)

        # A per-target affine change is what a domain switch amounts to.
        scale = np.array([0.5, 2.0, 7.0])[:, None]
        shift = np.array([-3.0, 1.5, 0.25])[:, None]

        ts_a = _stage1_timeseries(bold, x, mask)
        ts_b = _stage1_timeseries(bold, x * scale + shift, mask)

        targets = ["T1", "T2", "T3"]
        betas_a = score_functional_temporal(
            {t: ts_a[:, i] for i, t in enumerate(targets)}, lesion_ts
        )
        betas_b = score_functional_temporal(
            {t: ts_b[:, i] for i, t in enumerate(targets)}, lesion_ts
        )
        for t in targets:
            assert betas_a[t] == pytest.approx(betas_b[t], abs=1e-6)


class TestNonFiniteVoxels:
    """NaN in a source map is background, not support.

    Source maps routinely carry NaN outside the brain. Because `NaN != 0` is
    True, counting them as support made mean/sd NaN and silently turned the
    whole map NaN -- and the sd == 0 degenerate guard could not catch it,
    since `nan == 0` is False.
    """

    def test_nan_does_not_poison_the_whole_map(self):
        import numpy as np
        from lacuna.reference.normalization import apply_normalization

        a = np.array([1.0, 2.0, 3.0, np.nan])
        out, params = apply_normalization({"A": a}, "common-support", context="t")
        assert np.all(np.isfinite(out["A"])), "NaN leaked into the normalized map"
        assert np.isfinite(params["A"]["mean"]) and np.isfinite(params["A"]["sd"])
        assert out["A"][-1] == 0.0, "the NaN voxel should land on background"

    def test_nan_is_excluded_from_the_statistics(self):
        """The mean/sd must equal those of the finite voxels alone."""
        import numpy as np
        from lacuna.reference.normalization import apply_normalization

        a = np.array([1.0, 2.0, 3.0, np.nan])
        _, params = apply_normalization({"A": a}, "own-support", context="t")
        assert params["A"]["mean"] == pytest.approx(2.0)
        assert params["A"]["sd"] == pytest.approx(np.std([1.0, 2.0, 3.0]))

    def test_nan_is_not_common_support(self):
        import numpy as np
        from lacuna.reference.normalization import common_support

        mask = common_support({"A": np.array([1.0, np.nan]), "B": np.array([2.0, 3.0])})
        assert list(mask) == [True, False]

    def test_non_finite_voxels_are_reported(self, caplog):
        import logging
        import numpy as np
        from lacuna.reference.normalization import apply_normalization

        with caplog.at_level(logging.WARNING):
            apply_normalization({"A": np.array([1.0, 2.0, np.nan])}, "none", context="src")
        assert "non-finite" in caplog.text
