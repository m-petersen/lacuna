"""The pattern/density contract on ReferenceMapSet."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.types import ReferenceMapSet

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
IJK = np.array([[0, 0, 0], [0, 0, 1], [1, 1, 1]])


def _set(values_by_target, metadata=None, density=None):
    maps = {
        target: nib.Nifti1Image(np.asarray(values, dtype=np.float32).reshape(2, 2, 2), AFFINE)
        for target, values in values_by_target.items()
    }
    kwargs = {}
    if density is not None:
        kwargs["density_maps"] = {
            target: nib.Nifti1Image(np.asarray(v, dtype=np.float32).reshape(2, 2, 2), AFFINE)
            for target, v in density.items()
        }
    return ReferenceMapSet(
        name="s",
        maps=maps,
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="test",
        metadata=metadata or {},
        **kwargs,
    )


class TestPatternMap:
    def test_pattern_map_returns_the_stored_map(self):
        refset = _set({"A": np.arange(8)})
        assert refset.pattern_map("A") is refset.maps["A"]

    def test_unknown_target_raises(self):
        refset = _set({"A": np.arange(8)})
        with pytest.raises(KeyError):
            refset.pattern_map("B")


class TestNormalizationParams:
    def test_recorded_params_are_returned(self):
        refset = _set(
            {"A": np.arange(8)},
            metadata={
                "normalize": "common-support",
                "normalize_params": {"A": {"mean": 3.0, "sd": 2.0}},
            },
        )
        assert refset.normalization_params() == {"A": (3.0, 2.0)}

    def test_unnormalized_set_is_the_identity(self):
        refset = _set({"A": np.arange(8)}, metadata={"normalize": "none"})
        assert refset.normalization_params() == {"A": (0.0, 1.0)}

    def test_normalized_without_params_raises(self):
        refset = _set({"A": np.arange(8)}, metadata={"normalize": "common-support"})
        with pytest.raises(ReferenceSetError, match="does not record"):
            refset.normalization_params()

    def test_partial_params_fall_through_to_the_raise(self):
        """Parameters for SOME targets cannot invert the set: the >= guard
        must reject them rather than inverting the covered ones."""
        refset = _set(
            {"A": np.arange(8), "B": np.arange(8)},
            metadata={
                "normalize": "common-support",
                "normalize_params": {"A": {"mean": 3.0, "sd": 2.0}},
            },
        )
        with pytest.raises(ReferenceSetError, match="does not record"):
            refset.normalization_params()

    def test_non_dict_params_fall_through_to_the_raise(self):
        refset = _set(
            {"A": np.arange(8)},
            metadata={
                "normalize": "common-support",
                "normalize_params": [{"mean": 3.0, "sd": 2.0}],
            },
        )
        with pytest.raises(ReferenceSetError, match="does not record"):
            refset.normalization_params()

    def test_target_order_follows_the_set(self):
        """Callers zip these against target-ordered arrays, so order matters."""
        targets = ("Z", "A", "M")
        refset = _set(
            {t: np.arange(8) for t in targets},
            metadata={
                "normalize": "common-support",
                "normalize_params": {t: {"mean": 0.0, "sd": 1.0} for t in targets},
            },
        )
        assert list(refset.normalization_params()) == ["Z", "A", "M"]


class TestDensityValuesAffine:
    def test_inverts_the_recorded_normalization(self):
        # pattern values 0..7 reshaped (2,2,2); mean 3, sd 2 -> raw = v * 2 + 3
        refset = _set(
            {"A": np.arange(8)},
            metadata={
                "normalize": "common-support",
                "normalize_params": {"A": {"mean": 3.0, "sd": 2.0}},
            },
        )
        # voxels (0,0,0), (0,0,1), (1,1,1) hold pattern 0, 1, 7
        assert refset.density_values("A", IJK) == pytest.approx([0.0, 5.0, 17.0])

    def test_exact_zeros_stay_zero(self):
        """Zero is background, not a value: it was never shifted."""
        refset = _set(
            {"A": np.zeros(8)},
            metadata={
                "normalize": "common-support",
                "normalize_params": {"A": {"mean": 3.0, "sd": 2.0}},
            },
        )
        assert refset.density_values("A", IJK) == pytest.approx([0.0, 0.0, 0.0])

    def test_degenerate_target_passes_through(self):
        """sd == 0 marks a target normalization zeroed out; nothing to invert."""
        refset = _set(
            {"A": np.arange(8)},
            metadata={
                "normalize": "common-support",
                "normalize_params": {"A": {"mean": 3.0, "sd": 0.0}},
            },
        )
        assert refset.density_values("A", IJK) == pytest.approx([0.0, 1.0, 7.0])


class TestStoredDensity:
    def test_stored_density_wins_over_the_affine_inverse(self):
        refset = _set(
            {"A": np.arange(8)},
            metadata={
                "normalize": "common-support",
                "normalize_params": {"A": {"mean": 3.0, "sd": 2.0}},
            },
            density={"A": np.arange(8) * 10},
        )
        # 0, 10, 70 from the density map -- NOT 0, 5, 17 from the inverse
        assert refset.density_values("A", IJK) == pytest.approx([0.0, 10.0, 70.0])

    def test_stored_density_needs_no_normalization_params(self):
        """A pattern with no affine inverse is fine when a density is stored."""
        refset = _set(
            {"A": np.arange(8)},
            metadata={"normalize": "per-gene-zscore"},  # not invertible per target
            density={"A": np.arange(8) * 10},
        )
        assert refset.density_values("A", IJK) == pytest.approx([0.0, 10.0, 70.0])

    def test_round_trips_through_save_and_load(self, tmp_path):
        from lacuna.reference.store import load_set, save_set

        refset = _set(
            {"A": np.arange(8)},
            metadata={"normalize": "none"},
            density={"A": np.arange(8) * 10},
        )
        save_set(refset, tmp_path / "set")
        loaded = load_set(tmp_path / "set")
        assert loaded.density_values("A", IJK) == pytest.approx([0.0, 10.0, 70.0])

    def test_a_set_without_densities_round_trips_unchanged(self, tmp_path):
        """The common case: ntp sets carry no stored densities."""
        from lacuna.reference.store import load_set, save_set

        refset = _set({"A": np.arange(8)}, metadata={"normalize": "none"})
        save_set(refset, tmp_path / "set")
        loaded = load_set(tmp_path / "set")
        assert loaded.density_maps == {}
        assert loaded.density_values("A", IJK) == pytest.approx([0.0, 1.0, 7.0])
