"""The pattern/density contract on ReferenceMapSet."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from lacuna.refmaps.errors import RefmapError
from lacuna.refmaps.types import ReferenceMapSet

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])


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
        with pytest.raises(RefmapError, match="does not record"):
            refset.normalization_params()
