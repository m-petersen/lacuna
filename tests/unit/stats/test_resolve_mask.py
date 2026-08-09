"""Tests for brain mask resolution (user-supplied or bundled default)."""

import numpy as np
import pytest

from lacuna.stats.errors import StatisticsError
from lacuna.stats.scaffold import resolve_mask

from .conftest import write_nifti


@pytest.fixture
def voxel_inputs(tmp_path):
    inputs = []
    for i, sub in enumerate(["sub-01", "sub-02"]):
        path = write_nifti(
            tmp_path / f"{sub}_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz",
            seed=i,
        )
        inputs.append((sub, path))
    return inputs


class TestResolveMask:
    def test_user_mask_matching_grid(self, voxel_inputs, tmp_path):
        mask = write_nifti(tmp_path / "mask.nii.gz", seed=9)
        assert resolve_mask(voxel_inputs, mask) == mask

    def test_user_mask_grid_mismatch_raises(self, voxel_inputs, tmp_path):
        mask = write_nifti(tmp_path / "mask.nii.gz", seed=9, shape=(4, 4, 4))
        with pytest.raises(StatisticsError, match="mask"):
            resolve_mask(voxel_inputs, mask)

    def test_user_mask_affine_mismatch_raises(self, voxel_inputs, tmp_path):
        mask = write_nifti(tmp_path / "mask.nii.gz", seed=9, affine=np.diag([1.0, 1.0, 1.0, 1.0]))
        with pytest.raises(StatisticsError, match="mask"):
            resolve_mask(voxel_inputs, mask)

    def test_default_mask_from_bundled_registry(self, voxel_inputs, tmp_path, monkeypatch):
        bundled = write_nifti(tmp_path / "bundled_mask.nii.gz", seed=9)
        calls = {}

        def fake_load(space, resolution, **kwargs):
            calls["space"], calls["resolution"] = space, resolution
            return bundled

        monkeypatch.setattr("lacuna.assets.masks.loader.load_brain_mask", fake_load)
        assert resolve_mask(voxel_inputs, None) == bundled
        assert calls["space"] == "MNI152NLin6Asym"
        assert calls["resolution"] == 2.0

    def test_default_mask_grid_mismatch_raises(self, voxel_inputs, tmp_path, monkeypatch):
        bundled = write_nifti(tmp_path / "bundled_mask.nii.gz", seed=9, shape=(4, 4, 4))
        monkeypatch.setattr("lacuna.assets.masks.loader.load_brain_mask", lambda *a, **k: bundled)
        with pytest.raises(StatisticsError, match="--mask"):
            resolve_mask(voxel_inputs, None)

    def test_no_space_entity_requires_mask(self, tmp_path):
        path = write_nifti(tmp_path / "sub-01_method-fnm_desc-tmap_statmap.nii.gz")
        with pytest.raises(StatisticsError, match="--mask"):
            resolve_mask([("sub-01", path)], None)

    def test_unknown_space_requires_mask(self, voxel_inputs, monkeypatch):
        def fake_load(space, resolution, **kwargs):
            raise KeyError(space)

        monkeypatch.setattr("lacuna.assets.masks.loader.load_brain_mask", fake_load)
        with pytest.raises(StatisticsError, match="--mask"):
            resolve_mask(voxel_inputs, None)
