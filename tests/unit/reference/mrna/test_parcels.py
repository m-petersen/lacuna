"""Combining NiSpace's cortical and subcortical parcellations."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.mrna.parcels import combine_parcellations

AFFINE = np.diag([1.0, 1.0, 1.0, 1.0])


def _image(data):
    return nib.Nifti1Image(np.asarray(data, dtype=np.int16), AFFINE)


class TestCombineParcellations:
    def test_subcortical_labels_are_offset_after_the_cortical_ones(self):
        cortex = _image([[[1, 2]], [[0, 0]]])
        subcortex = _image([[[0, 0]], [[1, 2]]])
        image, labels = combine_parcellations(cortex, ["ctxA", "ctxB"], subcortex, ["subA", "subB"])
        data = np.asarray(image.dataobj)
        assert sorted(set(data.ravel().tolist()) - {0}) == [1, 2, 3, 4]
        assert labels == ["ctxA", "ctxB", "subA", "subB"]
        assert data[1, 0, 0] == 3  # subcortical label 1 -> 3

    def test_subcortex_wins_contested_voxels(self):
        """The two atlases overlap on ~1076 voxels in the real data."""
        cortex = _image([[[1, 1]]])
        subcortex = _image([[[0, 1]]])
        image, _ = combine_parcellations(cortex, ["ctxA"], subcortex, ["subA"])
        data = np.asarray(image.dataobj)
        assert data[0, 0, 0] == 1  # uncontested cortex
        assert data[0, 0, 1] == 2  # contested -> subcortex

    def test_reports_how_many_voxels_were_contested(self, caplog):
        cortex = _image([[[1, 1]]])
        subcortex = _image([[[0, 1]]])
        with caplog.at_level("INFO"):
            combine_parcellations(cortex, ["ctxA"], subcortex, ["subA"])
        assert "contested" in caplog.text

    def test_grid_mismatch_raises(self):
        cortex = _image([[[1, 2]]])
        subcortex = nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.int16), AFFINE)
        with pytest.raises(ReferenceSetError, match="grid"):
            combine_parcellations(cortex, ["a", "b"], subcortex, ["x"])

    def test_label_count_must_match_the_image(self):
        cortex = _image([[[1, 2]]])
        subcortex = _image([[[0, 0]]])
        with pytest.raises(ReferenceSetError, match="label"):
            combine_parcellations(cortex, ["only-one"], subcortex, [])
