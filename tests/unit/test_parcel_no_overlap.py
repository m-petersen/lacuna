"""Regression: an atlas that overlaps none of the data grid reports zero.

When the atlas, resampled to the data grid, retains no regions -- the data
grid covers none of the atlas regions -- aggregation must report zero for
every region rather than fail (nilearn >= 0.14 raised "No label left after
resampling" here, which lacuna used to catch).
"""

import nibabel as nib
import numpy as np

from lacuna.analysis.parcel_aggregation import ParcelAggregation


def _atlas_outside_source():
    """A 2-region atlas whose regions lie beyond the source's field of view."""
    atlas = np.zeros((20, 10, 10), dtype=np.int16)
    atlas[12:15, 2:5, 2:5] = 1
    atlas[16:19, 5:8, 5:8] = 2
    atlas_img = nib.Nifti1Image(atlas, np.eye(4))
    source = np.zeros((10, 10, 10), dtype=np.float32)  # covers x 0..9 only
    source[3, 3, 3] = 1.0
    source_img = nib.Nifti1Image(source, np.eye(4))
    return source_img, atlas_img, {1: "RegionA", 2: "RegionB"}


def test_no_overlap_returns_zero_for_all_regions():
    source_img, atlas_img, labels = _atlas_outside_source()
    result = ParcelAggregation(aggregation="percent")._aggregate_3d_atlas(
        source_img, atlas_img, labels, voxel_volume_mm3=1.0
    )
    assert result == {"RegionA": 0.0, "RegionB": 0.0}


def test_partial_overlap_keeps_only_the_covered_region():
    source_img, atlas_img, labels = _atlas_outside_source()
    data = np.asarray(atlas_img.dataobj).copy()
    data[2:5, 2:5, 2:5] = 1  # move RegionA inside the field of view
    data[12:15] = 0
    atlas_img = nib.Nifti1Image(data, atlas_img.affine)
    result = ParcelAggregation(aggregation="percent")._aggregate_3d_atlas(
        source_img, atlas_img, labels, voxel_volume_mm3=1.0
    )
    assert list(result) == ["RegionA"]
    assert np.isclose(result["RegionA"], 100 / 27)
