"""Tests for VoxelMap renderers.

The nilearn slice renderer runs everywhere (matplotlib Agg). The yabplot
3-D renderer needs the viz extra + GL and is gated by requires_viz.
"""

import nibabel as nib
import numpy as np
import pytest

import lacuna.viz.renderers  # noqa: F401  (triggers registration)
from lacuna.core.data_types import VoxelMap
from lacuna.viz.registry import render
from lacuna.viz.style import Style

AFFINE_MNI2MM = np.array(
    [
        [2.0, 0, 0, -90.0],
        [0, 2.0, 0, -126.0],
        [0, 0, 2.0, -72.0],
        [0, 0, 0, 1.0],
    ]
)


@pytest.fixture
def voxel_map():
    rng = np.random.default_rng(7)
    data = rng.standard_normal((91, 109, 91)).astype("float32")
    img = nib.Nifti1Image(data, AFFINE_MNI2MM)
    return VoxelMap(name="tmap", data=img, space="MNI152NLin6Asym", resolution=2.0, metadata={})


class TestSlices:
    def test_writes_png(self, voxel_map, tmp_path):
        out = render(voxel_map, "slices", Style(), output_path=tmp_path / "s.png", semantic="stat")
        assert out == tmp_path / "s.png"
        assert out.stat().st_size > 1000

    def test_load_semantic(self, voxel_map, tmp_path):
        out = render(voxel_map, "slices", Style(), output_path=tmp_path / "l.png", semantic="load")
        assert out.is_file()

    def test_binary_semantic(self, tmp_path):
        # binary masks render with the custom dark-gray -> white colormap
        rng = np.random.default_rng(3)
        data = (rng.random((91, 109, 91)) > 0.9).astype("float32")
        mask = VoxelMap(
            name="lesion",
            data=nib.Nifti1Image(data, AFFINE_MNI2MM),
            space="MNI152NLin6Asym",
            resolution=2.0,
        )
        out = render(mask, "slices", Style(), output_path=tmp_path / "b.png", semantic="binary")
        assert out.is_file()
        assert out.stat().st_size > 1000


class TestNiivueConfig:
    def test_config_shape(self, voxel_map):
        cfg = render(
            voxel_map, "niivue", Style(), data_ref="../sub-01/anat/map.nii.gz", semantic="stat"
        )
        assert cfg["volumes"][0]["url"] == "../sub-01/anat/map.nii.gz"
        assert "colormap" in cfg["volumes"][0]
        assert cfg["volumes"][0]["cal_min"] < cfg["volumes"][0]["cal_max"]

    def test_pure_no_files_written(self, voxel_map, tmp_path):
        render(voxel_map, "niivue", Style(), data_ref="x.nii.gz", semantic="stat")
        assert list(tmp_path.iterdir()) == []

    def test_semantic_colormaps(self, voxel_map):
        # niivue's own vocabulary (verified against the vendored bundle):
        # stat -> blue2red (diverging), pvalue -> magma, binary -> gray,
        # everything else -> redyell (sequential)
        expected = {"stat": "blue2red", "pvalue": "magma", "binary": "gray", "load": "redyell"}
        for semantic, cmap in expected.items():
            cfg = render(voxel_map, "niivue", Style(), data_ref="x.nii.gz", semantic=semantic)
            assert cfg["volumes"][0]["colormap"] == cmap, semantic


@pytest.mark.requires_viz
class TestSurface3D:
    def test_writes_png(self, voxel_map, tmp_path):
        out = render(
            voxel_map, "surface3d", Style(), output_path=tmp_path / "v.png", semantic="stat"
        )
        assert out.is_file()
        assert out.stat().st_size > 1000
