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

    def _spy_plot_stat_map(self, monkeypatch, tmp_path):
        from nilearn import plotting

        captured = {}

        class FakeDisplay:
            def savefig(self, path, **kwargs):
                (tmp_path / "out.png").write_bytes(b"png")

            def close(self):
                pass

        def fake(img, **kwargs):
            captured.update(kwargs)
            return FakeDisplay()

        monkeypatch.setattr(plotting, "plot_stat_map", fake)
        return captured

    def test_threshold_defaults_to_epsilon(self, voxel_map, tmp_path, monkeypatch):
        # exact-zero voxels must be transparent so the MNI template shows
        # through — the default threshold is a tiny epsilon, not None
        captured = self._spy_plot_stat_map(monkeypatch, tmp_path)
        render(voxel_map, "slices", Style(), output_path=tmp_path / "s.png", semantic="stat")
        assert captured["threshold"] == 1e-6
        # without an explicit bg_img the kwarg must be OMITTED (nilearn
        # treats bg_img=None as "no background at all", not "default")
        assert "bg_img" not in captured

    def test_bg_img_forwarded_when_given(self, voxel_map, tmp_path, monkeypatch):
        # the report builder passes the same cached MNI T1 that backs the
        # niivue underlay — one brain everywhere
        captured = self._spy_plot_stat_map(monkeypatch, tmp_path)
        template = tmp_path / "mni152_t1_2mm.nii.gz"
        render(
            voxel_map,
            "slices",
            Style(),
            output_path=tmp_path / "s.png",
            semantic="stat",
            bg_img=template,
        )
        assert captured["bg_img"] == template

    def test_threshold_explicit_override(self, voxel_map, tmp_path, monkeypatch):
        captured = self._spy_plot_stat_map(monkeypatch, tmp_path)
        render(
            voxel_map,
            "slices",
            Style(),
            output_path=tmp_path / "s.png",
            semantic="stat",
            threshold=0.5,
        )
        assert captured["threshold"] == 0.5

    def test_lesion_semantic_constant_light_red(self, tmp_path, monkeypatch):
        # lesions draw as a constant light-red overlay on the template
        captured = self._spy_plot_stat_map(monkeypatch, tmp_path)
        rng = np.random.default_rng(3)
        data = (rng.random((91, 109, 91)) > 0.9).astype("float32")
        mask = VoxelMap(
            name="lesion",
            data=nib.Nifti1Image(data, AFFINE_MNI2MM),
            space="MNI152NLin6Asym",
            resolution=2.0,
        )
        render(mask, "slices", Style(), output_path=tmp_path / "l.png", semantic="lesion")
        cmap = captured["cmap"]
        assert cmap.name == "lacuna_lesion"
        # constant color: both ends of the colormap are the same light red
        assert cmap(0.0) == cmap(1.0)
        assert captured["colorbar"] is False  # constant color: colorbar is noise
        assert captured["threshold"] == 1e-6  # zero stays transparent

    def test_lesion_semantic_renders_png(self, tmp_path):
        rng = np.random.default_rng(3)
        data = (rng.random((91, 109, 91)) > 0.9).astype("float32")
        mask = VoxelMap(
            name="lesion",
            data=nib.Nifti1Image(data, AFFINE_MNI2MM),
            space="MNI152NLin6Asym",
            resolution=2.0,
        )
        out = render(mask, "slices", Style(), output_path=tmp_path / "l.png", semantic="lesion")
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
        # stat -> redyell + blue2cyan for negatives (diverging via
        # colormapNegative so exact-zero voxels stay transparent),
        # load -> red (single-hue intensity ramp, the bundle's closest
        # relative of matplotlib Reds — the low end is transparent over
        # the T1, so only the red family reads), pvalue -> forward magma
        # (significance views show 1-p, so bright = high = significant,
        # matching the static magma slices), binary -> gray, lesion ->
        # red, everything else -> redyell (sequential)
        expected = {
            "stat": "redyell",
            "pvalue": "magma",
            "binary": "gray",
            "lesion": "red",
            "load": "red",
        }
        for semantic, cmap in expected.items():
            cfg = render(voxel_map, "niivue", Style(), data_ref="x.nii.gz", semantic=semantic)
            assert cfg["volumes"][0]["colormap"] == cmap, semantic

    def test_stat_uses_negative_colormap_with_epsilon_floor(self, voxel_map):
        # signed maps: positives redyell from epsilon, negatives via
        # colormapNegative — a symmetric cal range around 0 would paint
        # every zero voxel with the colormap midpoint and hide the
        # anatomy underneath
        cfg = render(voxel_map, "niivue", Style(), data_ref="x.nii.gz", semantic="stat")
        overlay = cfg["volumes"][0]
        assert overlay["colormapNegative"] == "blue2cyan"
        assert 0 < overlay["cal_min"] <= 1e-6
        assert overlay["cal_max"] > 0

    def test_unsigned_overlays_floor_cal_min_at_epsilon(self, voxel_map):
        for semantic in ("load", "pvalue", "binary", "lesion"):
            cfg = render(voxel_map, "niivue", Style(), data_ref="x.nii.gz", semantic=semantic)
            overlay = cfg["volumes"][0]
            assert 0 < overlay["cal_min"] <= 1e-6, semantic
            assert "colormapNegative" not in overlay, semantic

    def test_cal_overrides(self, voxel_map):
        # significance views pin the color ramp to [1-alpha, 1] instead of
        # the epsilon..data-max default
        cfg = render(
            voxel_map,
            "niivue",
            Style(),
            data_ref="x.nii.gz",
            semantic="pvalue",
            cal_min=0.95,
            cal_max=1.0,
        )
        overlay = cfg["volumes"][0]
        assert overlay["cal_min"] == 0.95
        assert overlay["cal_max"] == 1.0

    def test_bg_ref_adds_template_underlay_first(self, voxel_map):
        cfg = render(
            voxel_map,
            "niivue",
            Style(),
            data_ref="../sub-01/anat/map.nii.gz",
            semantic="stat",
            bg_ref="assets/mni_t1_brain.nii.gz",
        )
        base, overlay = cfg["volumes"]
        assert base["url"] == "assets/mni_t1_brain.nii.gz"
        assert base["colormap"] == "gray"
        assert base["opacity"] == 1.0
        assert "cal_min" not in base and "cal_max" not in base
        assert overlay["url"] == "../sub-01/anat/map.nii.gz"

    def test_overlay_opacity(self, voxel_map):
        # overlays sit at 0.8 over the anatomy; lesions lighter at 0.6
        cfg = render(voxel_map, "niivue", Style(), data_ref="x.nii.gz", semantic="stat")
        assert cfg["volumes"][0]["opacity"] == 0.8
        cfg = render(voxel_map, "niivue", Style(), data_ref="x.nii.gz", semantic="lesion")
        assert cfg["volumes"][0]["opacity"] == 0.6


@pytest.mark.requires_viz
class TestSurface3D:
    def test_writes_png(self, voxel_map, tmp_path):
        out = render(
            voxel_map, "surface3d", Style(), output_path=tmp_path / "v.png", semantic="stat"
        )
        assert out.is_file()
        assert out.stat().st_size > 1000
