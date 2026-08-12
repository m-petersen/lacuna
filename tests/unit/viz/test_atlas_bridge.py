"""Tests for the lacuna->yabplot atlas bridge."""

import pytest

from lacuna.viz.atlas_bridge import UnsupportedAtlas, resolve, supported_atlases
from lacuna.viz.errors import RendererUnavailable


class TestResolve:
    def test_schaefer_supported(self):
        mapping = resolve("schaefer2018parcels400networks7")
        assert mapping.yabplot_atlas == "schaefer400"
        assert mapping.category == "cortical"
        assert mapping.transform("7Networks_LH_Vis_1") == "7Networks_LH_Vis_1"

    def test_all_schaefer_7network_variants_supported(self):
        expected = {
            "schaefer2018parcels100networks7": "schaefer100",
            "schaefer2018parcels200networks7": "schaefer200",
            "schaefer2018parcels400networks7": "schaefer400",
            "schaefer2018parcels1000networks7": "schaefer1000",
        }
        for lacuna_name, yabplot_name in expected.items():
            mapping = resolve(lacuna_name)
            assert mapping.yabplot_atlas == yabplot_name
            assert mapping.category == "cortical"

    def test_tian_s1_supported(self):
        mapping = resolve("tian2020parcels16")
        assert mapping.yabplot_atlas == "tian2020_s1"
        assert mapping.category == "subcortical"
        assert mapping.transform("HIP-rh") == "HIP-rh"

    def test_schaefer_17network_unsupported(self):
        # yabplot only ships the 7-network Schaefer labels
        # (17Networks_* names do not exist in its region lists).
        with pytest.raises(UnsupportedAtlas):
            resolve("schaefer2018parcels400networks17")

    def test_tian_higher_scales_unsupported(self):
        # yabplot only ships Tian scale S1 (16 parcels).
        for name in ("tian2020parcels32", "tian2020parcels50", "tian2020parcels54"):
            with pytest.raises(UnsupportedAtlas):
                resolve(name)

    def test_combined_schaefer_tian_unsupported(self):
        # No single yabplot atlas covers the combined cortical+subcortical
        # parcellations.
        with pytest.raises(UnsupportedAtlas):
            resolve("schaefer2018tian2020parcels416networks7")

    def test_unknown_atlas_raises(self):
        with pytest.raises(UnsupportedAtlas, match="notanatlas"):
            resolve("notanatlas")

    def test_unsupported_atlas_is_renderer_unavailable(self):
        # The report builder catches one exception type for degradation.
        assert issubclass(UnsupportedAtlas, RendererUnavailable)

    def test_error_message_lists_supported(self):
        with pytest.raises(UnsupportedAtlas, match="schaefer2018parcels400networks7"):
            resolve("notanatlas")


class TestSupportedListing:
    def test_supported_listing(self):
        listed = supported_atlases()
        assert "schaefer2018parcels400networks7" in listed
        assert "tian2020parcels16" in listed
        assert listed == sorted(listed)

    @pytest.mark.requires_network
    def test_labels_match_yabplot_exactly(self):
        """Every mapped lacuna label must transform into a valid yabplot region."""
        yabplot = pytest.importorskip("yabplot")

        from lacuna.assets.parcellations.registry import PARCELLATION_REGISTRY

        for lacuna_name in supported_atlases():
            mapping = resolve(lacuna_name)
            lacuna_labels = PARCELLATION_REGISTRY[lacuna_name].region_labels
            yabplot_labels = set(yabplot.get_atlas_regions(mapping.yabplot_atlas, mapping.category))
            transformed = {mapping.transform(label) for label in lacuna_labels}
            assert transformed == yabplot_labels, lacuna_name


@pytest.mark.requires_viz
class TestEndToEndRender:
    def test_render_through_mapping(self, tmp_path):
        import matplotlib

        matplotlib.use("Agg")
        import yabplot

        mapping = resolve("schaefer2018parcels400networks7")
        parcel_values = {
            "7Networks_LH_Vis_1": 0.9,
            "7Networks_LH_SomMot_5": 0.4,
            "7Networks_RH_Default_pCunPCC_3": -0.7,
        }
        data = {mapping.transform(label): value for label, value in parcel_values.items()}
        out = tmp_path / "cortical.png"
        yabplot.plot_cortical(
            data=data,
            atlas=mapping.yabplot_atlas,
            display_type="matplotlib",
            export_path=str(out),
        )
        assert out.is_file()
        assert out.stat().st_size > 1000
