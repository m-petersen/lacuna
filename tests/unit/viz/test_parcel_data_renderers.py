"""Tests for ParcelData renderers."""

import pytest

import lacuna.viz.renderers  # noqa: F401
from lacuna.core.data_types import ParcelData
from lacuna.viz.errors import RendererUnavailable
from lacuna.viz.registry import render
from lacuna.viz.style import Style


@pytest.fixture
def parcel_data():
    return ParcelData(
        name="fd overlap",
        data={"regionB": 0.8, "regionA": 0.2, "regionC": 0.5},
        parcel_names=["testatlas"],
        aggregation_method="percent",
    )


class TestTable:
    def test_html_table_sorted_desc(self, parcel_data):
        html = render(parcel_data, "table", Style(), semantic="load")
        assert "<table" in html
        # sorted by value descending: regionB before regionC before regionA
        assert html.index("regionB") < html.index("regionC") < html.index("regionA")

    def test_values_formatted(self, parcel_data):
        html = render(parcel_data, "table", Style(), semantic="load")
        assert "0.800" in html

    def test_bar_widths_embedded(self, parcel_data):
        html = render(parcel_data, "table", Style(), semantic="load")
        assert "width:100.0%" in html  # max value gets full bar

    def test_top_n_limits_rows(self, parcel_data):
        html = render(parcel_data, "table", Style(), semantic="load", top_n=1)
        assert "regionB" in html and "regionA" not in html

    def test_region_names_escaped(self):
        pd_obj = ParcelData(name="x", data={"<script>alert(1)</script>": 1.0})
        html = render(pd_obj, "table", Style(), semantic="load")
        assert "<script>alert" not in html

    def test_stat_semantic_sorts_by_magnitude(self):
        pd_obj = ParcelData(name="stats", data={"a": -5.0, "b": 0.3})
        html = render(pd_obj, "table", Style(), semantic="stat")
        assert html.index("a") < html.index("b")
        assert "neg" in html  # negative value gets the neg bar class

    def test_nan_value_zero_width(self):
        pd_obj = ParcelData(name="stats", data={"a": float("nan"), "b": 2.0})
        html = render(pd_obj, "table", Style(), semantic="stat")
        assert "nan%" not in html


class TestSurfaceUnsupportedAtlas:
    def test_unsupported_atlas_raises_unavailable(self, parcel_data, tmp_path):
        with pytest.raises(RendererUnavailable, match="testatlas"):
            render(
                parcel_data,
                "surface",
                Style(),
                output_path=tmp_path / "s.png",
                atlas_name="testatlas",
                semantic="load",
            )


@pytest.mark.requires_viz
@pytest.mark.requires_network
class TestSurfaceReal:
    def test_schaefer100_surface_renders(self, tmp_path):
        # real yabplot render through the bridge (identity labels)
        import yabplot

        regions = yabplot.get_atlas_regions("schaefer100", "cortical")
        data = {name: float(i) for i, name in enumerate(regions[:10])}
        pd_obj = ParcelData(name="demo", data=data, parcel_names=["schaefer"])
        out = render(
            pd_obj,
            "surface",
            Style(),
            output_path=tmp_path / "surf.png",
            atlas_name="schaefer2018parcels100networks7",
            semantic="load",
        )
        assert out.is_file() and out.stat().st_size > 10000
