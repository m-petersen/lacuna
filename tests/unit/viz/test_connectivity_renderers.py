"""Tests for ConnectivityMatrix renderers."""

import numpy as np
import pytest

import lacuna.viz.renderers  # noqa: F401
from lacuna.core.data_types import ConnectivityMatrix
from lacuna.viz.registry import render
from lacuna.viz.style import Style


@pytest.fixture
def matrix():
    rng = np.random.default_rng(3)
    m = rng.random((4, 4))
    m = (m + m.T) / 2
    return ConnectivityMatrix(
        name="conn",
        matrix=m,
        region_labels=["r1", "r2", "r3", "r4"],
    )


class TestHeatmap:
    def test_writes_png(self, matrix, tmp_path):
        out = render(matrix, "heatmap", Style(), output_path=tmp_path / "h.png")
        assert out.is_file() and out.stat().st_size > 1000

    def test_many_labels_omitted(self, tmp_path):
        rng = np.random.default_rng(4)
        m = rng.random((40, 40))
        big = ConnectivityMatrix(name="big", matrix=m, region_labels=[f"r{i}" for i in range(40)])
        out = render(big, "heatmap", Style(), output_path=tmp_path / "b.png")
        assert out.is_file()
