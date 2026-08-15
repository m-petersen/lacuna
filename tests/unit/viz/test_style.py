"""Tests for the viz style layer."""

import numpy as np
import pytest

from lacuna.viz.style import Style, semantic_cmap, value_range


class TestStyle:
    def test_defaults(self):
        style = Style()
        assert style.theme == "light"
        assert style.slice_display_mode == "z"
        assert style.dpi >= 100

    def test_dark_theme(self):
        assert Style(theme="dark").theme == "dark"


class TestSemanticCmap:
    def test_signed_maps_get_diverging(self):
        assert semantic_cmap("stat") == "RdBu_r"

    def test_load_maps_get_sequential(self):
        assert semantic_cmap("load") == "Reds"

    def test_pvalue_maps(self):
        # significance scale (1-p): forward magma, bright = significant
        assert semantic_cmap("pvalue") == "magma"

    def test_binary_maps(self):
        # sentinel name; the voxel renderer builds the actual dark-gray ->
        # white colormap object from it
        assert semantic_cmap("binary") == "lacuna_binary"

    def test_lesion_maps(self):
        # sentinel name; the voxel renderer builds a constant light-red
        # colormap from it (lesion masks on the MNI template)
        assert semantic_cmap("lesion") == "lacuna_lesion"

    def test_unknown_semantic_raises(self):
        with pytest.raises(KeyError):
            semantic_cmap("sparkles")


class TestValueRange:
    def test_signed_data_symmetric(self):
        lo, hi = value_range(np.array([-1.0, 0.5, 3.0]), signed=True)
        assert lo == -3.0 and hi == 3.0

    def test_unsigned_data_zero_based(self):
        lo, hi = value_range(np.array([0.2, 0.8]), signed=False)
        assert lo == 0.0 and hi == 0.8

    def test_all_zero_data(self):
        lo, hi = value_range(np.zeros(4), signed=True)
        assert (lo, hi) == (-1.0, 1.0)  # degenerate fallback, avoids vmin==vmax
