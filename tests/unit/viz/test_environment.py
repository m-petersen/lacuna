"""Sanity checks for the viz package skeleton."""

from pathlib import Path

import lacuna.viz


def test_viz_imports_without_heavy_deps():
    import sys

    assert "lacuna.viz" in sys.modules
    assert lacuna.viz.VizError is not None


def test_niivue_asset_vendored():
    asset = Path(lacuna.viz.__file__).parent / "report" / "assets" / "niivue.umd.js"
    assert asset.is_file()
    assert asset.stat().st_size > 100_000
    head = asset.read_text(errors="ignore")[:500]
    assert "<html" not in head.lower()
