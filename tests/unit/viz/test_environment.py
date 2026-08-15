"""Sanity checks for the viz package skeleton."""

import subprocess
import sys
from pathlib import Path

import lacuna.viz


def test_viz_imports_without_heavy_deps():
    """No VTK/OpenGL stack anywhere: reports run on the core deps alone."""
    assert lacuna.viz.VizError is not None

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import lacuna.viz, sys; "
            "assert 'pyvista' not in sys.modules and 'vtkmodules' not in sys.modules",
        ],
        check=True,
    )


def test_niivue_asset_vendored():
    asset = Path(lacuna.viz.__file__).parent / "report" / "assets" / "niivue.umd.js"
    assert asset.is_file()
    assert asset.stat().st_size > 100_000
    with asset.open(errors="ignore") as f:
        head = f.read(500)
    assert "<html" not in head.lower()
