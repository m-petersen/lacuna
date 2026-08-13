"""Integration: build reports over realistic outputs with real rendering.

The nilearn/static path runs everywhere; yabplot 3-D rendering is gated
by requires_viz.
"""

import re

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lacuna.cli.main import main

pytestmark = [pytest.mark.integration]

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
REGIONS = ["regionA", "regionB", "regionC"]


def write_nifti(path, seed=0, shape=(20, 24, 20)):
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(rng.random(shape).astype("float32"), AFFINE), path)
    return path


def write_parcelstats(path, seed=0):
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"region": REGIONS, "value": rng.random(len(REGIONS))}).to_csv(
        path, sep="\t", index=False
    )
    return path


@pytest.fixture
def full_tree(tmp_path):
    root = tmp_path / "derivatives"
    for i, sub in enumerate(["sub-01", "sub-02", "sub-03"]):
        anat = root / sub / "anat"
        write_nifti(
            anat / f"{sub}_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz",
            seed=i,
            shape=(20, 24, 20),
        )
        write_parcelstats(anat / f"{sub}_atlas-testatlas_method-fd_parcelstats.tsv", seed=i)
        write_nifti(anat / f"{sub}_label-lesion_space-MNI152NLin6Asym_mask.nii.gz", seed=30 + i)
    return root


def test_end_to_end_report_generation(full_tree):
    assert main(["report", str(full_tree)]) == 0
    reports = full_tree / "reports"
    pages = sorted(p.name for p in reports.glob("*.html"))
    assert "index.html" in pages
    assert sum(1 for p in pages if p.startswith("sub-")) == 3
    # every image referenced by the pages exists
    for page in reports.glob("*.html"):
        html = page.read_text()
        for src in re.findall(r'<img[^>]+src="([^"]+)"', html):
            assert (reports / src).is_file(), f"{page.name} references missing {src}"


def test_bundle_report_has_no_local_references(full_tree):
    assert main(["report", str(full_tree), "--bundle", "--overwrite"]) == 0
    bundle = full_tree / "reports" / "sub-01_report.bundle.html"
    html = bundle.read_text()
    assert "data:application/octet-stream;base64," in html
    local_refs = re.findall(r'(?:src|href)="(?!data:|#)([^"]+)"', html)
    assert local_refs == [], f"bundle has local refs: {local_refs}"


@pytest.mark.requires_viz
def test_yabplot_static_render_in_report(full_tree):
    # with GL available, at least one 3-D surface figure must be produced
    assert main(["report", str(full_tree), "--overwrite"]) == 0
    assets = full_tree / "reports" / "assets"
    pngs = list(assets.rglob("*.png"))
    assert pngs, "no static figures produced"
