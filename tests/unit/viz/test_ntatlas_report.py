"""Tests for the prepare-time NT atlas report (`lacuna.viz.ntatlas`).

One row per target with the NT map, the functional network map, and the
structural network map side by side, grouped by NT system (alphabetical)
with targets alphabetical within each system; targets outside the bundled
collection's systems land in a trailing "Other" group. Panels whose input
is not built yet render a placeholder instead of an image.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from lacuna.refmaps.store import save_set
from lacuna.refmaps.types import ReferenceMapSet
from lacuna.viz.ntatlas import NTATLAS_REPORT_FILENAME, build_ntatlas_report

MASK_SHAPE = (4, 4, 4)
MASK_AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])


def _tiny_img(seed: int) -> nib.Nifti1Image:
    rng = np.random.default_rng(seed)
    data = rng.standard_normal(MASK_SHAPE).astype(np.float32)
    return nib.Nifti1Image(data, MASK_AFFINE)


@pytest.fixture
def atlas_dir(tmp_path):
    """Flat atlas with D1 (Dopamine), 5HT1a (Serotonin) and FOO (no system);
    a functional network map exists for D1 only, no structural maps."""
    refset = ReferenceMapSet(
        name="nt",
        maps={"D1": _tiny_img(1), "5HT1a": _tiny_img(2), "FOO": _tiny_img(3)},
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="neurotransmitter",
        metadata={
            # FOO deliberately absent: rows without provenance render fine.
            "target_to_map_id": {
                "D1": "target-D1_tracer-sch23390_n-13_dx-hc_pub-kaller2017",
                "5HT1a": "target-5HT1a_tracer-way100635_n-35_dx-hc_pub-savli2012",
            }
        },
    )
    out = tmp_path / "atlas"
    save_set(refset, out)
    nib.save(_tiny_img(4), out / "target-D1_lens-functional_networkmap.nii.gz")
    return out


class TestBuildNtatlasReport:
    def test_report_layout_grouping_and_placeholders(self, atlas_dir):
        path = build_ntatlas_report(atlas_dir)
        assert path == atlas_dir / NTATLAS_REPORT_FILENAME
        assert path.exists()
        html = path.read_text()

        # All targets present.
        for target in ("D1", "5HT1a", "FOO"):
            assert target in html

        # System grouping, alphabetical, with 'Other' last.
        i_dop = html.index("Dopamine")
        i_ser = html.index("Serotonin")
        i_other = html.index("Other")
        assert i_dop < i_ser < i_other

        # Rendered panels: 3 NT maps + 1 functional network map = 4 images.
        assert html.count("<img") == 4
        # Missing panels are placeholders: D1 structural + 5HT1a func/struct
        # + FOO func/struct = 5.
        assert html.count("not built") == 5

    def test_per_target_source_attribution_is_shown(self, atlas_dir):
        """The NiSpace per-map provenance (tracer, n, publication) survives
        the fetch and must be credited per target row."""
        html = build_ntatlas_report(atlas_dir).read_text()
        assert "sch23390" in html
        assert "kaller2017" in html
        assert "n = 13" in html
        assert "savli2012" in html

    def test_captions_state_scale_and_masking(self, atlas_dir):
        html = build_ntatlas_report(atlas_dir).read_text()
        assert "z-scored" in html
        assert "GM-masked for display" in html
        # The structural panel must NOT claim GM masking (it is WM density).
        assert "track density" in html

    def test_report_is_self_contained(self, atlas_dir):
        html = build_ntatlas_report(atlas_dir).read_text()
        # Embedded images, no file references a browser would have to fetch.
        assert "data:image/png;base64," in html
        assert 'src="target-' not in html


class TestFingerprintRadar:
    def test_axis_order_is_system_then_alphabet(self):
        from lacuna.viz.ntatlas import fingerprint_axis_order

        # Dopamine (D1, DAT) < Serotonin (5HT1a) alphabetically by system;
        # unknown targets trail in 'Other'.
        ordered = fingerprint_axis_order(["5HT1a", "FOO", "DAT", "D1"])
        assert ordered == ["D1", "DAT", "5HT1a", "FOO"]

    def test_radar_renders_png_with_nans(self, tmp_path):
        from lacuna.viz.ntatlas import render_fingerprint_radar

        values = {"D1": 0.4, "DAT": -0.2, "5HT1a": float("nan"), "FOO": 0.1}
        out = render_fingerprint_radar(
            values, title="functional lens", output_path=tmp_path / "radar.png"
        )
        assert out.exists()
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
