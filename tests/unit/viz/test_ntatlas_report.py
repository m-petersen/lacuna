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

from lacuna.reference.store import save_set
from lacuna.reference.types import ReferenceMapSet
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

    def test_only_the_raw_nt_panel_claims_gm_masking(self, atlas_dir):
        """GM masking is display-only and applies to the tracer maps alone.

        A tracer map is a gray-matter measurement, so its CSF fringe is
        spill-in. The functional network map is a whole-brain correlation map
        and the structural one is white-matter track density -- masking either
        to gray matter would hide the tissue those lenses actually score.
        """
        html = build_ntatlas_report(atlas_dir).read_text()
        assert "z-scored" in html
        assert "weighted track density" in html
        # The captions repeat once per target row, so compare counts rather
        # than positions: every GM-masked claim must belong to an NT panel.
        assert html.count("GM-masked") == html.count("NT map (z-scored")
        assert html.count("NT map (z-scored") >= 1
        for other in ("Functional network map (", "Structural network map ("):
            start = html.index(other)
            assert "GM-masked" not in html[start : html.index("</div>", start)]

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


class TestOverlapRadar:
    def test_overlap_radar_renders_png(self, tmp_path):
        from lacuna.viz.ntatlas import render_fingerprint_overlap_radar

        values_by_lens = {
            "focal": {"D1": 0.4, "DAT": -0.2, "5HT1a": 1.0},
            "functional": {"D1": 0.1, "DAT": 0.3, "5HT1a": float("nan")},
        }
        out = render_fingerprint_overlap_radar(
            values_by_lens, title="nt lens overlap", output_path=tmp_path / "overlap.png"
        )
        assert out.exists()
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_lens_variants_get_distinct_colors(self):
        """'structural (mean)' and 'structural (share)' must not share a
        color: the first variant of a lens keeps the lens color, later
        variants take fallback colors."""
        from lacuna.viz.ntatlas import LENS_COLORS, _overlap_colors

        colors = _overlap_colors(["focal", "structural (mean)", "structural (share)"])
        assert colors["focal"] == LENS_COLORS["focal"]
        assert colors["structural (mean)"] == LENS_COLORS["structural"]
        assert colors["structural (share)"] != colors["structural (mean)"]
        assert len(set(colors.values())) == 3

    def test_overlap_requires_at_least_two_lenses(self, tmp_path):
        from lacuna.viz.ntatlas import render_fingerprint_overlap_radar

        with pytest.raises(ValueError, match="at least two"):
            render_fingerprint_overlap_radar(
                {"focal": {"D1": 1.0}}, title="x", output_path=tmp_path / "o.png"
            )


class TestNtfTableRendering:
    def test_target_header_and_signed_value_ordering(self):
        """ntf tables label the rows 'target' and rank by signed value
        descending -- a large negative must sort last, not first."""
        from lacuna.core.data_types import ParcelData
        from lacuna.viz.renderers.parcel_data import render_table
        from lacuna.viz.style import Style

        container = ParcelData(
            name="x",
            data={"A": 0.2, "B": -5.0, "C": 1.0, "D": float("nan")},
        )
        html = render_table(
            container, Style(), semantic="stat", label_header="target", rank="value"
        )
        assert "<th>target</th>" in html
        assert "<th>region</th>" not in html
        order = [html.index(f"<tr><td>{t}</td>") for t in ("C", "A", "B", "D")]
        assert order == sorted(order)


class TestRobustVlim:
    """Facet color limits come from a robust percentile, not the max, so a
    handful of extreme voxels can't wash out the contrast."""

    def test_symmetric_ignores_outliers(self):
        from lacuna.viz.ntatlas import _robust_vlim

        bulk = np.linspace(-1.0, 1.0, 1000)
        data = [np.append(bulk, [100.0, -100.0])]
        vmin, vmax = _robust_vlim(data, symmetric=True)
        assert vmax < 5.0
        assert vmin == -vmax

    def test_sequential_starts_at_zero(self):
        from lacuna.viz.ntatlas import _robust_vlim

        data = [np.append(np.linspace(0.0, 10.0, 1000), [1000.0])]
        vmin, vmax = _robust_vlim(data, symmetric=False)
        assert vmin == 0.0
        assert 5.0 < vmax < 1000.0

    def test_all_zero_falls_back_to_one(self):
        from lacuna.viz.ntatlas import _robust_vlim

        assert _robust_vlim([np.zeros(10)], symmetric=True) == (-1.0, 1.0)
        assert _robust_vlim([np.zeros(10)], symmetric=False) == (0.0, 1.0)


class TestLesionOverlapFacet:
    def test_facet_renders_png_stack_of_one(self, atlas_dir, tmp_path):
        import nibabel as nib
        import numpy as np

        from lacuna.viz.ntatlas import render_lesion_overlap_facet

        lesion = np.zeros(MASK_SHAPE, dtype="uint8")
        lesion[1:3, 1:3, 2] = 1
        lesion_path = tmp_path / "lesion.nii.gz"
        nib.save(nib.Nifti1Image(lesion, MASK_AFFINE), lesion_path)

        stack = render_lesion_overlap_facet(
            atlas_dir, lesion_path, output_path=tmp_path / "facet.png"
        )
        # single-slice stack keeps the exact requested filename
        assert stack.paths == [tmp_path / "facet.png"]
        assert stack.default_index == 0
        assert stack.paths[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_default_slice_is_largest_cross_section_not_com(self, atlas_dir, tmp_path):
        """A multifocal lesion's center of mass can land BETWEEN its foci
        (an empty slice); the default slice must be the one with the most
        lesion voxels instead."""
        import nibabel as nib
        import numpy as np

        from lacuna.viz.ntatlas import render_lesion_overlap_facet

        lesion = np.zeros(MASK_SHAPE, dtype="uint8")
        lesion[0:2, 0:2, 0] = 1  # 4 voxels at z=0
        lesion[0:2, 0:2, 3] = 1  # 4 voxels at z=3
        lesion[0, 2, 3] = 1  # +1 -> z=3 is the largest slice; CoM z ~ 1.7 -> 2 (empty!)
        lesion_path = tmp_path / "lesion.nii.gz"
        nib.save(nib.Nifti1Image(lesion, MASK_AFFINE), lesion_path)

        stack = render_lesion_overlap_facet(
            atlas_dir, lesion_path, output_path=tmp_path / "facet.png"
        )
        assert stack.z_indices[stack.default_index] == 3

    def test_multi_slice_stack_spans_the_lesion(self, atlas_dir, tmp_path):
        import nibabel as nib
        import numpy as np

        from lacuna.viz.ntatlas import render_lesion_overlap_facet

        lesion = np.zeros(MASK_SHAPE, dtype="uint8")
        lesion[1:3, 1:3, :] = 1  # spans all 4 z-slices
        lesion_path = tmp_path / "lesion.nii.gz"
        nib.save(nib.Nifti1Image(lesion, MASK_AFFINE), lesion_path)

        stack = render_lesion_overlap_facet(
            atlas_dir, lesion_path, output_path=tmp_path / "facet.png", n_slices=3
        )
        assert len(stack.paths) >= 2  # distinct z's, deduplicated
        assert len(stack.paths) == len(stack.z_indices) == len(stack.z_mm)
        assert stack.z_indices == sorted(stack.z_indices)
        assert 0 <= stack.default_index < len(stack.paths)
        for p in stack.paths:
            assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        # z labels come from the affine (2mm grid starting at 0)
        assert stack.z_mm == [float(k * 2.0) for k in stack.z_indices]


class TestDiversitySection:
    """The atlas-level diversity map must be rendered, once.

    It is written by `prepare ntf` into the atlas directory but has no target
    axis, so it has no row in the per-target grid -- before this it existed on
    disk and appeared nowhere a reader would look.
    """

    def test_absent_when_not_prepared(self, atlas_dir):
        html = build_ntatlas_report(atlas_dir).read_text()
        assert "Atlas-level" not in html

    def test_rendered_once_at_the_end(self, atlas_dir):
        import nibabel as nib
        import numpy as np

        from lacuna.reference.products import diversity_map_path

        reference = nib.load(next(atlas_dir.glob("[!t]*.nii.gz")))
        data = np.abs(np.asarray(reference.dataobj)) + 1.0
        nib.save(
            nib.Nifti1Image(data.astype("float32"), reference.affine),
            diversity_map_path(atlas_dir, "functional"),
        )
        html = build_ntatlas_report(atlas_dir).read_text()
        assert html.count("Atlas-level") == 1
        assert "Effective number of co-present targets" in html
        assert "Diversity of the functional network maps" in html
        # It closes the report rather than opening it: the per-target maps are
        # what the atlas IS, this is a derived summary of them.
        assert html.index("Atlas-level") > html.index("NT map (z-scored")
