"""Combining NiSpace's cortical and subcortical parcellations."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.mrna.parcels import combine_parcellations

AFFINE = np.diag([1.0, 1.0, 1.0, 1.0])


def _image(data):
    return nib.Nifti1Image(np.asarray(data, dtype=np.int16), AFFINE)


class TestCombineParcellations:
    def test_subcortical_labels_are_offset_after_the_cortical_ones(self):
        cortex = _image([[[1, 2]], [[0, 0]]])
        subcortex = _image([[[0, 0]], [[1, 2]]])
        image, labels = combine_parcellations(cortex, ["ctxA", "ctxB"], subcortex, ["subA", "subB"])
        data = np.asarray(image.dataobj)
        assert sorted(set(data.ravel().tolist()) - {0}) == [1, 2, 3, 4]
        assert labels == ["ctxA", "ctxB", "subA", "subB"]
        assert data[1, 0, 0] == 3  # subcortical label 1 -> 3

    def test_subcortex_wins_contested_voxels(self):
        """The two atlases overlap on ~1076 voxels in the real data."""
        cortex = _image([[[1, 1]]])
        subcortex = _image([[[0, 1]]])
        image, _ = combine_parcellations(cortex, ["ctxA"], subcortex, ["subA"])
        data = np.asarray(image.dataobj)
        assert data[0, 0, 0] == 1  # uncontested cortex
        assert data[0, 0, 1] == 2  # contested -> subcortex

    def test_reports_how_many_voxels_were_contested(self, caplog):
        cortex = _image([[[1, 1]]])
        subcortex = _image([[[0, 1]]])
        with caplog.at_level("INFO"):
            combine_parcellations(cortex, ["ctxA"], subcortex, ["subA"])
        assert "contested" in caplog.text

    def test_grid_mismatch_raises(self):
        cortex = _image([[[1, 2]]])
        subcortex = nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.int16), AFFINE)
        with pytest.raises(ReferenceSetError, match="grid"):
            combine_parcellations(cortex, ["a", "b"], subcortex, ["x"])

    def test_label_count_must_match_the_image(self):
        cortex = _image([[[1, 2]]])
        subcortex = _image([[[0, 0]]])
        with pytest.raises(ReferenceSetError, match="label"):
            combine_parcellations(cortex, ["only-one"], subcortex, [])


class TestCombineTables:
    def _frame(self, genes, columns):
        import pandas as pd

        data = np.arange(len(genes) * len(columns), dtype=float).reshape(len(genes), len(columns))
        return pd.DataFrame(data, index=genes, columns=columns)

    def test_columns_follow_the_combined_label_order(self):
        from lacuna.reference.mrna.parcels import combine_tables

        cortical = self._frame(["G1", "G2"], ["ctxA", "ctxB"])
        subcortical = self._frame(["G1", "G2"], ["subA"])
        table = combine_tables(cortical, subcortical, ["ctxA", "ctxB", "subA"])
        assert list(table.columns) == ["ctxA", "ctxB", "subA"]
        assert list(table.index) == ["G1", "G2"]

    def test_values_land_under_the_right_parcel(self):
        import pandas as pd

        from lacuna.reference.mrna.parcels import combine_tables

        cortical = pd.DataFrame([[1.0, 2.0]], index=["G1"], columns=["ctxA", "ctxB"])
        subcortical = pd.DataFrame([[9.0]], index=["G1"], columns=["subA"])
        table = combine_tables(cortical, subcortical, ["ctxA", "ctxB", "subA"])
        assert table.loc["G1", "ctxA"] == 1.0
        assert table.loc["G1", "ctxB"] == 2.0
        assert table.loc["G1", "subA"] == 9.0

    def test_only_genes_in_both_tables_survive(self, caplog):
        from lacuna.reference.mrna.parcels import combine_tables

        cortical = self._frame(["G1", "G2", "G3"], ["ctxA"])
        subcortical = self._frame(["G2", "G3", "G4"], ["subA"])
        with caplog.at_level("INFO"):
            table = combine_tables(cortical, subcortical, ["ctxA", "subA"])
        assert list(table.index) == ["G2", "G3"]
        assert "G1" not in table.index and "G4" not in table.index
        assert "2" in caplog.text  # two genes dropped

    def test_gene_order_is_deterministic(self):
        """Painting and profile building both index by position later."""
        from lacuna.reference.mrna.parcels import combine_tables

        cortical = self._frame(["G3", "G1", "G2"], ["ctxA"])
        subcortical = self._frame(["G1", "G2", "G3"], ["subA"])
        table = combine_tables(cortical, subcortical, ["ctxA", "subA"])
        assert list(table.index) == ["G3", "G1", "G2"]  # cortical table's order

    def test_label_mismatch_raises(self):
        from lacuna.reference.mrna.parcels import combine_tables

        cortical = self._frame(["G1"], ["ctxA"])
        subcortical = self._frame(["G1"], ["subA"])
        with pytest.raises(ReferenceSetError, match="column"):
            combine_tables(cortical, subcortical, ["ctxA", "WRONG"])

    def test_no_shared_genes_raises(self):
        from lacuna.reference.mrna.parcels import combine_tables

        cortical = self._frame(["G1"], ["ctxA"])
        subcortical = self._frame(["G9"], ["subA"])
        with pytest.raises(ReferenceSetError, match="no genes"):
            combine_tables(cortical, subcortical, ["ctxA", "subA"])


def test_parcel_swallowed_by_subcortex_is_refused():
    """A cortical parcel fully overwritten by subcortex must fail loudly.

    It would otherwise paint as background and that parcel's expression would
    vanish from every map with nothing said.
    """
    import nibabel as nib
    import numpy as np
    import pytest

    from lacuna.reference.errors import ReferenceSetError
    from lacuna.reference.mrna.parcels import combine_parcellations

    affine = np.eye(4)
    cortex = np.zeros((4, 1, 1), dtype=np.int16)
    cortex[0] = 1
    cortex[1] = 2  # this one is entirely claimed by subcortex below
    sub = np.zeros((4, 1, 1), dtype=np.int16)
    sub[1] = 1
    with pytest.raises(ReferenceSetError, match="no voxel left after the merge"):
        combine_parcellations(
            nib.Nifti1Image(cortex, affine),
            ["ctxA", "ctxB"],
            nib.Nifti1Image(sub, affine),
            ["subA"],
        )
