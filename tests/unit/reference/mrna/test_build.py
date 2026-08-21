"""Building a painted mRNA reference set end to end, offline."""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lacuna.reference.mrna.build import build_mrna_set
from lacuna.reference.store import load_set, save_set

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])


@pytest.fixture
def inputs(tmp_path):
    """Two cortical parcels, one subcortical; three genes; two gene sets."""
    nib.save(
        nib.Nifti1Image(np.array([[[1, 2]], [[0, 0]]], dtype=np.int16), AFFINE),
        tmp_path / "ctx.nii.gz",
    )
    nib.save(
        nib.Nifti1Image(np.array([[[0, 0]], [[1, 0]]], dtype=np.int16), AFFINE),
        tmp_path / "sub.nii.gz",
    )
    (tmp_path / "ctx.txt").write_text("ctxA\nctxB\n")
    (tmp_path / "sub.txt").write_text("subA\n")

    pd.DataFrame(
        [[0.1, 0.5], [0.2, 0.6], [0.9, 0.3]],
        index=["G1", "G2", "G3"],
        columns=["ctxA", "ctxB"],
    ).to_csv(tmp_path / "ctx.csv.gz")
    pd.DataFrame([[0.7], [0.4], [0.2]], index=["G1", "G2", "G3"], columns=["subA"]).to_csv(
        tmp_path / "sub.csv.gz"
    )
    (tmp_path / "coll.collect").write_text(json.dumps({"SetA": ["G1", "G2"], "SetB": ["G3"]}))

    return {
        "cortical_table": tmp_path / "ctx.csv.gz",
        "subcortical_table": tmp_path / "sub.csv.gz",
        "cortical_image": tmp_path / "ctx.nii.gz",
        "cortical_labels": tmp_path / "ctx.txt",
        "subcortical_image": tmp_path / "sub.nii.gz",
        "subcortical_labels": tmp_path / "sub.txt",
        "collection": tmp_path / "coll.collect",
    }


class TestBuildMrnaSet:
    def test_targets_are_the_gene_sets(self, inputs, tmp_path):
        refset = build_mrna_set(inputs, name="mrna", output_dir=tmp_path / "out")
        assert sorted(refset.targets) == ["SetA", "SetB"]

    def test_both_profiles_are_present(self, inputs, tmp_path):
        refset = build_mrna_set(inputs, name="mrna", output_dir=tmp_path / "out")
        for target in refset.targets:
            assert refset.pattern_map(target) is not None
            assert target in refset.density_maps

    def test_density_is_non_negative(self, inputs, tmp_path):
        """The structural lens' precondition."""
        refset = build_mrna_set(inputs, name="mrna", output_dir=tmp_path / "out")
        for target in refset.targets:
            data = np.asarray(refset.density_maps[target].dataobj)
            assert (data >= 0).all()

    def test_density_values_read_the_stored_profile(self, inputs, tmp_path):
        """Not the affine inverse -- gene sets have no per-target affine."""
        refset = build_mrna_set(inputs, name="mrna", output_dir=tmp_path / "out")
        ijk = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 0]])
        values = refset.density_values("SetA", ijk)
        assert (values >= 0).all()
        assert np.isfinite(values).any()

    def test_the_painted_maps_are_not_renormalized(self, inputs, tmp_path):
        """The pattern is already z-scored per gene; re-standardizing over the
        parcellation footprint would re-reference every set."""
        refset = build_mrna_set(inputs, name="mrna", output_dir=tmp_path / "out")
        assert refset.metadata["normalize"] == "none"

    def test_round_trips_through_the_store(self, inputs, tmp_path):
        refset = build_mrna_set(inputs, name="mrna", output_dir=tmp_path / "out")
        save_set(refset, tmp_path / "saved")
        loaded = load_set(tmp_path / "saved")
        assert sorted(loaded.targets) == ["SetA", "SetB"]
        assert set(loaded.density_maps) == {"SetA", "SetB"}
        ijk = np.array([[0, 0, 0]])
        assert loaded.density_values("SetA", ijk) == pytest.approx(
            refset.density_values("SetA", ijk)
        )

    def test_provenance_records_how_it_was_built(self, inputs, tmp_path):
        refset = build_mrna_set(inputs, name="mrna", output_dir=tmp_path / "out")
        source = refset.metadata["source"]
        assert source["type"] == "gene_table"
        assert source["subcortex_precedence"] is True
        assert "collection" in source

    def test_parcel_values_land_in_the_right_voxels(self, inputs, tmp_path):
        """SetB is G3 alone: ctxA=0.9, ctxB=0.3, subA=0.2 raw."""
        refset = build_mrna_set(inputs, name="mrna", output_dir=tmp_path / "out")
        density = np.asarray(refset.density_maps["SetB"].dataobj)
        assert density[0, 0, 0] == pytest.approx(0.9)  # ctxA
        assert density[0, 0, 1] == pytest.approx(0.3)  # ctxB
        assert density[1, 0, 0] == pytest.approx(0.2)  # subA
