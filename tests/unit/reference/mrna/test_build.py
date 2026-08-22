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


@pytest.fixture
def bundled_inputs(tmp_path):
    """Same shape as ``inputs``, but with real nt-genes symbols so the
    bundled collection actually finds something: HTR1A (-> '5HT1a') and
    CNR1 (-> 'CB1'), plus an unrelated filler gene. No 'collection' key --
    the bundled path never reads ``inputs["collection"]``, matching what
    ``ensure_mrna_inputs(..., collection=None)`` returns."""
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
        index=["HTR1A", "CNR1", "FILLER1"],
        columns=["ctxA", "ctxB"],
    ).to_csv(tmp_path / "ctx.csv.gz")
    pd.DataFrame(
        [[0.7], [0.4], [0.2]], index=["HTR1A", "CNR1", "FILLER1"], columns=["subA"]
    ).to_csv(tmp_path / "sub.csv.gz")

    return {
        "cortical_table": tmp_path / "ctx.csv.gz",
        "subcortical_table": tmp_path / "sub.csv.gz",
        "cortical_image": tmp_path / "ctx.nii.gz",
        "cortical_labels": tmp_path / "ctx.txt",
        "subcortical_image": tmp_path / "sub.nii.gz",
        "subcortical_labels": tmp_path / "sub.txt",
    }


class TestBuildMrnaSetBundledCollection:
    """``nt-genes`` maps lacuna's 22 ntf PET targets to genes, six of them
    (on purpose) to an empty gene list -- so a transcriptomic fingerprint
    and a PET fingerprint share one 22-axis set and can be overlaid on one
    radar, with the six gene-less axes scoring NaN.

    This fixture's expression table only carries two real gene symbols
    (HTR1A, CNR1) plus filler, so of nt-genes's 22 sets:

    - '5HT1a' (HTR1A) and 'CB1' (CNR1) retain a real gene -> scored data.
    - the six declared-empty targets ('5HT1b', '5HT6', '5HTT', 'DAT',
      'NET', 'VAChT') survive as all-NaN placeholder axes (the fix this
      test locks in -- see ``profiles.build_profiles``'s "declared empty"
      branch).
    - the remaining 14 targets list real genes NiSpace curated, but none of
      those genes are in this tiny synthetic table, so they are dropped as
      "lost to the table" (e.g. 'A4B2' wants CHRNA4/CHRNB2, present in
      neither this fixture nor a full AHBA table with only 3 genes).

    So this fixture yields 2 (scored) + 6 (declared-empty) = 8 targets, not
    the full 22 -- the full count only appears against the real AHBA table
    (thousands of genes), verified separately over the network.
    """

    def test_scored_and_declared_empty_targets_both_survive(self, bundled_inputs, tmp_path):
        refset = build_mrna_set(
            bundled_inputs,
            name="nt-genes",
            output_dir=tmp_path / "out",
            bundled_collection="nt-genes",
        )
        assert sorted(refset.targets) == [
            "5HT1a",
            "5HT1b",
            "5HT6",
            "5HTT",
            "CB1",
            "DAT",
            "NET",
            "VAChT",
        ]
        # 'A4B2' lists real genes, none of them in this fixture's table:
        # "lost to the table", correctly dropped rather than kept as NaN.
        assert "A4B2" not in refset.targets

    def test_declared_empty_targets_paint_as_all_zero_maps(self, bundled_inputs, tmp_path):
        """roi.py leaves a NaN table cell unpainted, i.e. exactly 0.0 -- the
        scoring layer's background sentinel, not a legitimate NaN in the
        NIfTI itself."""
        refset = build_mrna_set(
            bundled_inputs,
            name="nt-genes",
            output_dir=tmp_path / "out",
            bundled_collection="nt-genes",
        )
        data = np.asarray(refset.pattern_map("5HT1b").dataobj)
        assert (data == 0).all()

    def test_declared_empty_targets_score_nan_not_zero(self, bundled_inputs, tmp_path):
        """The whole point of keeping the axis: score_focal excludes exact
        zeros as background, so an all-zero declared-empty map scores NaN
        -- a visible gap on a radar -- rather than a fabricated 0.0."""
        from lacuna.reference.scoring import score_focal

        refset = build_mrna_set(
            bundled_inputs,
            name="nt-genes",
            output_dir=tmp_path / "out",
            bundled_collection="nt-genes",
        )
        mask = np.ones(refset.pattern_map("5HT1b").shape, dtype=bool)
        scores = score_focal(refset, mask)
        assert np.isnan(scores["5HT1b"])
        assert not np.isnan(scores["5HT1a"])  # the scored target, for contrast

    def test_provenance_names_the_bundled_collection(self, bundled_inputs, tmp_path):
        refset = build_mrna_set(
            bundled_inputs,
            name="nt-genes",
            output_dir=tmp_path / "out",
            bundled_collection="nt-genes",
        )
        assert refset.metadata["source"]["collection"] == "nt-genes"

    def test_parcel_values_land_in_the_right_voxels(self, inputs, tmp_path):
        """SetB is G3 alone: ctxA=0.9, ctxB=0.3, subA=0.2 raw."""
        refset = build_mrna_set(inputs, name="mrna", output_dir=tmp_path / "out")
        density = np.asarray(refset.density_maps["SetB"].dataobj)
        assert density[0, 0, 0] == pytest.approx(0.9)  # ctxA
        assert density[0, 0, 1] == pytest.approx(0.3)  # ctxB
        assert density[1, 0, 0] == pytest.approx(0.2)  # subA


def test_built_set_records_the_pinned_nispace_commit(tmp_path, inputs):
    """A tf set must say WHICH source data it came from.

    The pinned commit is the reason the inputs are reproducible; without it in
    provenance, sets built before and after a pin bump are indistinguishable.
    """
    import json

    from lacuna.data.mrna import load_dataset
    from lacuna.reference.mrna.build import build_mrna_set

    build_mrna_set(inputs, name="mrna", output_dir=tmp_path / "set")
    provenance = json.loads((tmp_path / "set" / "provenance.json").read_text())
    assert provenance["nispace_commit"] == str(load_dataset()["nispace_commit"])
