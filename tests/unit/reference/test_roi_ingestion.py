"""Tests for ROI-table -> voxel-map ingestion (painting)."""

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.roi import _read_labels, build_set_from_roi_table


@pytest.fixture
def parcellation(tmp_path):
    # 3-parcel toy parcellation: labels 1,2,3 in a 4x4x4 grid
    data = np.zeros((4, 4, 4), dtype="int16")
    data[0] = 1
    data[1] = 2
    data[2] = 3
    img = nib.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0]))
    nii = tmp_path / "parc.nii.gz"
    nib.save(img, nii)
    labels = tmp_path / "labels.txt"
    labels.write_text("1 regionA\n2 regionB\n3 regionC\n")
    return nii, labels


@pytest.fixture
def roi_table(tmp_path):
    path = tmp_path / "expr.tsv"
    pd.DataFrame(
        {
            "region": ["regionA", "regionB", "regionC"],
            "GENE1": [1.0, 2.0, 3.0],
            "GENE2": [0.5, 0.4, 0.3],
        }
    ).to_csv(path, sep="\t", index=False)
    return path


class TestBuildFromRoiTable:
    def test_paints_parcels(self, roi_table, parcellation, tmp_path):
        nii, labels = parcellation
        s = build_set_from_roi_table(
            roi_table,
            parcellation_img=nii,
            parcellation_labels=labels,
            name="transcriptomics",
            space="MNI152NLin6Asym",
            resolution=2.0,
            normalize="none",
        )
        assert s.name == "transcriptomics"
        assert set(s.targets) == {"GENE1", "GENE2"}
        g1 = np.asarray(s.get_map("GENE1").dataobj)
        assert np.all(g1[0] == 1.0) and np.all(g1[1] == 2.0) and np.all(g1[2] == 3.0)
        assert np.all(g1[3] == 0.0)  # unlabeled voxels stay 0

    def test_common_support_normalization_is_the_default(self, roi_table, parcellation):
        nii, labels = parcellation
        s = build_set_from_roi_table(
            roi_table,
            parcellation_img=nii,
            parcellation_labels=labels,
            name="t",
            space="MNI152NLin6Asym",
            resolution=2.0,
        )
        vals = np.asarray(s.get_map("GENE1").dataobj)
        inbrain = vals[vals != 0]
        assert abs(inbrain.mean()) < 1e-6  # z-scored over nonzero voxels

    def test_region_mismatch_raises(self, parcellation, tmp_path):
        nii, labels = parcellation
        bad = tmp_path / "bad.tsv"
        pd.DataFrame({"region": ["regionA", "NOTREAL"], "G": [1.0, 2.0]}).to_csv(
            bad, sep="\t", index=False
        )
        with pytest.raises(ReferenceSetError, match="NOTREAL"):
            build_set_from_roi_table(
                bad,
                parcellation_img=nii,
                parcellation_labels=labels,
                name="t",
                space="MNI152NLin6Asym",
                resolution=2.0,
            )

    def test_no_numeric_columns_raises(self, parcellation, tmp_path):
        nii, labels = parcellation
        bad = tmp_path / "bad.tsv"
        pd.DataFrame({"region": ["regionA"]}).to_csv(bad, sep="\t", index=False)
        with pytest.raises(ReferenceSetError, match="target"):
            build_set_from_roi_table(
                bad,
                parcellation_img=nii,
                parcellation_labels=labels,
                name="t",
                space="MNI152NLin6Asym",
                resolution=2.0,
            )

    def test_duplicate_region_rows_raises(self, parcellation, tmp_path):
        nii, labels = parcellation
        bad = tmp_path / "dup.tsv"
        pd.DataFrame({"region": ["regionA", "regionA", "regionB"], "G": [1.0, 2.0, 3.0]}).to_csv(
            bad, sep="\t", index=False
        )
        with pytest.raises(ReferenceSetError, match="regionA"):
            build_set_from_roi_table(
                bad,
                parcellation_img=nii,
                parcellation_labels=labels,
                name="t",
                space="MNI152NLin6Asym",
                resolution=2.0,
            )

    def test_negative_parcel_labels_raise(self, tmp_path):
        data = np.zeros((4, 4, 4), dtype="int16")
        data[0] = 1
        data[1] = -2  # negative label would wrap the painting LUT
        img = nib.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0]))
        nii = tmp_path / "parc.nii.gz"
        nib.save(img, nii)
        labels = tmp_path / "labels.txt"
        labels.write_text("1 regionA\n-2 regionB\n")

        table = tmp_path / "expr.tsv"
        pd.DataFrame({"region": ["regionA", "regionB"], "G": [1.0, 2.0]}).to_csv(
            table, sep="\t", index=False
        )
        with pytest.raises(ReferenceSetError, match="negative"):
            build_set_from_roi_table(
                table,
                parcellation_img=nii,
                parcellation_labels=labels,
                name="t",
                space="MNI152NLin6Asym",
                resolution=2.0,
            )

    def test_large_label_table_paints_correctly(self, tmp_path):
        # Exercises the LUT painting path with many regions (AHBA-scale
        # performance path), not just the 3-region toy parcellation.
        shape = (10, 10, 10)
        data = np.zeros(shape, dtype="int16")
        n_regions = 50
        for i in range(n_regions):
            data[i % 10, (i // 10) % 10, 0] = i + 1
        img = nib.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0]))
        nii = tmp_path / "parc.nii.gz"
        nib.save(img, nii)
        labels = tmp_path / "labels.txt"
        labels.write_text("\n".join(f"{i + 1} region{i}" for i in range(n_regions)))

        table = tmp_path / "expr.tsv"
        pd.DataFrame(
            {"region": [f"region{i}" for i in range(n_regions)], "G": list(range(n_regions))}
        ).to_csv(table, sep="\t", index=False)

        s = build_set_from_roi_table(
            table,
            parcellation_img=nii,
            parcellation_labels=labels,
            name="t",
            space="MNI152NLin6Asym",
            resolution=2.0,
            normalize="none",
        )
        painted = np.asarray(s.get_map("G").dataobj)
        for i in range(n_regions):
            x, y = i % 10, (i // 10) % 10
            assert painted[x, y, 0] == pytest.approx(float(i))


class TestReadLabels:
    def test_malformed_line_raises(self, tmp_path):
        labels = tmp_path / "labels.txt"
        labels.write_text("1 regionA\nNOTALINE\n2 regionB\n")
        with pytest.raises(ReferenceSetError, match="NOTALINE"):
            _read_labels(labels)

    def test_non_integer_index_raises(self, tmp_path):
        labels = tmp_path / "labels.txt"
        labels.write_text("1 regionA\nX regionB\n")
        with pytest.raises(ReferenceSetError, match="regionB"):
            _read_labels(labels)

    def test_duplicate_region_name_raises(self, tmp_path):
        labels = tmp_path / "labels.txt"
        labels.write_text("1 regionA\n2 regionB\n3 regionA\n")
        with pytest.raises(ReferenceSetError, match="regionA"):
            _read_labels(labels)
