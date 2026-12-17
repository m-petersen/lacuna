"""The direct 3D parcel aggregation must give nilearn's NiftiLabelsMasker values.

ParcelAggregation used to call NiftiLabelsMasker once per atlas per subject;
it now resamples each atlas once and reduces with scipy.ndimage directly.
The reference below is the masker call it replaced, kept here verbatim in
its settings, and every aggregation is compared against it.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest
from nilearn.maskers import NiftiLabelsMasker

from lacuna.analysis.parcel_aggregation import ParcelAggregation
from lacuna.assets.parcellations import load_parcellation
from lacuna.core.subject_data import SubjectData

AGGREGATIONS = ("mean", "sum", "median", "std", "percent", "volume")
_STRATEGY = {
    "mean": "mean",
    "sum": "sum",
    "median": "median",
    "std": "standard_deviation",
    "percent": "mean",
    "volume": "sum",
}
MNI_2MM = np.array([[-2.0, 0, 0, 90.0], [0, 2.0, 0, -126.0], [0, 0, 2.0, -72.0], [0, 0, 0, 1.0]])
MNI_2MM_SHAPE = (91, 109, 91)


def _nilearn_reference(self, source_img, atlas_img, labels, voxel_volume_mm3):
    """The NiftiLabelsMasker-based implementation this module replaced."""
    ids = np.unique(np.round(atlas_img.get_fdata()).astype(int))
    names = [labels.get(int(i), f"Region{int(i)}") for i in sorted(ids[ids > 0])]
    masker = NiftiLabelsMasker(
        labels_img=atlas_img,
        labels=names,
        background_label=0,
        strategy=_STRATEGY[self.aggregation],
        resampling_target="data",
        standardize=None,
        detrend=False,
        memory=None,
        verbose=0,
        keep_masked_labels=False,
    )
    if source_img.ndim == 3:
        source_img = nib.Nifti1Image(source_img.get_fdata()[..., np.newaxis], source_img.affine)
    # scipy's 0/0 for gaps in the label numbering (std only), as in lacuna
    with np.errstate(invalid="ignore", divide="ignore"):
        values = masker.fit_transform(source_img)[0]
    if self.aggregation == "percent":
        values = values * 100
    elif self.aggregation == "volume":
        values = values * voxel_volume_mm3
    surviving = names
    if len(values) != len(names):
        region_names = masker.region_names_
        if isinstance(region_names, dict):
            surviving = [region_names[k] for k in sorted(region_names)]
        else:
            surviving = list(region_names)
    return {name: float(v) for name, v in zip(surviving, values, strict=True)}


def _assert_same(new: dict, ref: dict) -> None:
    assert list(new) == list(ref)
    np.testing.assert_allclose(list(new.values()), list(ref.values()), rtol=1e-10, atol=1e-12)


def _continuous(shape, affine, seed=0, with_nan=True):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=shape)
    if with_nan:
        data[0, 0, :3] = np.nan
        data[1, 0, 0] = np.inf
    return nib.Nifti1Image(data, affine)


def _lesion(shape, affine, seed=0):
    rng = np.random.default_rng(seed)
    data = np.zeros(shape, dtype=np.uint8)
    cx, cy, cz = (rng.integers(s // 3, 2 * s // 3) for s in shape)
    data[cx - 6 : cx + 6, cy - 8 : cy + 8, cz - 5 : cz + 5] = 1
    return nib.Nifti1Image(data, affine)


def _toy_atlas(shape=(20, 20, 20), affine=None):
    affine = np.eye(4) if affine is None else affine
    data = np.zeros(shape, dtype=np.int16)
    data[2:8, 2:8, 2:8] = 1
    data[8:15, 3:12, 4:16] = 2
    data[12:18, 12:19, 1:9] = 5
    data[17:19, 0:2, 18:20] = 7  # small corner region
    labels = {1: "A", 2: "B", 5: "C", 7: "D"}
    return nib.Nifti1Image(data, affine), labels


@pytest.mark.fast
@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_same_grid_matches_nilearn(aggregation):
    atlas, labels = _toy_atlas()
    source = _continuous((20, 20, 20), np.eye(4))
    agg = ParcelAggregation(aggregation=aggregation)
    new = agg._aggregate_3d_atlas(source, atlas, labels, 1.0)
    ref = _nilearn_reference(agg, source, atlas, labels, 1.0)
    _assert_same(new, ref)


@pytest.mark.fast
@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_resampled_grid_matches_nilearn(aggregation):
    """Atlas at 1 mm, source at 2 mm with a shifted origin; the corner
    region D falls outside the source field of view and is dropped."""
    atlas, labels = _toy_atlas()
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [0.5, 0.5, -0.5]
    source = _continuous((9, 9, 9), affine, seed=1)
    agg = ParcelAggregation(aggregation=aggregation)
    new = agg._aggregate_3d_atlas(source, atlas, labels, 8.0)
    ref = _nilearn_reference(agg, source, atlas, labels, 8.0)
    assert "D" not in ref
    _assert_same(new, ref)


@pytest.mark.fast
def test_four_d_singleton_source_matches_nilearn():
    atlas, labels = _toy_atlas()
    data = np.random.default_rng(2).normal(size=(20, 20, 20, 1))
    source = nib.Nifti1Image(data, np.eye(4))
    agg = ParcelAggregation(aggregation="mean")
    _assert_same(
        agg._aggregate_3d_atlas(source, atlas, labels, 1.0),
        _nilearn_reference(agg, source, atlas, labels, 1.0),
    )


@pytest.mark.fast
def test_resampled_labels_are_cached_per_grid():
    atlas, labels = _toy_atlas()
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    agg = ParcelAggregation(aggregation="mean")
    agg._aggregate_3d_atlas(_continuous((9, 9, 9), affine), atlas, labels, 8.0)
    agg._aggregate_3d_atlas(_continuous((9, 9, 9), affine, seed=3), atlas, labels, 8.0)
    assert len(agg._label_grid_cache) == 1
    agg._aggregate_3d_atlas(_continuous((10, 10, 10), affine), atlas, labels, 8.0)
    assert len(agg._label_grid_cache) == 2


@pytest.mark.slow
@pytest.mark.parametrize(
    "atlas_name", ["tian2020parcels16", "schaefer2018tian2020parcels1054networks17"]
)
@pytest.mark.parametrize("aggregation", ["mean", "median", "std"])
def test_bundled_atlas_on_mni_2mm_matches_nilearn(atlas_name, aggregation):
    """A real 1 mm bundled atlas against a continuous map on the 2 mm MNI grid."""
    parc = load_parcellation(atlas_name)
    source = _continuous(MNI_2MM_SHAPE, MNI_2MM, with_nan=False)
    agg = ParcelAggregation(aggregation=aggregation)
    _assert_same(
        agg._aggregate_3d_atlas(source, parc.image, parc.labels, 8.0),
        _nilearn_reference(agg, source, parc.image, parc.labels, 8.0),
    )


@pytest.mark.slow
@pytest.mark.parametrize("aggregation", ["percent", "volume", "mean"])
def test_full_run_on_lesions_matches_nilearn(monkeypatch, aggregation):
    """End to end through ParcelAggregation.run: lesion masks on the 2 mm MNI
    grid, two bundled atlases, three subjects (so the label cache is reused)."""
    atlases = ["tian2020parcels16", "schaefer2018parcels400networks7"]

    def run_all():
        agg = ParcelAggregation(aggregation=aggregation, parcel_names=atlases)
        out = []
        for seed in range(3):
            subject = SubjectData(
                mask_img=_lesion(MNI_2MM_SHAPE, MNI_2MM, seed),
                space="MNI152NLin6Asym",
                resolution=2.0,
                metadata={"subject_id": f"sub-{seed}"},
            )
            results = agg.run(subject).results["ParcelAggregation"]
            out.append({k: v.data for k, v in results.items()})
        return out

    new = run_all()
    monkeypatch.setattr(ParcelAggregation, "_aggregate_3d_atlas", _nilearn_reference)
    ref = run_all()
    for new_subject, ref_subject in zip(new, ref, strict=True):
        assert list(new_subject) == list(ref_subject)
        for key in new_subject:
            _assert_same(new_subject[key], ref_subject[key])
