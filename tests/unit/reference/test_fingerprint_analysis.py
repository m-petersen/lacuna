"""Tests for the Fingerprint analysis (focal / structural / functional lenses).

Fixtures mirror ``tests/unit/reference/test_products.py``: a tiny 4x4x4 grid at
2 mm with 8 in-mask voxels, fake connectome batch HDF5 files mimicking the
real layout, and a tiny nibabel tractogram.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pytest
from nibabel.streamlines import Tractogram

from lacuna.core.subject_data import SubjectData
from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.products import (
    build_functional_product,
    build_structural_product,
    load_structural_product,
)
from lacuna.reference.store import save_set
from lacuna.reference.types import ReferenceMapSet

MASK_SHAPE = (4, 4, 4)
MASK_AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
SPACE = "MNI152NLin6Asym"
# 8 in-mask voxels: a 2x2x2 corner block.
VOXEL_COORDS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
# The lesion covers the first four in-mask voxels (x == 0).
LESION_COORDS = VOXEL_COORDS[:4]

N_SUBJECTS = 5
T = 60


def _make_refset(name: str, targets: dict[str, np.ndarray]) -> ReferenceMapSet:
    maps = {}
    for target, values in targets.items():
        data = np.zeros(MASK_SHAPE, dtype=np.float32)
        for (x, y, z), v in zip(VOXEL_COORDS, values, strict=True):
            data[x, y, z] = v
        maps[target] = nib.Nifti1Image(data, MASK_AFFINE)
    return ReferenceMapSet(name=name, maps=maps, space=SPACE, resolution=2.0, domain="custom")


def _write_connectome(path, timeseries):
    mask_indices = np.array(VOXEL_COORDS).T  # (3, n_vox)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("timeseries", data=timeseries)
        hf.create_dataset("mask_indices", data=mask_indices)
        hf.create_dataset("mask_affine", data=MASK_AFFINE)
        hf.attrs["mask_shape"] = np.asarray(MASK_SHAPE, dtype=np.int32)


def _lesion_subject() -> SubjectData:
    data = np.zeros(MASK_SHAPE, dtype=np.float32)
    for x, y, z in LESION_COORDS:
        data[x, y, z] = 1.0
    img = nib.Nifti1Image(data, MASK_AFFINE)
    return SubjectData(mask_img=img, space=SPACE, resolution=2.0, metadata={"subject_id": "sub-01"})


@pytest.fixture
def small_refset():
    rng = np.random.default_rng(1)
    n_vox = len(VOXEL_COORDS)
    return _make_refset(
        "small",
        {"T1": rng.standard_normal(n_vox), "T2": rng.standard_normal(n_vox)},
    )


@pytest.fixture
def reference_dir(tmp_path, small_refset):
    """A flat atlas directory holding the 'small' set."""
    root = tmp_path / "atlas_small"
    save_set(small_refset, root)
    return root


@pytest.fixture
def fake_connectome(tmp_path):
    """Two batch files splitting N_SUBJECTS subjects, mimicking real layout."""
    rng = np.random.default_rng(0)
    ts = rng.standard_normal((N_SUBJECTS, T, len(VOXEL_COORDS))).astype(np.float32)
    conn_dir = tmp_path / "connectome"
    conn_dir.mkdir()
    _write_connectome(conn_dir / "batch0.h5", ts[:3])
    _write_connectome(conn_dir / "batch1.h5", ts[3:])
    return conn_dir


@pytest.fixture
def straddling_atlas(tmp_path):
    """A prepared atlas on a grid that straddles the midline.

    The default test grid sits entirely at world x >= 0, so it has no left
    hemisphere at all and cannot exercise the hemisphere shares. Here the four
    x planes land at world x = -3, -1, +1, +3: two per side, no midline voxel.
    """
    shape = (4, 2, 2)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[0, 3] = -3.0
    coords = [(x, y, z) for x in range(4) for y in range(2) for z in range(2)]

    rng = np.random.default_rng(5)
    maps = {}
    for name in ("T1", "T2"):
        data = np.zeros(shape, dtype=np.float32)
        for (x, y, z), v in zip(coords, rng.standard_normal(len(coords)), strict=True):
            data[x, y, z] = v
        maps[name] = nib.Nifti1Image(data, affine)
    refset = ReferenceMapSet(
        name="straddle", maps=maps, space=SPACE, resolution=2.0, domain="custom"
    )

    conn = tmp_path / "straddle_conn"
    conn.mkdir()
    ts = rng.standard_normal((4, T, len(coords))).astype(np.float32)
    mask_indices = np.array(coords).T
    for i, chunk in enumerate((ts[:2], ts[2:])):
        with h5py.File(conn / f"batch{i}.h5", "w") as hf:
            hf.create_dataset("timeseries", data=chunk)
            hf.create_dataset("mask_indices", data=mask_indices)
            hf.create_dataset("mask_affine", data=affine)
            hf.attrs["mask_shape"] = np.asarray(shape, dtype=np.int32)

    root = tmp_path / "atlas_straddle"
    save_set(refset, root)
    build_functional_product(refset, connectome_path=conn, output_dir=root)
    return root, affine, shape


@pytest.fixture
def tiny_tck(tmp_path):
    """~20 straight-line streamlines living inside the grid's world extent."""
    rng = np.random.default_rng(3)
    streams = []
    for i in range(20):
        if i < 10:
            # Guaranteed lesion hits: start inside the lesion block
            # (voxel x == 0 -> mm x < 1.0 after rounding; y/z voxels 0-1).
            start = rng.uniform([0.0, 0.0, 0.0], [0.9, 2.9, 2.9])
        else:
            start = rng.uniform(0.5, 5.5, size=3)
        end = rng.uniform(0.5, 5.5, size=3)
        streams.append(np.linspace(start, end, num=5).astype(np.float32))
    path = tmp_path / "tiny.tck"
    nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(path))
    return path


# ----------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------


class TestRegistration:
    def test_discovered_by_registry(self):
        from lacuna.analysis import get_analysis
        from lacuna.analysis.fingerprint import Fingerprint

        assert get_analysis("Fingerprint") is Fingerprint

    def test_exported_from_analysis_package(self):
        from lacuna.analysis import Fingerprint  # noqa: F401

    def test_display_name_is_human_readable(self):
        """The class name 'Fingerprint' is a results-key/registry contract;
        user-facing logs get a proper name via the display_name attribute."""
        from lacuna.analysis.fingerprint import Fingerprint

        assert Fingerprint.display_name == "Neurotransmitter fingerprinting"


class TestPipelineVocabulary:
    def test_the_display_name_comes_from_the_registry(self):
        from lacuna.analysis.fingerprint import Fingerprint
        from lacuna.reference.pipelines import get_pipeline

        assert Fingerprint.display_name == get_pipeline("ntf").display_name

    def test_a_missing_directory_names_the_right_fetch_command(self, tmp_path):
        from lacuna.analysis.fingerprint import Fingerprint
        from lacuna.reference.errors import ReferenceSetError

        with pytest.raises(ReferenceSetError) as excinfo:
            Fingerprint(refset_dir=tmp_path / "absent")
        message = str(excinfo.value)
        assert "lacuna fetch ntatlas" in message
        assert "--ntatlas-dir" in message


# ----------------------------------------------------------------------
# Shared FNM seed-extraction helper (regression: FNM behavior unchanged)
# ----------------------------------------------------------------------


class TestSharedSeedExtraction:
    def test_module_helper_matches_private_method_and_manual_mean(self):
        from lacuna.analysis.functional_network_mapping import (
            FunctionalNetworkMapping,
            extract_lesion_timeseries_batch,
        )

        rng = np.random.default_rng(5)
        batch_ts = rng.standard_normal((3, 10, 8)).astype(np.float32)
        idx = np.array([1, 4, 6])

        expected = batch_ts[:, :, idx].mean(axis=2)
        helper = extract_lesion_timeseries_batch(batch_ts, idx)
        # The private FNM method must still produce the identical result
        # (it now delegates to the shared helper; the method body uses no
        # instance state, so calling it unbound is safe).
        method = FunctionalNetworkMapping._extract_lesion_timeseries_boes_batch(None, batch_ts, idx)

        np.testing.assert_allclose(helper, expected)
        np.testing.assert_allclose(method, expected)


# ----------------------------------------------------------------------
# Focal lens
# ----------------------------------------------------------------------


class TestFocalLens:
    def test_focal_scores_match_lesion_means(self, reference_dir, small_refset):
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(refset_dir=reference_dir, lenses=["focal"])
        result = analysis.run(_lesion_subject())

        results = result.results["Fingerprint"]
        assert "fingerprint_small_focal" in results
        parcel = results["fingerprint_small_focal"]
        assert set(parcel.data) == set(small_refset.targets)

        for target in small_refset.targets:
            data = np.asarray(small_refset.get_map(target).dataobj)
            vals = np.array([data[c] for c in LESION_COORDS])
            expected = vals[vals != 0].mean()
            assert parcel.data[target] == pytest.approx(expected, rel=1e-5)

        assert parcel.metadata["set"] == "small"
        assert parcel.metadata["lens"] == "focal"
        assert parcel.metadata["n_voxels"] == len(LESION_COORDS)

    def test_lesion_outside_set_support_warns_and_records_zero_voxels(
        self, tmp_path, reference_dir, caplog
    ):
        """Zero overlap must be loud: NaN scores, a warning, and n_voxels=0.

        Reproduces the tutorial's cerebellar ``sub-02`` against a
        cortex-only painted set: every target scores NaN, which used to
        happen silently.
        """
        from lacuna.analysis.fingerprint import Fingerprint

        # A lesion in the far corner of the grid: no in-mask voxel, so no
        # voxel where any target map is nonzero.
        data = np.zeros(MASK_SHAPE, dtype=np.float32)
        data[3, 3, 3] = 1.0
        subject = SubjectData(
            mask_img=nib.Nifti1Image(data, MASK_AFFINE),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-outside"},
        )

        analysis = Fingerprint(refset_dir=reference_dir, lenses=["focal"])
        with caplog.at_level("WARNING", logger="lacuna.analysis.fingerprint"):
            result = analysis.run(subject)

        parcel = result.results["Fingerprint"]["fingerprint_small_focal"]
        assert all(np.isnan(v) for v in parcel.data.values())
        assert parcel.metadata["n_voxels"] == 0

        messages = [r.getMessage() for r in caplog.records]
        assert any("sub-outside" in m and "small" in m for m in messages)


def _expected_intersecting_ids(tck_path, lesion_coords):
    """Reference implementation: any streamline point in a lesion voxel."""
    lesion = np.zeros(MASK_SHAPE, dtype=bool)
    for c in lesion_coords:
        lesion[c] = True
    inv = np.linalg.inv(MASK_AFFINE)
    ids = []
    for i, s in enumerate(nib.streamlines.load(str(tck_path)).streamlines):
        vox = np.round(nib.affines.apply_affine(inv, np.asarray(s))).astype(int)
        inb = np.all((vox >= 0) & (vox < np.array(MASK_SHAPE)), axis=1)
        if inb.any() and lesion[vox[inb, 0], vox[inb, 1], vox[inb, 2]].any():
            ids.append(i)
    return np.array(ids, dtype=int)


class TestStructuralLens:
    def test_structural_scores_aggregate_product_rows(self, reference_dir, small_refset, tiny_tck):
        from lacuna.analysis.fingerprint import Fingerprint

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        prod = load_structural_product(reference_dir)

        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck
        )
        result = analysis.run(_lesion_subject())
        parcel = result.results["Fingerprint"]["fingerprint_small_structural_mean"]

        ids = _expected_intersecting_ids(tiny_tck, LESION_COORDS)
        assert len(ids) > 0  # fixture sanity: the lesion must catch streamlines
        assert parcel.metadata["n_streamlines"] == len(ids)
        for j, target in enumerate(prod.targets):
            expected = prod.combined_values("product")[ids, j].mean()
            assert parcel.data[target] == pytest.approx(expected, rel=1e-5)
        assert parcel.metadata["lens"] == "structural"
        assert parcel.metadata["endpoint_combine"] == "product"

    def test_structural_share_reported_alongside_the_mean(self, reference_dir, tmp_path):
        """Both structural readouts are reported directly, per target.

        ``value`` is the per-streamline mean weight over the disconnected
        streamlines (size-independent); ``share`` is the disconnected-weight
        share -- the fraction of the tractogram's total raw weight carried by
        the disconnected streamlines (Koch's Percent analogue; grows with
        lesion size). ``share`` must equal the direct raw-weight computation.
        """
        from lacuna.analysis.fingerprint import Fingerprint

        rng = np.random.default_rng(31)
        refset = _make_refset("pos", {"P1": rng.uniform(1.0, 5.0, len(VOXEL_COORDS))})
        atlas = tmp_path / "atlas_pos"
        save_set(refset, atlas)

        # Endpoints exactly at in-support voxel centers: the first three
        # streamlines start inside the lesion (x == 0), the last three stay
        # entirely in the x == 1 plane and never touch it.
        pairs = [
            ((0, 0, 0), (1, 0, 0)),
            ((0, 0, 1), (1, 0, 1)),
            ((0, 1, 0), (1, 1, 0)),
            ((1, 0, 0), (1, 1, 1)),
            ((1, 1, 0), (1, 0, 1)),
            ((1, 1, 1), (1, 0, 0)),
        ]
        streams = []
        for start_vox, end_vox in pairs:
            start = np.asarray(start_vox, dtype=np.float64) * 2.0
            end = np.asarray(end_vox, dtype=np.float64) * 2.0
            streams.append(np.linspace(start, end, num=3).astype(np.float32))
        tck = tmp_path / "centers.tck"
        nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(tck))

        build_structural_product(refset, tractogram_path=tck, output_dir=atlas)
        prod = load_structural_product(atlas)

        analysis = Fingerprint(
            refset_dir=atlas,
            lenses=["structural"],
            tractogram_path=tck,
            structural_score="both",
        )
        result = analysis.run(_lesion_subject())
        parcel = result.results["Fingerprint"]["fingerprint_pos_structural_mean"]

        share = parcel.metadata["share"]
        assert set(share) == set(prod.targets)
        share_parcel = result.results["Fingerprint"]["fingerprint_pos_structural_share"]
        assert share_parcel.data == pytest.approx(share, nan_ok=True)
        n_disc = parcel.metadata["n_streamlines"]

        ids = _expected_intersecting_ids(tck, LESION_COORDS)
        assert n_disc == len(ids) == 3
        for t_idx, target in enumerate(prod.targets):
            raw = prod.endpoint_values_raw[:, :, t_idx].astype(np.float64)
            w = raw[:, 0] * raw[:, 1]
            share_direct = w[ids].sum() / w.sum()
            assert share[target] == pytest.approx(share_direct, rel=1e-5)
            # value stays the size-independent per-streamline mean.
            assert parcel.data[target] == pytest.approx(
                prod.combined_values("product")[ids, t_idx].mean(), rel=1e-5
            )

    def test_default_emits_only_the_mean(self, reference_dir, small_refset, tiny_tck):
        """structural_score='mean' (the default) produces a single result;
        the share is still available as a metadata column, not a file."""
        from lacuna.analysis.fingerprint import Fingerprint

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)

        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck
        )
        results = analysis.run(_lesion_subject()).results["Fingerprint"]
        assert "fingerprint_small_structural_mean" in results
        assert "fingerprint_small_structural_share" not in results

    def test_score_both_emits_both_structural_aggregates(
        self, reference_dir, small_refset, tiny_tck
    ):
        """structural_score='both' produces one result per aggregate:
        ..._structural_mean (value = per-streamline mean) and
        ..._structural_share (value = disconnected-weight share)."""
        from lacuna.analysis.fingerprint import Fingerprint

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        prod = load_structural_product(reference_dir)

        analysis = Fingerprint(
            refset_dir=reference_dir,
            lenses=["structural"],
            tractogram_path=tiny_tck,
            structural_score="both",
        )
        results = analysis.run(_lesion_subject()).results["Fingerprint"]
        assert "fingerprint_small_structural_mean" in results
        assert "fingerprint_small_structural_share" in results

        mean_parcel = results["fingerprint_small_structural_mean"]
        share_parcel = results["fingerprint_small_structural_share"]
        ids = _expected_intersecting_ids(tiny_tck, LESION_COORDS)
        for j, target in enumerate(prod.targets):
            assert mean_parcel.data[target] == pytest.approx(
                prod.combined_values("product")[ids, j].mean(), rel=1e-5
            )
        # share values equal the mean parcel's share metadata; both files are
        # self-describing (mean + share dicts in both).
        assert share_parcel.data == pytest.approx(mean_parcel.metadata["share"], nan_ok=True)
        assert mean_parcel.metadata["method"] == "mean"
        assert share_parcel.metadata["method"] == "share"

    def test_structural_score_flag_selects_the_aggregates(self, reference_dir, tmp_path):
        """Single modes emit exactly one aggregate result; both aggregates
        are still present as metadata columns in every file."""
        from lacuna.analysis.fingerprint import Fingerprint

        rng = np.random.default_rng(37)
        refset = _make_refset("pos2", {"P1": rng.uniform(1.0, 5.0, len(VOXEL_COORDS))})
        atlas = tmp_path / "atlas_pos2"
        save_set(refset, atlas)

        streams = []
        for start_vox, end_vox in [
            ((0, 0, 0), (1, 0, 0)),
            ((0, 1, 1), (1, 1, 1)),
            ((1, 0, 1), (1, 1, 0)),
        ]:
            start = np.asarray(start_vox, dtype=np.float64) * 2.0
            end = np.asarray(end_vox, dtype=np.float64) * 2.0
            streams.append(np.linspace(start, end, num=3).astype(np.float32))
        tck = tmp_path / "flag.tck"
        nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(tck))
        build_structural_product(refset, tractogram_path=tck, output_dir=atlas)

        results = {}
        for score in ("mean", "share"):
            analysis = Fingerprint(
                refset_dir=atlas,
                lenses=["structural"],
                tractogram_path=tck,
                structural_score=score,
            )
            run_results = analysis.run(_lesion_subject()).results["Fingerprint"]
            structural_keys = [k for k in run_results if "_structural_" in k]
            assert structural_keys == [f"fingerprint_pos2_structural_{score}"]
            parcel = run_results[structural_keys[0]]
            assert parcel.metadata["structural_score"] == score
            assert set(parcel.metadata["mean"]) == {"P1"}
            assert set(parcel.metadata["share"]) == {"P1"}
            results[score] = parcel

        # value follows the flag; the two aggregates are genuinely different.
        assert results["mean"].data["P1"] == pytest.approx(results["mean"].metadata["mean"]["P1"])
        assert results["share"].data["P1"] == pytest.approx(
            results["share"].metadata["share"]["P1"]
        )
        assert results["mean"].data["P1"] != pytest.approx(results["share"].data["P1"])
        # The metadata aggregates are identical across the two runs.
        assert results["mean"].metadata["share"]["P1"] == pytest.approx(
            results["share"].metadata["share"]["P1"]
        )

    def test_invalid_structural_score_raises(self, reference_dir):
        from lacuna.analysis.fingerprint import Fingerprint

        with pytest.raises(ValueError, match="structural_score"):
            Fingerprint(refset_dir=reference_dir, structural_score="median")

    def test_structural_share_is_nan_when_nothing_intersects(self, reference_dir, small_refset):
        """Same NaN convention as value: no data is not a share of 0."""
        from nibabel.streamlines import Tractogram as _Tractogram

        from lacuna.analysis.fingerprint import Fingerprint

        streams = [np.array([[0.1, 0.1, 0.1], [0.5, 0.5, 0.5]], dtype=np.float32) for _ in range(4)]
        tck = reference_dir / "far.tck"
        nib.streamlines.save(_Tractogram(streams, affine_to_rasmm=np.eye(4)), str(tck))
        build_structural_product(small_refset, tractogram_path=tck, output_dir=reference_dir)

        data = np.zeros(MASK_SHAPE, dtype=np.float32)
        data[3, 3, 3] = 1.0
        lesion = SubjectData(
            mask_img=nib.Nifti1Image(data, MASK_AFFINE),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-02"},
        )
        analysis = Fingerprint(refset_dir=reference_dir, lenses=["structural"], tractogram_path=tck)
        result = analysis.run(lesion)
        parcel = result.results["Fingerprint"]["fingerprint_small_structural_mean"]
        assert all(np.isnan(v) for v in parcel.metadata["share"].values())

    def test_no_intersecting_streamlines_scores_nan(self, reference_dir, small_refset, tmp_path):
        from lacuna.analysis.fingerprint import Fingerprint

        # Streamlines confined near the origin (x < 1.2 mm -> voxel x == 0/1
        # only after rounding stays at 0); lesion moved to voxel x == 3.
        streams = [np.array([[0.1, 0.1, 0.1], [0.5, 0.5, 0.5]], dtype=np.float32) for _ in range(4)]
        tck = tmp_path / "far.tck"
        nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(tck))
        build_structural_product(small_refset, tractogram_path=tck, output_dir=reference_dir)

        data = np.zeros(MASK_SHAPE, dtype=np.float32)
        data[3, 3, 3] = 1.0
        lesion = SubjectData(
            mask_img=nib.Nifti1Image(data, MASK_AFFINE),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-02"},
        )

        analysis = Fingerprint(refset_dir=reference_dir, lenses=["structural"], tractogram_path=tck)
        result = analysis.run(lesion)
        parcel = result.results["Fingerprint"]["fingerprint_small_structural_mean"]
        assert parcel.metadata["n_streamlines"] == 0
        # NaN, not 0.0: there is no data, and 0.0 would place the lesion at
        # the set's mean and rank it as an ordinary result -- the same
        # convention the focal lens uses for a lesion that misses the set.
        assert all(np.isnan(v) for v in parcel.data.values())
        # se is still reported (all NaN, matching the score convention) so
        # the key is always present regardless of streamline count.
        assert set(parcel.metadata["se"]) == set(small_refset.targets)
        assert all(np.isnan(v) for v in parcel.metadata["se"].values())

    def test_se_computed_correctly_with_known_variance(self, reference_dir, tmp_path):
        """se == std/sqrt(n) across intersecting streamlines, for a known distribution.

        All eight in-mask voxels get known, distinct target values; two
        streamlines land exactly (start == end) in each voxel, so each
        streamline's product weight is exactly that voxel's map value
        squared. The lesion covers the first four voxels, so mean and std of
        the z-scored weights over the intersecting half are known
        analytically, not just approximately.
        """
        from lacuna.analysis.fingerprint import Fingerprint

        known_values = [1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0]
        refset = _make_refset("known", {"KNOWN": known_values})
        atlas = tmp_path / "atlas_known"
        save_set(refset, atlas)

        streams = []
        for x, y, z in VOXEL_COORDS:
            world = np.array([x, y, z], dtype=np.float64) * 2.0  # MASK_AFFINE = diag(2,2,2,1)
            for _ in range(2):
                streams.append(np.array([world, world], dtype=np.float32))
        tck = tmp_path / "known.tck"
        nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(tck))
        build_structural_product(refset, tractogram_path=tck, output_dir=atlas)

        analysis = Fingerprint(refset_dir=atlas, lenses=["structural"], tractogram_path=tck)
        result = analysis.run(_lesion_subject())
        parcel = result.results["Fingerprint"]["fingerprint_known_structural_mean"]

        weights = np.repeat(np.array(known_values, dtype=np.float64) ** 2, 2)
        z_weights = (weights - weights.mean()) / weights.std()
        intersecting = z_weights[:8]  # two streamlines per lesion voxel
        expected_mean = float(intersecting.mean())
        expected_se = float(intersecting.std() / np.sqrt(len(intersecting)))

        assert parcel.metadata["n_streamlines"] == 8
        assert parcel.data["KNOWN"] == pytest.approx(expected_mean, rel=1e-5)
        assert "se" in parcel.metadata
        assert parcel.metadata["se"]["KNOWN"] == pytest.approx(expected_se, rel=1e-5)

    def test_low_streamline_count_warns(self, reference_dir, small_refset, tiny_tck, caplog):
        """Below _MIN_RELIABLE_STREAMLINES, a warning names the subject and set."""
        from lacuna.analysis.fingerprint import _MIN_RELIABLE_STREAMLINES, Fingerprint

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck
        )

        with caplog.at_level("WARNING", logger="lacuna.analysis.fingerprint"):
            result = analysis.run(_lesion_subject())

        parcel = result.results["Fingerprint"]["fingerprint_small_structural_mean"]
        assert parcel.metadata["n_streamlines"] < _MIN_RELIABLE_STREAMLINES

        messages = [r.getMessage() for r in caplog.records]
        assert any("sub-01" in m and "small" in m and "poorly sampled" in m for m in messages)

    def test_sufficient_streamline_count_does_not_warn(
        self, reference_dir, small_refset, tmp_path, caplog
    ):
        """At or above _MIN_RELIABLE_STREAMLINES, no reliability warning fires."""
        from lacuna.analysis.fingerprint import _MIN_RELIABLE_STREAMLINES, Fingerprint

        rng = np.random.default_rng(7)
        streams = []
        for _ in range(_MIN_RELIABLE_STREAMLINES + 20):
            # Guaranteed lesion hit, same construction as the tiny_tck fixture.
            start = rng.uniform([0.0, 0.0, 0.0], [0.9, 2.9, 2.9])
            end = rng.uniform(0.5, 5.5, size=3)
            streams.append(np.linspace(start, end, num=5).astype(np.float32))
        tck = tmp_path / "many.tck"
        nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(tck))
        build_structural_product(small_refset, tractogram_path=tck, output_dir=reference_dir)

        analysis = Fingerprint(refset_dir=reference_dir, lenses=["structural"], tractogram_path=tck)
        with caplog.at_level("WARNING", logger="lacuna.analysis.fingerprint"):
            result = analysis.run(_lesion_subject())

        parcel = result.results["Fingerprint"]["fingerprint_small_structural_mean"]
        assert parcel.metadata["n_streamlines"] >= _MIN_RELIABLE_STREAMLINES

        messages = [r.getMessage() for r in caplog.records]
        assert not any("poorly sampled" in m for m in messages)

    def test_streamline_count_mismatch_raises(
        self, reference_dir, small_refset, tiny_tck, tmp_path
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)

        # A different tractogram with a different streamline count.
        streams = [np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]], dtype=np.float32) for _ in range(3)]
        other_tck = tmp_path / "other.tck"
        nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(other_tck))

        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=other_tck
        )
        with pytest.raises(ReferenceSetError, match="3.*20|20.*3"):
            analysis.run(_lesion_subject())

    def test_structural_without_product_names_prepare_invocation(self, reference_dir, tiny_tck):
        from lacuna.analysis.fingerprint import Fingerprint

        with pytest.raises(ReferenceSetError, match="lacuna prepare ntf"):
            Fingerprint(refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck)

    def test_structural_without_tractogram_path_raises(self, reference_dir, small_refset, tiny_tck):
        from lacuna.analysis.fingerprint import Fingerprint

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        with pytest.raises(ReferenceSetError, match="tractogram"):
            Fingerprint(refset_dir=reference_dir, lenses=["structural"])

    def test_structural_float64_precision_with_many_streamlines(self, tmp_path, reference_dir):
        """Verify structural score accumulates means in float64 for precision.

        With ~1e6 streamlines whose per-target values are float32, accumulating
        the mean in float32 loses precision (~6.8e-05 absolute error, growing
        with sqrt(n_streamlines)). This test constructs a structural product
        with 200_000 rows whose per-target values are known constants plus
        tiny alternating perturbations, so the true float64 mean is exactly
        known. The computed score must match the float64 reference to within
        1e-9 (it would fail at ~1e-5 with float32 accumulation).
        """
        from lacuna.analysis.fingerprint import Fingerprint

        # Construct a large tractogram with known endpoint values.
        n_streamlines = 200_000
        rng = np.random.default_rng(999)

        # Streamlines: all lie inside the lesion bounding box to ensure 100%
        # intersection for simplicity.
        streams = []
        for _ in range(n_streamlines):
            start = rng.uniform([0.1, 0.1, 0.1], [0.8, 0.8, 0.8])
            end = rng.uniform([0.1, 0.1, 0.1], [0.8, 0.8, 0.8])
            streams.append(np.linspace(start, end, num=2).astype(np.float32))

        tck_path = tmp_path / "large.tck"
        nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(tck_path))

        # Create a refset with known endpoint values. Each target's value at
        # every voxel is a constant plus a tiny alternating perturbation, so
        # the true mean is exactly the constant (the perturbations cancel).
        target_constants = {"T1": 2.5, "T2": -1.3}
        targets_dict = {}
        for target, const_val in target_constants.items():
            # _make_refset expects an iterable of 8 values (one per voxel).
            # Alternate ±0.0001 around the constant to ensure they cancel
            # over many streamlines but are small enough that float32
            # accumulation still loses precision.
            values = [
                const_val + (0.0001 if i % 2 == 0 else -0.0001) for i in range(len(VOXEL_COORDS))
            ]
            targets_dict[target] = values

        refset = _make_refset("precision_test", targets_dict)

        # Build the structural product.
        from lacuna.reference.store import save_set

        atlas = tmp_path / "atlas_local"
        save_set(refset, atlas)
        build_structural_product(refset, tractogram_path=tck_path, output_dir=atlas)
        prod = load_structural_product(atlas)

        # Compute the expected mean in float64 by taking all endpoint values
        # and computing their mean with float64 precision. This is the ground
        # truth. The structural lens must produce the same result when
        # accumulating in float64 (not float32).
        expected_means = {}
        for j, target in enumerate(prod.targets):
            # All streamlines intersect the lesion by construction; the
            # analysis scores the default product rule.
            expected_means[target] = float(
                prod.combined_values("product")[:, j].astype(np.float64).mean()
            )

        # Run the analysis and check the computed scores against the float64 reference.
        analysis = Fingerprint(
            refset_dir=atlas,
            lenses=["structural"],
            tractogram_path=tck_path,
        )
        result = analysis.run(_lesion_subject())
        parcel = result.results["Fingerprint"]["fingerprint_precision_test_structural_mean"]

        # The computed mean should match the float64 reference very closely
        # (within ~1e-9 due to final conversion to float), not ~1e-5 due to
        # float32 accumulation. With the fix, all n_streamlines values are
        # accumulated in float64, then converted to float once at the end.
        for target in prod.targets:
            computed = parcel.data[target]
            expected_float64 = expected_means[target]
            # With float64 accumulation + final conversion to float, error is ~1e-8.
            # With float32 accumulation over n_streamlines, error would be ~1e-5.
            np.testing.assert_allclose(
                computed,
                expected_float64,
                rtol=1e-7,
                atol=1e-8,
                err_msg=(
                    f"Structural score for {target} lost precision; "
                    f"float32 accumulation detected. Got {computed}, "
                    f"expected {expected_float64}."
                ),
            )

        # Verify n_streamlines is correct.
        assert parcel.metadata["n_streamlines"] == n_streamlines


# ----------------------------------------------------------------------
# Functional lens
# ----------------------------------------------------------------------


@pytest.fixture
def planted_connectome(tmp_path):
    """Connectome whose BOLD is driven by two known per-subject timeseries.

    BOLD_i = a_ts_i x mapA + b_ts_i x mapB + noise. mapA is strong on the
    lesion voxels and weak elsewhere; mapB the reverse. A lesion over the
    mapA-strong voxels therefore has a seed timecourse dominated by a_ts,
    and the functional lens must assign target A a larger value than B.
    """
    rng = np.random.default_rng(42)
    n_vox = len(VOXEL_COORDS)

    # Random within-group variation keeps the two demeaned maps linearly
    # independent (constant-valued halves would make them exactly
    # anti-collinear after stage-1 demeaning across voxels).
    map_a = np.concatenate([rng.uniform(1.0, 3.0, 4), rng.uniform(0.05, 0.6, 4)])
    map_b = np.concatenate([rng.uniform(0.05, 0.6, 4), rng.uniform(1.0, 3.0, 4)])

    a_ts = rng.standard_normal((N_SUBJECTS, T))
    b_ts = rng.standard_normal((N_SUBJECTS, T))
    bold = (
        a_ts[:, :, None] * map_a[None, None, :]
        + b_ts[:, :, None] * map_b[None, None, :]
        + 0.05 * rng.standard_normal((N_SUBJECTS, T, n_vox))
    ).astype(np.float32)

    conn_dir = tmp_path / "planted_conn"
    conn_dir.mkdir()
    _write_connectome(conn_dir / "batch0.h5", bold[:3])
    _write_connectome(conn_dir / "batch1.h5", bold[3:])

    refset = _make_refset("planted", {"A": map_a, "B": map_b})
    return conn_dir, refset


class TestFunctionalLens:
    def test_planted_association_recovered(self, tmp_path, planted_connectome):
        from lacuna.analysis.fingerprint import Fingerprint

        conn_dir, refset = planted_connectome
        root = tmp_path / "reference"
        save_set(refset, root)
        build_functional_product(refset, connectome_path=conn_dir, output_dir=root)

        analysis = Fingerprint(refset_dir=root, lenses=["functional"], connectome_path=conn_dir)
        result = analysis.run(_lesion_subject())
        parcel = result.results["Fingerprint"]["fingerprint_planted_functional"]

        val_a = parcel.data["A"]
        val_b = parcel.data["B"]
        # Univariate: the planted target ranks first, but a correlated
        # partner also loads. Selectivity is a property of the ranking, not
        # of one target dominating -- see score_functional_temporal.
        assert val_a > 0.5
        assert val_a > val_b

        meta = parcel.metadata
        assert meta["lens"] == "functional"
        assert meta["method"] == "temporal"
        assert meta["n_subjects"] == N_SUBJECTS
        for key in ("t", "sd"):
            assert set(meta[key]) == {"A", "B"}
        # Strong, consistent planted effect across connectome subjects.
        assert meta["t"]["A"] > 5
        # sd is the directly interpretable spread; it is redundant with
        # value and t by construction (sd = value * sqrt(n) / t).
        assert meta["sd"]["A"] > 0
        # value == mean Fisher z across connectome subjects
        assert parcel.data["A"] == pytest.approx(meta["value"]["A"])

    def test_single_target_set_yields_identical_value(self, tmp_path, planted_connectome):
        """The defining univariate property, asserted at the analysis level.

        Running the full Fingerprint pipeline with {A, B} and with {A} alone
        must give target A the exact same value: no other target enters A's
        computation at either stage. Any joint variant fails this regardless
        of coefficient range (`val_a > val_b` alone can be satisfied, or
        fail only by clip-saturation accident, under a joint fit).
        """
        from lacuna.analysis.fingerprint import Fingerprint

        conn_dir, refset = planted_connectome
        map_a = np.asarray(refset.get_map("A").dataobj)[tuple(np.array(VOXEL_COORDS).T)]

        values = {}
        for label, targets in (("pair", None), ("solo", {"A": map_a})):
            root = tmp_path / f"reference_{label}"
            rset = refset if targets is None else _make_refset("planted", targets)
            save_set(rset, root)
            build_functional_product(rset, connectome_path=conn_dir, output_dir=root)
            analysis = Fingerprint(refset_dir=root, lenses=["functional"], connectome_path=conn_dir)
            result = analysis.run(_lesion_subject())
            values[label] = result.results["Fingerprint"]["fingerprint_planted_functional"].data[
                "A"
            ]

        assert values["pair"] == values["solo"]

    def test_vif_style_product_metadata_is_never_surfaced(self, tmp_path, planted_connectome):
        """Collinearity diagnostics were deleted with the joint fit; even a
        product file carrying such keys (there is no supported way to build
        one) must not have them forwarded into the result metadata."""
        import json

        import h5py

        from lacuna.analysis.fingerprint import Fingerprint

        conn_dir, refset = planted_connectome
        root = tmp_path / "reference"
        save_set(refset, root)
        build_functional_product(refset, connectome_path=conn_dir, output_dir=root)

        product_path = root / "functional_timeseries.h5"
        with h5py.File(product_path, "r+") as hf:
            metadata = json.loads(hf.attrs["metadata"])
            metadata.update({"vif": {"A": 3.0, "B": 3.0}, "max_vif": 3.0, "condition_number": 9.0})
            del hf.attrs["metadata"]
            hf.attrs["metadata"] = json.dumps(metadata)

        analysis = Fingerprint(refset_dir=root, lenses=["functional"], connectome_path=conn_dir)
        result = analysis.run(_lesion_subject())
        parcel = result.results["Fingerprint"]["fingerprint_planted_functional"]

        for gone in ("vif", "max_vif", "condition_number"):
            assert gone not in parcel.metadata
        # The rest of the functional metadata is unaffected.
        assert parcel.metadata["lens"] == "functional"
        assert parcel.metadata["n_subjects"] == N_SUBJECTS

    def test_subject_key_mismatch_raises(self, tmp_path, reference_dir, small_refset):
        from lacuna.analysis.fingerprint import Fingerprint

        rng = np.random.default_rng(0)
        ts = rng.standard_normal((N_SUBJECTS, T, len(VOXEL_COORDS))).astype(np.float32)

        conn_a = tmp_path / "conn_a"
        conn_a.mkdir()
        _write_connectome(conn_a / "batch0.h5", ts[:3])
        _write_connectome(conn_a / "batch1.h5", ts[3:])

        # Same data, different batch file names -> different subject keys.
        conn_b = tmp_path / "conn_b"
        conn_b.mkdir()
        _write_connectome(conn_b / "other0.h5", ts[:3])
        _write_connectome(conn_b / "other1.h5", ts[3:])

        build_functional_product(small_refset, connectome_path=conn_a, output_dir=reference_dir)

        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["functional"], connectome_path=conn_b
        )
        with pytest.raises(ReferenceSetError) as excinfo:
            analysis.run(_lesion_subject())
        message = str(excinfo.value)
        assert "batch0.h5::0" in message
        assert "other0.h5::0" in message
        assert "prepare" in message

    def test_functional_without_product_names_prepare_invocation(
        self, reference_dir, fake_connectome
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        with pytest.raises(ReferenceSetError, match="lacuna prepare ntf"):
            Fingerprint(
                refset_dir=reference_dir,
                lenses=["functional"],
                connectome_path=fake_connectome,
            )

    def test_functional_without_connectome_path_raises(
        self, reference_dir, small_refset, fake_connectome
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=reference_dir
        )
        with pytest.raises(ReferenceSetError, match="connectome"):
            Fingerprint(refset_dir=reference_dir, lenses=["functional"])


# ----------------------------------------------------------------------
# Cohort (vectorized) functional lens: one connectome pass for all lesions
# ----------------------------------------------------------------------


def _cohort_subjects() -> list[SubjectData]:
    """Three differing lesions on the shared grid, all overlapping the connectome."""
    specs = [
        ("sub-01", LESION_COORDS),  # the x == 0 block (4 voxels)
        ("sub-02", [(1, y, z) for y in (0, 1) for z in (0, 1)]),  # the x == 1 block
        ("sub-03", [(0, 0, 0), (1, 1, 1)]),  # two voxels, one from each block
    ]
    subjects = []
    for subject_id, coords in specs:
        data = np.zeros(MASK_SHAPE, dtype=np.float32)
        for x, y, z in coords:
            data[x, y, z] = 1.0
        subjects.append(
            SubjectData(
                mask_img=nib.Nifti1Image(data, MASK_AFFINE),
                space=SPACE,
                resolution=2.0,
                metadata={"subject_id": subject_id},
            )
        )
    return subjects


def _reference_functional_stats(reference_dir, conn_dir, set_name, mask_img):
    """Reference (pre-inversion) functional lens: one full connectome pass per lesion.

    Deliberately kept here rather than in production code: this is the
    ``for lesion: for connectome batch:`` loop the cohort path replaced, and
    the cohort path must reproduce it exactly.
    """
    from lacuna.analysis.fingerprint import Fingerprint
    from lacuna.analysis.functional_network_mapping import extract_lesion_timeseries_batch
    from lacuna.assets.connectomes.functional_io import (
        list_connectome_batch_files,
        read_mask_info,
    )
    from lacuna.reference.products import load_functional_product
    from lacuna.reference.scoring import score_functional_temporal

    prod = load_functional_product(reference_dir)
    analysis = Fingerprint(
        refset_dir=reference_dir, lenses=["functional"], connectome_path=conn_dir
    )

    batch_files = list_connectome_batch_files(conn_dir)
    lesion_idx = analysis._lesion_voxel_indices(mask_img, read_mask_info(batch_files[0]))

    values = []
    position = 0
    for batch_file in batch_files:
        with h5py.File(batch_file, "r") as hf:
            batch_ts = hf["timeseries"][:]
        seed_ts = extract_lesion_timeseries_batch(batch_ts, lesion_idx)
        for i in range(seed_ts.shape[0]):
            reference_ts = {
                target: prod.timeseries[position, :, j] for j, target in enumerate(prod.targets)
            }
            fitted = score_functional_temporal(reference_ts, seed_ts[i])
            values.append(np.array([fitted[t] for t in prod.targets], dtype=np.float64))
            position += 1

    return Fingerprint._group_stats(prod.targets, np.vstack(values))


class TestFunctionalSpatial:
    """functional_score='spatial': read the prepared functional NETWORK MAPS
    under the lesion instead of computing seed-timeseries correlations.
    Needs no connectome at run time -- only the networkmap NIfTIs the
    prepare step wrote next to the product."""

    @pytest.fixture
    def prepared_atlas(self, tmp_path, small_refset, fake_connectome):
        root = tmp_path / "atlas_spatial"
        save_set(small_refset, root)
        build_functional_product(small_refset, connectome_path=fake_connectome, output_dir=root)
        return root

    def test_spatial_reads_networkmaps_under_the_lesion(self, prepared_atlas):
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(
            refset_dir=prepared_atlas,
            lenses=["functional"],
            functional_score="spatial",
        )
        results = analysis.run(_lesion_subject()).results["Fingerprint"]
        # default --spatial-score mean: a single spatialmean result
        assert "fingerprint_small_functional_spatialmean" in results
        assert "fingerprint_small_functional_spatialshare" not in results
        assert "fingerprint_small_functional" not in results
        parcel = results["fingerprint_small_functional_spatialmean"]
        assert parcel.metadata["method"] == "spatialmean"

        lesion = np.zeros(MASK_SHAPE, dtype=bool)
        for x, y, z in LESION_COORDS:
            lesion[x, y, z] = True
        for target in ("T1", "T2"):
            netmap = nib.load(prepared_atlas / f"target-{target}_lens-functional_networkmap.nii.gz")
            vals = np.asarray(netmap.dataobj)[lesion]
            vals = vals[np.isfinite(vals)]
            assert parcel.data[target] == pytest.approx(float(vals.mean()), rel=1e-6)
            # both aggregates always ride along as columns
            assert parcel.metadata["mean"][target] == pytest.approx(float(vals.mean()), rel=1e-6)
            whole = np.asarray(netmap.dataobj)
            total = whole[np.isfinite(whole) & (whole > 0)].sum()
            assert parcel.metadata["share"][target] == pytest.approx(
                float(vals[vals > 0].sum() / total), rel=1e-6
            )

    def test_spatial_score_share_promotes_the_share(self, prepared_atlas):
        """--spatial-score share: value = share of positive in-lesion
        network-map values; the mean rides along as a column."""
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(
            refset_dir=prepared_atlas,
            lenses=["functional"],
            functional_score="spatial",
            spatial_score="share",
        )
        results = analysis.run(_lesion_subject()).results["Fingerprint"]
        assert "fingerprint_small_functional_spatialshare" in results
        assert "fingerprint_small_functional_spatialmean" not in results
        parcel = results["fingerprint_small_functional_spatialshare"]
        assert parcel.metadata["method"] == "spatialshare"
        assert parcel.data == pytest.approx(parcel.metadata["share"], nan_ok=True)

    def test_share_is_one_when_the_lesion_covers_the_whole_map(self, prepared_atlas):
        """The property that gives ``share`` its unit.

        A lesion covering every voxel must take ALL of each target's positive
        mass, so every target scores exactly 1.0 -- regardless of how much
        mass that target has. That is precisely what the raw sum could not
        do: it would report a different number per target for the same
        total damage, because each map carries its own scale.
        """
        from lacuna.analysis.fingerprint import Fingerprint

        whole = nib.Nifti1Image(np.ones(MASK_SHAPE, dtype=np.float32), MASK_AFFINE)
        subject = SubjectData(
            mask_img=whole, space=SPACE, resolution=2.0, metadata={"subject_id": "sub-01"}
        )
        analysis = Fingerprint(
            refset_dir=prepared_atlas,
            lenses=["functional"],
            functional_score="spatial",
            spatial_score="share",
        )
        results = analysis.run(subject).results["Fingerprint"]
        shares = results["fingerprint_small_functional_spatialshare"].data
        assert set(shares) == {"T1", "T2"}
        for target, value in shares.items():
            assert value == pytest.approx(1.0), f"{target} took {value}, not all of the mass"

    def test_hemisphere_masks_split_on_world_x_and_drop_the_midline(self, reference_dir):
        """Hemisphere assignment is the sign of world x, midline in neither.

        Counting an x == 0 voxel in both sides would double-count that slab;
        counting it in one would bias every left/right comparison in that
        direction.
        """
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(refset_dir=reference_dir, lenses=["focal"])
        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        affine[0, 3] = -3.0  # world x over four voxels: -3, -1, +1, +3
        left, right = analysis._hemisphere_masks(affine, (4, 1, 1))
        assert list(left[:, 0, 0]) == [True, True, False, False]
        assert list(right[:, 0, 0]) == [False, False, True, True]

        affine[0, 3] = -2.0  # world x: -2, 0, +2, +4 -- index 1 is the midline
        left, right = analysis._hemisphere_masks(affine, (4, 1, 1))
        assert not left[1, 0, 0] and not right[1, 0, 0]

    def test_hemisphere_share_is_one_for_the_hemisphere_the_lesion_fills(
        self, straddling_atlas
    ):
        """The invariant that gives the hemisphere shares their unit.

        A lesion filling the whole LEFT hemisphere must take all of every
        target's left-hemisphere mass (share_left == 1.0) and none of its
        right-hemisphere mass (share_right == 0.0, a measurement -- NOT NaN,
        which would put a null on every unilateral lesion).
        """
        from lacuna.analysis.fingerprint import Fingerprint

        root, affine, shape = straddling_atlas
        lesion = np.zeros(shape, dtype=np.float32)
        lesion[:2] = 1.0  # world x < 0 for these voxel planes
        subject = SubjectData(
            mask_img=nib.Nifti1Image(lesion, affine),
            space=SPACE, resolution=2.0, metadata={"subject_id": "sub-01"},
        )
        analysis = Fingerprint(
            refset_dir=root, lenses=["functional"],
            functional_score="spatial", spatial_score="share",
        )
        parcel = analysis.run(subject).results["Fingerprint"][
            "fingerprint_straddle_functional_spatialshare"
        ]
        for target in parcel.data:
            assert parcel.metadata["share_left"][target] == pytest.approx(1.0), target
            assert parcel.metadata["share_right"][target] == pytest.approx(0.0), target

    def test_overlap_score_rides_along_on_the_functional_result(self, prepared_atlas):
        """One scalar per lesion, bounded by [1, n_targets]."""
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(
            refset_dir=prepared_atlas, lenses=["functional"], functional_score="spatial"
        )
        parcel = analysis.run(_lesion_subject()).results["Fingerprint"][
            "fingerprint_small_functional_spatialmean"
        ]
        overlap = parcel.metadata["overlap"]
        assert isinstance(overlap, float)
        assert 1.0 - 1e-6 <= overlap <= 2.0 + 1e-6  # the fixture set has two targets

    def test_missing_overlap_map_omits_the_score_without_failing(self, prepared_atlas):
        """An atlas prepared before the overlap map still scores its fingerprint.

        The overlap is an enrichment alongside the fingerprint, not the
        requested output, so its absence must not take the run down with it.
        """
        from lacuna.analysis.fingerprint import Fingerprint

        (prepared_atlas / "lens-functional_desc-overlap_map.nii.gz").unlink()
        analysis = Fingerprint(
            refset_dir=prepared_atlas, lenses=["functional"], functional_score="spatial"
        )
        parcel = analysis.run(_lesion_subject()).results["Fingerprint"][
            "fingerprint_small_functional_spatialmean"
        ]
        assert parcel.metadata["overlap"] is None
        assert parcel.data, "the fingerprint itself must still be scored"

    def test_spatial_score_both_emits_both_aggregates(self, prepared_atlas):
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(
            refset_dir=prepared_atlas,
            lenses=["functional"],
            functional_score="spatial",
            spatial_score="both",
        )
        results = analysis.run(_lesion_subject()).results["Fingerprint"]
        mean_parcel = results["fingerprint_small_functional_spatialmean"]
        sum_parcel = results["fingerprint_small_functional_spatialshare"]
        assert mean_parcel.data == pytest.approx(sum_parcel.metadata["mean"], nan_ok=True)
        assert sum_parcel.data == pytest.approx(mean_parcel.metadata["share"], nan_ok=True)

    def test_invalid_spatial_score_raises(self, reference_dir):
        from lacuna.analysis.fingerprint import Fingerprint

        with pytest.raises(ValueError, match="spatial_score"):
            Fingerprint(refset_dir=reference_dir, spatial_score="max")

    def test_spatial_needs_no_connectome(self, prepared_atlas):
        """Explicitly requesting the functional lens with spatial scoring
        must NOT demand --func-connectome-path."""
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(
            refset_dir=prepared_atlas, lenses=["functional"], functional_score="spatial"
        )
        assert analysis._lenses_by_set == {"small": ["functional"]}

    def test_temporal_default_unchanged(self, prepared_atlas, fake_connectome):
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(
            refset_dir=prepared_atlas,
            lenses=["functional"],
            connectome_path=fake_connectome,
        )
        results = analysis.run(_lesion_subject()).results["Fingerprint"]
        assert "fingerprint_small_functional" in results
        assert "fingerprint_small_functional_spatialmean" not in results

    def test_both_emits_both_variants(self, prepared_atlas, fake_connectome):
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(
            refset_dir=prepared_atlas,
            lenses=["functional"],
            connectome_path=fake_connectome,
            functional_score="both",
        )
        results = analysis.run(_lesion_subject()).results["Fingerprint"]
        assert "fingerprint_small_functional" in results
        assert "fingerprint_small_functional_spatialmean" in results

    def test_temporal_still_requires_connectome(self, prepared_atlas):
        from lacuna.analysis.fingerprint import Fingerprint
        from lacuna.reference.errors import ReferenceSetError

        with pytest.raises(ReferenceSetError, match="connectome"):
            Fingerprint(refset_dir=prepared_atlas, lenses=["functional"])

    def test_spatial_without_networkmaps_errors_actionably(self, reference_dir):
        """A maps-only atlas (no prepare run) has no networkmaps: the error
        must say so and point at prepare, not crash on a missing file."""
        from lacuna.analysis.fingerprint import Fingerprint
        from lacuna.reference.errors import ReferenceSetError

        with pytest.raises(ReferenceSetError, match="network map"):
            Fingerprint(refset_dir=reference_dir, lenses=["functional"], functional_score="spatial")

    def test_invalid_functional_score_raises(self, reference_dir):
        from lacuna.analysis.fingerprint import Fingerprint

        with pytest.raises(ValueError, match="functional_score"):
            Fingerprint(refset_dir=reference_dir, functional_score="fancy")


class TestCohortFunctionalLens:
    def test_vectorized_batch_strategy_selected(self, reference_dir):
        from lacuna.analysis.fingerprint import Fingerprint
        from lacuna.batch.selection import select_strategy

        analysis = Fingerprint(refset_dir=reference_dir)
        assert Fingerprint.batch_strategy == "vectorized"
        assert select_strategy(analysis, n_subjects=3).name == "vectorized"

    def test_cohort_matches_per_lesion_reference(self, tmp_path, planted_connectome):
        from lacuna.analysis.fingerprint import Fingerprint

        conn_dir, refset = planted_connectome
        root = tmp_path / "reference"
        save_set(refset, root)
        build_functional_product(refset, connectome_path=conn_dir, output_dir=root)

        subjects = _cohort_subjects()
        analysis = Fingerprint(refset_dir=root, lenses=["functional"], connectome_path=conn_dir)
        cohort = analysis.run_batch(subjects)

        assert [r.metadata["subject_id"] for r in cohort] == [
            s.metadata["subject_id"] for s in subjects
        ]

        for subject, result in zip(subjects, cohort, strict=True):
            expected = _reference_functional_stats(root, conn_dir, "planted", subject.mask_img)
            parcel = result.results["Fingerprint"]["fingerprint_planted_functional"]
            for target in ("A", "B"):
                assert parcel.data[target] == pytest.approx(
                    expected["value"][target], abs=1e-12, rel=0
                )
                for key in ("t", "sd"):
                    assert parcel.metadata[key][target] == pytest.approx(
                        expected[key][target], abs=1e-12, rel=0
                    )
            assert parcel.metadata["n_subjects"] == expected["n_subjects"]

        # Different lesions must not collapse onto one another.
        values = [
            r.results["Fingerprint"]["fingerprint_planted_functional"].data["A"] for r in cohort
        ]
        assert len(set(values)) == len(values)

    def test_cohort_matches_single_subject_run(self, tmp_path, planted_connectome):
        from lacuna.analysis.fingerprint import Fingerprint

        conn_dir, refset = planted_connectome
        root = tmp_path / "reference"
        save_set(refset, root)
        build_functional_product(refset, connectome_path=conn_dir, output_dir=root)

        subjects = _cohort_subjects()
        analysis = Fingerprint(refset_dir=root, lenses=["functional"], connectome_path=conn_dir)

        cohort = analysis.run_batch(subjects)
        singles = [analysis.run(s) for s in subjects]

        for single, batched in zip(singles, cohort, strict=True):
            p_single = single.results["Fingerprint"]["fingerprint_planted_functional"]
            p_batch = batched.results["Fingerprint"]["fingerprint_planted_functional"]
            assert p_batch.data == p_single.data
            assert p_batch.metadata == p_single.metadata
            # The batch path must record provenance exactly like run() does.
            assert [p["function"] for p in batched.provenance] == [
                p["function"] for p in single.provenance
            ]

    def test_connectome_streamed_once_per_batch_file_for_whole_cohort(
        self, tmp_path, planted_connectome, monkeypatch
    ):
        """The run-time lens streams each batch file once, subject by
        subject — it must NEVER materialize a whole batch's timeseries
        (a full gsp1000 chunk is ~5.5 GB; that whole-batch read was an
        OOM kill on real cohorts)."""
        from lacuna.analysis.fingerprint import Fingerprint
        from lacuna.reference import products as products_mod

        conn_dir, refset = planted_connectome
        root = tmp_path / "reference"
        save_set(refset, root)
        build_functional_product(refset, connectome_path=conn_dir, output_dir=root)

        original = products_mod.iter_batch_subject_timeseries
        opened: list = []

        def counting_iter(path):
            opened.append(path)
            return original(path)

        monkeypatch.setattr(products_mod, "iter_batch_subject_timeseries", counting_iter)

        def forbidden_read(path):  # pragma: no cover - failure path
            raise AssertionError("run-time lens must not read whole batches")

        monkeypatch.setattr(products_mod, "read_batch_timeseries", forbidden_read)

        subjects = _cohort_subjects()
        analysis = Fingerprint(refset_dir=root, lenses=["functional"], connectome_path=conn_dir)
        analysis.run_batch(subjects)

        # Two batch files, three lesions: each file streamed once, not once
        # per lesion.
        assert len(opened) == 2
        assert sorted(p.name for p in opened) == ["batch0.h5", "batch1.h5"]

    def test_cohort_mixes_overlapping_and_non_overlapping_lesions(
        self, tmp_path, planted_connectome
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        conn_dir, refset = planted_connectome
        root = tmp_path / "reference"
        save_set(refset, root)
        build_functional_product(refset, connectome_path=conn_dir, output_dir=root)

        # Voxel (3, 3, 3) is outside the connectome mask -> zero betas.
        empty_data = np.zeros(MASK_SHAPE, dtype=np.float32)
        empty_data[3, 3, 3] = 1.0
        no_overlap = SubjectData(
            mask_img=nib.Nifti1Image(empty_data, MASK_AFFINE),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-empty"},
        )
        subjects = [_cohort_subjects()[0], no_overlap, _cohort_subjects()[1]]

        analysis = Fingerprint(refset_dir=root, lenses=["functional"], connectome_path=conn_dir)
        cohort = analysis.run_batch(subjects)

        real_a, empty, real_b = (
            r.results["Fingerprint"]["fingerprint_planted_functional"] for r in cohort
        )
        # NaN, not 0.0 -- see TestEmptyLesionFunctionalIdentity. The lesion is
        # unmeasurable against this connectome; its neighbours in the cohort
        # must be unaffected.
        assert all(np.isnan(v) for v in empty.data.values())
        assert empty.metadata["n_subjects"] == N_SUBJECTS
        for parcel, subject in ((real_a, subjects[0]), (real_b, subjects[2])):
            expected = _reference_functional_stats(root, conn_dir, "planted", subject.mask_img)
            for target in ("A", "B"):
                assert parcel.data[target] == pytest.approx(
                    expected["value"][target], abs=1e-12, rel=0
                )

    def test_cohort_key_mismatch_still_raises(self, tmp_path, planted_connectome):
        from lacuna.analysis.fingerprint import Fingerprint

        conn_dir, refset = planted_connectome
        root = tmp_path / "reference"
        save_set(refset, root)
        build_functional_product(refset, connectome_path=conn_dir, output_dir=root)

        # Same data under different batch file names -> different subject keys.
        other = tmp_path / "other_conn"
        other.mkdir()
        for batch_file in sorted(conn_dir.glob("*.h5")):
            with h5py.File(batch_file, "r") as hf:
                _write_connectome(other / f"renamed_{batch_file.name}", hf["timeseries"][:])

        analysis = Fingerprint(refset_dir=root, lenses=["functional"], connectome_path=other)
        with pytest.raises(ReferenceSetError, match="subject key mismatch"):
            analysis.run_batch(_cohort_subjects())

    def test_focal_and_structural_unaffected_by_batching(
        self, tmp_path, reference_dir, small_refset, fake_connectome, tiny_tck
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=reference_dir
        )

        subjects = _cohort_subjects()
        analysis = Fingerprint(
            refset_dir=reference_dir,
            connectome_path=fake_connectome,
            tractogram_path=tiny_tck,
            structural_score="both",
        )
        cohort = analysis.run_batch(subjects)
        singles = [
            Fingerprint(
                refset_dir=reference_dir,
                connectome_path=fake_connectome,
                tractogram_path=tiny_tck,
                structural_score="both",
            ).run(s)
            for s in subjects
        ]

        for single, batched in zip(singles, cohort, strict=True):
            for key in (
                "fingerprint_small_focal",
                "fingerprint_small_structural_mean",
                "fingerprint_small_structural_share",
                "fingerprint_small_functional",
            ):
                assert batched.results["Fingerprint"][key].data == pytest.approx(
                    single.results["Fingerprint"][key].data, nan_ok=True
                )
                # Metadata may hold NaN-valued per-target dicts (e.g. the
                # structural share when nothing carries weight), so compare
                # those approx with nan_ok rather than by strict equality.
                single_meta = single.results["Fingerprint"][key].metadata
                batched_meta = batched.results["Fingerprint"][key].metadata
                assert set(batched_meta) == set(single_meta)
                for mk, mv in single_meta.items():
                    bv = batched_meta[mk]
                    if (
                        isinstance(mv, dict)
                        and mv
                        and all(isinstance(x, float) for x in mv.values())
                    ):
                        assert bv == pytest.approx(mv, nan_ok=True), mk
                    else:
                        assert bv == mv, mk

    def test_lesion_failing_preparation_is_dropped_not_fatal(self, reference_dir, monkeypatch):
        """One bad subject must not take the whole cohort down.

        The per-subject batch strategies warn and skip a failing subject;
        the vectorized path has to reproduce that for the per-lesion stages
        (preparation / validation) rather than aborting the batch.
        """
        from lacuna.analysis.fingerprint import Fingerprint

        subjects = _cohort_subjects()
        bad_data = np.zeros(MASK_SHAPE, dtype=np.float32)
        bad_data[0, 0, 0] = 1.0
        bad = SubjectData(
            mask_img=nib.Nifti1Image(bad_data, MASK_AFFINE),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-bad"},
        )

        analysis = Fingerprint(refset_dir=reference_dir, lenses=["focal"])
        original_validate = analysis._validate_inputs

        def failing_validate(mask_data):
            if mask_data.metadata.get("subject_id") == "sub-bad":
                raise ValueError("simulated per-subject preparation failure")
            original_validate(mask_data)

        monkeypatch.setattr(analysis, "_validate_inputs", failing_validate)

        with pytest.warns(RuntimeWarning, match="sub-bad"):
            results = analysis.run_batch([subjects[0], bad, subjects[1]])

        assert [r.metadata["subject_id"] for r in results] == ["sub-01", "sub-02"]

    def test_tractogram_loaded_once_for_whole_cohort(
        self, reference_dir, small_refset, tiny_tck, monkeypatch
    ):
        import nibabel.streamlines as nib_streamlines

        from lacuna.analysis.fingerprint import Fingerprint

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)

        original_load = nib_streamlines.load
        calls = []

        def counting_load(*args, **kwargs):
            calls.append(args)
            return original_load(*args, **kwargs)

        monkeypatch.setattr(nib_streamlines, "load", counting_load)

        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck
        )
        analysis.run_batch(_cohort_subjects())

        # The vectorized batch must keep the sequential cache benefit.
        assert len(calls) == 1


# ----------------------------------------------------------------------
# Lens auto-selection
# ----------------------------------------------------------------------


class TestCohortProgressReporting:
    """A cohort run is long enough (one connectome pass, one tractogram
    intersection per lesion) that it must report progress. The bars are
    TTY-gated, so the wiring is asserted by spying on the shared helper."""

    def _spy(self, monkeypatch):
        import lacuna.analysis.fingerprint as fingerprint_mod

        seen: list[dict] = []
        original = fingerprint_mod.progress_bar

        def spy(iterable, **kwargs):
            seen.append(kwargs)
            return original(iterable, **kwargs)

        monkeypatch.setattr(fingerprint_mod, "progress_bar", spy)
        return seen

    def test_reports_over_subjects_and_connectome_batches(
        self, tmp_path, planted_connectome, monkeypatch
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        conn_dir, refset = planted_connectome
        root = tmp_path / "reference"
        save_set(refset, root)
        build_functional_product(refset, connectome_path=conn_dir, output_dir=root)

        subjects = _cohort_subjects()
        seen = self._spy(monkeypatch)
        analysis = Fingerprint(refset_dir=root, lenses=["functional"], connectome_path=conn_dir)
        analysis.run_batch(subjects)

        units = [k["unit"] for k in seen]
        assert "batch" in units, seen
        assert "lesion" in units, seen
        lesion_bars = [k for k in seen if k["unit"] == "lesion"]
        assert all(k["total"] == len(subjects) for k in lesion_bars)

    def test_reports_over_lesions_for_the_structural_lens(
        self, reference_dir, small_refset, tiny_tck, monkeypatch
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        seen = self._spy(monkeypatch)
        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck
        )
        analysis.run_batch([_lesion_subject()])

        descs = [k["desc"] for k in seen if k["unit"] == "lesion"]
        assert any("intersection" in d for d in descs), descs


class TestLensAutoSelection:
    def test_focal_only_without_products(self, reference_dir):
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(refset_dir=reference_dir)
        result = analysis.run(_lesion_subject())
        keys = set(result.results["Fingerprint"])
        assert keys == {"fingerprint_small_focal"}

    def test_functional_added_with_product_and_connectome(
        self, reference_dir, small_refset, fake_connectome
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=reference_dir
        )
        analysis = Fingerprint(refset_dir=reference_dir, connectome_path=fake_connectome)
        result = analysis.run(_lesion_subject())
        keys = set(result.results["Fingerprint"])
        assert keys == {"fingerprint_small_focal", "fingerprint_small_functional"}

    def test_product_without_input_path_not_auto_selected(
        self, reference_dir, small_refset, fake_connectome
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=reference_dir
        )
        # Product exists but no connectome_path given: auto-selection must
        # not include the functional lens.
        analysis = Fingerprint(refset_dir=reference_dir)
        result = analysis.run(_lesion_subject())
        assert set(result.results["Fingerprint"]) == {"fingerprint_small_focal"}

    def test_empty_ntatlas_dir_raises(self, tmp_path):
        from lacuna.analysis.fingerprint import Fingerprint

        with pytest.raises(ReferenceSetError, match="lacuna fetch ntatlas"):
            Fingerprint(refset_dir=tmp_path / "empty")

    def test_missing_ntatlas_dir_fails_fast_naming_the_path(self, tmp_path):
        from lacuna.analysis.fingerprint import Fingerprint

        missing = tmp_path / "does_not_exist"
        with pytest.raises(
            ReferenceSetError, match=r"--ntatlas-dir does not exist.*does_not_exist"
        ):
            Fingerprint(refset_dir=missing)

    def test_missing_connectome_path_fails_at_construction(self, reference_dir, tmp_path):
        from lacuna.analysis.fingerprint import Fingerprint

        missing = tmp_path / "no_such_connectome.h5"
        with pytest.raises(
            ReferenceSetError, match=r"--connectome-path does not exist.*no_such_connectome"
        ):
            Fingerprint(refset_dir=reference_dir, connectome_path=missing)

    def test_missing_tractogram_path_fails_at_construction(self, reference_dir, tmp_path):
        from lacuna.analysis.fingerprint import Fingerprint

        missing = tmp_path / "no_such_tractogram.tck"
        with pytest.raises(
            ReferenceSetError, match=r"--tractogram-path does not exist.*no_such_tractogram"
        ):
            Fingerprint(refset_dir=reference_dir, tractogram_path=missing)


# ----------------------------------------------------------------------
# Follow-ups: voxelization caching, empty-lesion identity validation
# ----------------------------------------------------------------------


class TestTractogramVoxelizationCache:
    def test_tractogram_loaded_once_across_subjects(
        self, reference_dir, small_refset, tiny_tck, monkeypatch
    ):
        import nibabel.streamlines as nib_streamlines

        from lacuna.analysis.fingerprint import Fingerprint

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)

        original_load = nib_streamlines.load
        calls = []

        def counting_load(*args, **kwargs):
            calls.append(args)
            return original_load(*args, **kwargs)

        monkeypatch.setattr(nib_streamlines, "load", counting_load)

        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck
        )
        result_1 = analysis.run(_lesion_subject())

        # Second subject on the same TARGET grid: a different lesion.
        data = np.zeros(MASK_SHAPE, dtype=np.float32)
        data[1, :2, :2] = 1.0
        second = SubjectData(
            mask_img=nib.Nifti1Image(data, MASK_AFFINE),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-02"},
        )
        result_2 = analysis.run(second)

        # One load + voxelization for the whole sequential batch.
        assert len(calls) == 1
        # Both subjects still got real (differing lesions -> potentially
        # differing) structural results.
        p1 = result_1.results["Fingerprint"]["fingerprint_small_structural_mean"]
        p2 = result_2.results["Fingerprint"]["fingerprint_small_structural_mean"]
        assert p1.metadata["n_streamlines"] > 0
        assert set(p1.data) == set(p2.data)


class TestEmptyLesionFunctionalIdentity:
    def test_zero_connectome_overlap_is_warned_about(
        self, tmp_path, reference_dir, small_refset, fake_connectome, caplog
    ):
        """An all-NaN functional fingerprint must never be silent.

        The focal and structural lenses both warn by name when a lesion has no
        data; the functional lens used to return zeros without a word, which
        looked like a real measurement of "no coupling anywhere".
        """
        import logging

        from lacuna.analysis.fingerprint import Fingerprint

        build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=reference_dir
        )
        data = np.zeros(MASK_SHAPE, dtype=np.float32)
        data[3, 3, 3] = 1.0  # outside VOXEL_COORDS, so outside the connectome mask
        lesion = SubjectData(
            mask_img=nib.Nifti1Image(data, MASK_AFFINE),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-99"},
        )
        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["functional"], connectome_path=fake_connectome
        )
        with caplog.at_level(logging.WARNING):
            analysis.run(lesion)
        assert "sub-99" in caplog.text
        assert "zero overlap" in caplog.text


    def test_empty_overlap_with_mismatched_connectome_raises(
        self, tmp_path, reference_dir, small_refset
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        rng = np.random.default_rng(0)
        ts = rng.standard_normal((N_SUBJECTS, T, len(VOXEL_COORDS))).astype(np.float32)

        conn_a = tmp_path / "conn_a"
        conn_a.mkdir()
        _write_connectome(conn_a / "batch0.h5", ts[:3])
        _write_connectome(conn_a / "batch1.h5", ts[3:])

        # Same data, different batch file names -> different subject keys.
        conn_b = tmp_path / "conn_b"
        conn_b.mkdir()
        _write_connectome(conn_b / "other0.h5", ts[:3])
        _write_connectome(conn_b / "other1.h5", ts[3:])

        build_functional_product(small_refset, connectome_path=conn_a, output_dir=reference_dir)

        # Lesion with zero overlap with the connectome mask voxels: voxel
        # (3, 3, 3) is outside VOXEL_COORDS.
        data = np.zeros(MASK_SHAPE, dtype=np.float32)
        data[3, 3, 3] = 1.0
        lesion = SubjectData(
            mask_img=nib.Nifti1Image(data, MASK_AFFINE),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-03"},
        )

        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["functional"], connectome_path=conn_b
        )
        # The empty-lesion shortcut must still validate connectome identity
        # instead of silently returning zero betas.
        with pytest.raises(ReferenceSetError) as excinfo:
            analysis.run(lesion)
        message = str(excinfo.value)
        assert "batch0.h5::0" in message
        assert "other0.h5::0" in message

    def test_empty_overlap_with_matching_connectome_returns_nan(
        self, tmp_path, reference_dir, small_refset, fake_connectome
    ):
        from lacuna.analysis.fingerprint import Fingerprint

        build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=reference_dir
        )

        data = np.zeros(MASK_SHAPE, dtype=np.float32)
        data[3, 3, 3] = 1.0
        lesion = SubjectData(
            mask_img=nib.Nifti1Image(data, MASK_AFFINE),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-03"},
        )

        analysis = Fingerprint(
            refset_dir=reference_dir, lenses=["functional"], connectome_path=fake_connectome
        )
        result = analysis.run(lesion)
        parcel = result.results["Fingerprint"]["fingerprint_small_functional"]
        # NaN, not 0.0. These are correlations, so 0.0 is an ordinary value
        # ("no coupling anywhere") and would read as a real measurement of a
        # lesion that is in fact unmeasurable here. Same convention as the
        # focal and structural lenses for a lesion with no data.
        assert all(np.isnan(v) for v in parcel.data.values())
        assert parcel.metadata["n_subjects"] == N_SUBJECTS


# ----------------------------------------------------------------------
# Per-subject normalization across targets
# ----------------------------------------------------------------------


@pytest.fixture
def wide_refset():
    """Four targets with distinct in-lesion means, so a profile has spread."""
    n_vox = len(VOXEL_COORDS)
    lesion = len(LESION_COORDS)
    targets = {}
    for i, level in enumerate([1.0, 2.0, 4.0, 8.0], start=1):
        values = np.full(n_vox, level, dtype=float)
        values[lesion:] = 0.5 * level  # outside the lesion, irrelevant to focal
        targets[f"T{i}"] = values
    return _make_refset("wide", targets)


@pytest.fixture
def wide_dir(tmp_path, wide_refset):
    root = tmp_path / "atlas_wide"
    save_set(wide_refset, root)
    return root


def _focal(atlas_dir, **kwargs):
    from lacuna.analysis.fingerprint import Fingerprint

    analysis = Fingerprint(refset_dir=atlas_dir, lenses=["focal"], **kwargs)
    result = analysis.run(_lesion_subject())
    return result.results["Fingerprint"]["fingerprint_wide_focal"]


class TestNormalizeTargets:
    def test_default_leaves_scores_untouched(self, wide_dir):
        parcel = _focal(wide_dir)
        assert parcel.metadata["normalize_targets"] == "none"
        assert [parcel.data[f"T{i}"] for i in (1, 2, 3, 4)] == pytest.approx([1.0, 2.0, 4.0, 8.0])

    def test_demean_centres_and_preserves_differences(self, wide_dir):
        raw = _focal(wide_dir).data
        parcel = _focal(wide_dir, normalize_targets="demean")

        values = np.array([parcel.data[t] for t in raw])
        assert values.mean() == pytest.approx(0.0, abs=1e-12)
        # centering is a shift: every pairwise difference survives it
        assert values[1] - values[0] == pytest.approx(raw["T2"] - raw["T1"])
        assert parcel.metadata["normalize_targets"] == "demean"

    def test_zscore_centres_and_scales(self, wide_dir):
        raw = _focal(wide_dir).data
        parcel = _focal(wide_dir, normalize_targets="zscore")

        values = np.array([parcel.data[t] for t in raw])
        assert values.mean() == pytest.approx(0.0, abs=1e-12)
        assert values.std(ddof=1) == pytest.approx(1.0)
        # a shape-preserving map: the target ranking is unchanged
        assert list(np.argsort(values)) == list(np.argsort([raw[t] for t in raw]))

    def test_nan_targets_stay_nan_and_are_ignored(self, tmp_path):
        """A target the lesion misses must not drag the mean or gain a value."""
        n_vox = len(VOXEL_COORDS)
        lesion = len(LESION_COORDS)
        targets = {"T1": np.full(n_vox, 1.0), "T2": np.full(n_vox, 3.0), "T3": np.full(n_vox, 5.0)}
        blind = np.zeros(n_vox)
        blind[lesion:] = 2.0  # nonzero only outside the lesion -> NaN focal score
        targets["T4"] = blind
        root = tmp_path / "atlas_nan"
        save_set(_make_refset("wide", targets), root)

        parcel = _focal(root, normalize_targets="demean")
        assert np.isnan(parcel.data["T4"])
        finite = [parcel.data[t] for t in ("T1", "T2", "T3")]
        assert np.mean(finite) == pytest.approx(0.0, abs=1e-12)  # centered on 1,3,5

    def test_zscore_without_spread_is_nan_and_warns(self, tmp_path, caplog):
        n_vox = len(VOXEL_COORDS)
        flat = {f"T{i}": np.full(n_vox, 2.0) for i in (1, 2, 3)}
        root = tmp_path / "atlas_flat"
        save_set(_make_refset("wide", flat), root)

        with caplog.at_level("WARNING"):
            parcel = _focal(root, normalize_targets="zscore")
        assert all(np.isnan(v) for v in parcel.data.values())
        assert "cannot z-score" in caplog.text

    def test_aggregates_follow_value_but_statistics_do_not(
        self, tmp_path, fake_connectome, small_refset
    ):
        """The functional lens keeps t/sd in their own units."""
        from lacuna.analysis.fingerprint import Fingerprint

        root = tmp_path / "atlas_functional"
        save_set(small_refset, root)
        build_functional_product(small_refset, connectome_path=fake_connectome, output_dir=root)

        def run(**kwargs):
            analysis = Fingerprint(
                refset_dir=root,
                lenses=["functional"],
                connectome_path=fake_connectome,
                **kwargs,
            )
            return analysis.run(_lesion_subject()).results["Fingerprint"][
                "fingerprint_small_functional"
            ]

        raw, scaled = run(), run(normalize_targets="zscore")
        assert scaled.data != pytest.approx(raw.data)
        assert scaled.metadata["value"] == pytest.approx(scaled.data)  # moves with value
        for key in ("t", "sd"):
            assert scaled.metadata[key] == pytest.approx(raw.metadata[key])

    def test_invalid_mode_raises(self, wide_dir):
        from lacuna.analysis.fingerprint import Fingerprint

        with pytest.raises(ValueError, match="normalize_targets must be one of"):
            Fingerprint(refset_dir=wide_dir, lenses=["focal"], normalize_targets="standardize")

    def test_recorded_in_provenance(self, wide_dir):
        from lacuna.analysis.fingerprint import Fingerprint

        analysis = Fingerprint(refset_dir=wide_dir, lenses=["focal"], normalize_targets="zscore")
        assert analysis._get_parameters()["normalize_targets"] == "zscore"
