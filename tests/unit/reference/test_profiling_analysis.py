"""Tests for the Profiling analysis (focal / structural / functional lenses).

Fixtures mirror ``tests/unit/reference/test_products.py``: a tiny 4x4x4 grid at
2 mm with 8 in-mask voxels, fake connectome batch HDF5 files mimicking the
real layout, and a tiny nibabel tractogram.
"""

from __future__ import annotations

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
        # POSITIVE values with the identity normalization recorded: the focal
        # share is taken on the DENSITY, so the set must be able to produce
        # one, and a density has to be non-negative for a sum to mean anything.
        for (x, y, z), v in zip(coords, rng.uniform(1.0, 5.0, len(coords)), strict=True):
            data[x, y, z] = v
        maps[name] = nib.Nifti1Image(data, affine)
    refset = ReferenceMapSet(
        name="straddle",
        maps=maps,
        space=SPACE,
        resolution=2.0,
        domain="custom",
        metadata={"normalize": "none"},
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
        from lacuna.analysis.profiling import Profiling

        assert get_analysis("Profiling") is Profiling

    def test_exported_from_analysis_package(self):
        from lacuna.analysis import Profiling  # noqa: F401

    def test_display_name_is_human_readable(self):
        """The class name 'Profiling' is a results-key/registry contract;
        user-facing logs get a proper name via the display_name attribute."""
        from lacuna.analysis.profiling import Profiling

        assert Profiling.display_name == "Neurotransmitter profiling"


class TestPipelineVocabulary:
    def test_the_display_name_comes_from_the_registry(self):
        from lacuna.analysis.profiling import Profiling
        from lacuna.reference.pipelines import get_pipeline

        assert Profiling.display_name == get_pipeline("ntp").display_name

    def test_a_missing_directory_names_the_right_fetch_command(self, tmp_path):
        from lacuna.analysis.profiling import Profiling
        from lacuna.reference.errors import ReferenceSetError

        with pytest.raises(ReferenceSetError) as excinfo:
            Profiling(refset_dir=tmp_path / "absent")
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
        from lacuna.analysis.profiling import Profiling

        analysis = Profiling(refset_dir=reference_dir, lenses=["focal"])
        result = analysis.run(_lesion_subject())

        results = result.results["Profiling"]
        assert "profile_small_focal_mean" in results
        parcel = results["profile_small_focal_mean"]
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
        from lacuna.analysis.profiling import Profiling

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

        analysis = Profiling(refset_dir=reference_dir, lenses=["focal"])
        with caplog.at_level("WARNING", logger="lacuna.analysis.profiling"):
            result = analysis.run(subject)

        parcel = result.results["Profiling"]["profile_small_focal_mean"]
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
        from lacuna.analysis.profiling import Profiling

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        prod = load_structural_product(reference_dir)

        analysis = Profiling(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck
        )
        result = analysis.run(_lesion_subject())
        parcel = result.results["Profiling"]["profile_small_structural_mean"]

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
        from lacuna.analysis.profiling import Profiling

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

        analysis = Profiling(
            refset_dir=atlas,
            lenses=["structural"],
            tractogram_path=tck,
            structural_score="all",
        )
        result = analysis.run(_lesion_subject())
        parcel = result.results["Profiling"]["profile_pos_structural_mean"]

        share_parcel = result.results["Profiling"]["profile_pos_structural_share"]
        share = share_parcel.data
        assert set(share) == set(prod.targets)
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
        """structural_score='mean' (the default) produces a single result."""
        from lacuna.analysis.profiling import Profiling

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)

        analysis = Profiling(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck
        )
        results = analysis.run(_lesion_subject()).results["Profiling"]
        assert "profile_small_structural_mean" in results
        assert "profile_small_structural_share" not in results

    def test_score_both_emits_both_structural_aggregates(
        self, reference_dir, small_refset, tiny_tck
    ):
        """structural_score='both' produces one result per aggregate:
        ..._structural_mean (value = per-streamline mean) and
        ..._structural_share (value = disconnected-weight share)."""
        from lacuna.analysis.profiling import Profiling

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        prod = load_structural_product(reference_dir)

        analysis = Profiling(
            refset_dir=reference_dir,
            lenses=["structural"],
            tractogram_path=tiny_tck,
            structural_score="all",
        )
        results = analysis.run(_lesion_subject()).results["Profiling"]
        assert "profile_small_structural_mean" in results
        assert "profile_small_structural_share" in results

        mean_parcel = results["profile_small_structural_mean"]
        share_parcel = results["profile_small_structural_share"]
        ids = _expected_intersecting_ids(tiny_tck, LESION_COORDS)
        for j, target in enumerate(prod.targets):
            assert mean_parcel.data[target] == pytest.approx(
                prod.combined_values("product")[ids, j].mean(), rel=1e-5
            )
        # share values equal the mean parcel's share metadata; both files are
        # self-describing (mean + share dicts in both).
        assert mean_parcel.metadata["method"] == "mean"
        assert share_parcel.metadata["method"] == "share"

    def test_structural_score_flag_selects_the_aggregates(self, reference_dir, tmp_path):
        """Single modes emit exactly one aggregate result, holding only itself.

        One file per quantity: an aggregate is never duplicated into another
        aggregate's file, so a reader cannot pick up the wrong number.
        """
        from lacuna.analysis.profiling import Profiling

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
            analysis = Profiling(
                refset_dir=atlas,
                lenses=["structural"],
                tractogram_path=tck,
                structural_score=score,
            )
            run_results = analysis.run(_lesion_subject()).results["Profiling"]
            structural_keys = [k for k in run_results if "_structural_" in k]
            assert structural_keys == [f"profile_pos2_structural_{score}"]
            parcel = run_results[structural_keys[0]]
            assert parcel.metadata["structural_score"] == score
            assert set(parcel.data) == {"P1"}
            results[score] = parcel

        # Each file holds exactly its own aggregate, and they differ.
        assert results["mean"].data["P1"] != pytest.approx(results["share"].data["P1"])
        # No aggregate is duplicated into another file's metadata any more.
        for score, parcel in results.items():
            assert "mean" not in parcel.metadata or score == "mean"
            assert "share" not in parcel.metadata or score == "share"

    def test_invalid_structural_score_raises(self, reference_dir):
        from lacuna.analysis.profiling import Profiling

        with pytest.raises(ValueError, match="structural_score"):
            Profiling(refset_dir=reference_dir, structural_score="median")

    def test_structural_share_is_nan_when_nothing_intersects(self, reference_dir, small_refset):
        """Same NaN convention as value: no data is not a share of 0."""
        from nibabel.streamlines import Tractogram as _Tractogram

        from lacuna.analysis.profiling import Profiling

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
        analysis = Profiling(
            refset_dir=reference_dir,
            lenses=["structural"],
            tractogram_path=tck,
            structural_score="share",
        )
        share_parcel = analysis.run(lesion).results["Profiling"]["profile_small_structural_share"]
        assert all(np.isnan(v) for v in share_parcel.data.values())

    def test_no_intersecting_streamlines_scores_nan(self, reference_dir, small_refset, tmp_path):
        from lacuna.analysis.profiling import Profiling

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

        analysis = Profiling(refset_dir=reference_dir, lenses=["structural"], tractogram_path=tck)
        result = analysis.run(lesion)
        parcel = result.results["Profiling"]["profile_small_structural_mean"]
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
        from lacuna.analysis.profiling import Profiling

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

        analysis = Profiling(refset_dir=atlas, lenses=["structural"], tractogram_path=tck)
        result = analysis.run(_lesion_subject())
        parcel = result.results["Profiling"]["profile_known_structural_mean"]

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
        from lacuna.analysis.profiling import _MIN_RELIABLE_STREAMLINES, Profiling

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        analysis = Profiling(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck
        )

        with caplog.at_level("WARNING", logger="lacuna.analysis.profiling"):
            result = analysis.run(_lesion_subject())

        parcel = result.results["Profiling"]["profile_small_structural_mean"]
        assert parcel.metadata["n_streamlines"] < _MIN_RELIABLE_STREAMLINES

        messages = [r.getMessage() for r in caplog.records]
        assert any("sub-01" in m and "small" in m and "poorly sampled" in m for m in messages)

    def test_sufficient_streamline_count_does_not_warn(
        self, reference_dir, small_refset, tmp_path, caplog
    ):
        """At or above _MIN_RELIABLE_STREAMLINES, no reliability warning fires."""
        from lacuna.analysis.profiling import _MIN_RELIABLE_STREAMLINES, Profiling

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

        analysis = Profiling(refset_dir=reference_dir, lenses=["structural"], tractogram_path=tck)
        with caplog.at_level("WARNING", logger="lacuna.analysis.profiling"):
            result = analysis.run(_lesion_subject())

        parcel = result.results["Profiling"]["profile_small_structural_mean"]
        assert parcel.metadata["n_streamlines"] >= _MIN_RELIABLE_STREAMLINES

        messages = [r.getMessage() for r in caplog.records]
        assert not any("poorly sampled" in m for m in messages)

    def test_streamline_count_mismatch_raises(
        self, reference_dir, small_refset, tiny_tck, tmp_path
    ):
        from lacuna.analysis.profiling import Profiling

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)

        # A different tractogram with a different streamline count.
        streams = [np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]], dtype=np.float32) for _ in range(3)]
        other_tck = tmp_path / "other.tck"
        nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(other_tck))

        analysis = Profiling(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=other_tck
        )
        with pytest.raises(ReferenceSetError, match="3.*20|20.*3"):
            analysis.run(_lesion_subject())

    def test_structural_without_product_names_prepare_invocation(self, reference_dir, tiny_tck):
        from lacuna.analysis.profiling import Profiling

        with pytest.raises(ReferenceSetError, match="lacuna prepare ntp"):
            Profiling(refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck)

    def test_structural_without_tractogram_path_raises(self, reference_dir, small_refset, tiny_tck):
        from lacuna.analysis.profiling import Profiling

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        with pytest.raises(ReferenceSetError, match="tractogram"):
            Profiling(refset_dir=reference_dir, lenses=["structural"])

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
        from lacuna.analysis.profiling import Profiling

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
        analysis = Profiling(
            refset_dir=atlas,
            lenses=["structural"],
            tractogram_path=tck_path,
        )
        result = analysis.run(_lesion_subject())
        parcel = result.results["Profiling"]["profile_precision_test_structural_mean"]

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
        from lacuna.analysis.profiling import Profiling

        analysis = Profiling(
            refset_dir=prepared_atlas,
            lenses=["functional"],
            functional_score="mean",
        )
        results = analysis.run(_lesion_subject()).results["Profiling"]
        # default score: a single mean result, no share sibling
        assert "profile_small_functional_mean" in results
        assert "profile_small_functional_share" not in results
        mean_parcel = results["profile_small_functional_mean"]
        assert mean_parcel.metadata["method"] == "mean"

        # Each aggregate is its own file; ask for all of them and check both
        # against the network maps directly.
        every = (
            Profiling(refset_dir=prepared_atlas, lenses=["functional"], functional_score="all")
            .run(_lesion_subject())
            .results["Profiling"]
        )
        share_parcel = every["profile_small_functional_share"]

        lesion = np.zeros(MASK_SHAPE, dtype=bool)
        for x, y, z in LESION_COORDS:
            lesion[x, y, z] = True
        for target in ("T1", "T2"):
            netmap = nib.load(prepared_atlas / f"target-{target}_lens-functional_networkmap.nii.gz")
            whole = np.asarray(netmap.dataobj)
            vals = whole[lesion]
            vals = vals[np.isfinite(vals)]
            assert mean_parcel.data[target] == pytest.approx(float(vals.mean()), rel=1e-6)
            total = whole[np.isfinite(whole) & (whole > 0)].sum()
            assert share_parcel.data[target] == pytest.approx(
                float(vals[vals > 0].sum() / total), rel=1e-6
            )

    def test_set_finer_than_the_connectome(self, tmp_path, small_refset, fake_connectome):
        """A set on a finer grid than its network maps (the 1 mm mRNA maps
        against the 2 mm GSP1000): the functional lens reads the lesion on
        the network maps' grid. It used to index the 2 mm maps with 1 mm
        voxel indices and fail with an IndexError."""
        from lacuna.analysis.profiling import Profiling

        fine_maps = {}
        for target in small_refset.targets:
            coarse = np.asarray(small_refset.get_map(target).dataobj)
            fine = coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2)
            fine_maps[target] = nib.Nifti1Image(fine, np.diag([1.0, 1.0, 1.0, 1.0]))
        fine_set = ReferenceMapSet(
            name="small", maps=fine_maps, space=SPACE, resolution=1.0, domain="custom"
        )
        root = tmp_path / "fine"
        save_set(fine_set, root)
        build_functional_product(fine_set, connectome_path=fake_connectome, output_dir=root)
        netmap0 = nib.load(root / "target-T1_lens-functional_networkmap.nii.gz")
        assert netmap0.shape == MASK_SHAPE  # maps on the connectome grid

        result = (
            Profiling(refset_dir=root, lenses=["functional"], functional_score="mean")
            .run(_lesion_subject())
            .results["Profiling"]["profile_small_functional_mean"]
        )
        lesion = np.zeros(MASK_SHAPE, dtype=bool)
        for x, y, z in LESION_COORDS:
            lesion[x, y, z] = True
        for target in ("T1", "T2"):
            whole = np.asarray(
                nib.load(root / f"target-{target}_lens-functional_networkmap.nii.gz").dataobj
            )
            vals = whole[lesion]
            vals = vals[np.isfinite(vals)]
            assert result.data[target] == pytest.approx(float(vals.mean()), rel=1e-6)

    def test_spatial_score_share_promotes_the_share(self, prepared_atlas):
        """--spatial-score share: value = share of positive in-lesion
        network-map values; the mean rides along as a column."""
        from lacuna.analysis.profiling import Profiling

        analysis = Profiling(
            refset_dir=prepared_atlas,
            lenses=["functional"],
            functional_score="share",
        )
        results = analysis.run(_lesion_subject()).results["Profiling"]
        assert "profile_small_functional_share" in results
        assert "profile_small_functional_mean" not in results
        parcel = results["profile_small_functional_share"]
        assert parcel.metadata["method"] == "share"
        assert parcel.metadata["method"] == "share"

    def test_share_is_one_when_the_lesion_covers_the_whole_map(self, prepared_atlas):
        """The property that gives ``share`` its unit.

        A lesion covering every voxel must take ALL of each target's positive
        mass, so every target scores exactly 1.0 -- regardless of how much
        mass that target has. That is precisely what the raw sum could not
        do: it would report a different number per target for the same
        total damage, because each map carries its own scale.
        """
        from lacuna.analysis.profiling import Profiling

        whole = nib.Nifti1Image(np.ones(MASK_SHAPE, dtype=np.float32), MASK_AFFINE)
        subject = SubjectData(
            mask_img=whole, space=SPACE, resolution=2.0, metadata={"subject_id": "sub-01"}
        )
        analysis = Profiling(
            refset_dir=prepared_atlas,
            lenses=["functional"],
            functional_score="share",
        )
        results = analysis.run(subject).results["Profiling"]
        shares = results["profile_small_functional_share"].data
        assert set(shares) == {"T1", "T2"}
        for target, value in shares.items():
            assert value == pytest.approx(1.0), f"{target} took {value}, not all of the mass"

    def test_hemisphere_masks_split_on_world_x_and_drop_the_midline(self, reference_dir):
        """Hemisphere assignment is the sign of world x, midline in neither.

        Counting an x == 0 voxel in both sides would double-count that slab;
        counting it in one would bias every left/right comparison in that
        direction.
        """
        from lacuna.analysis.profiling import Profiling

        analysis = Profiling(refset_dir=reference_dir, lenses=["focal"])
        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        affine[0, 3] = -3.0  # world x over four voxels: -3, -1, +1, +3
        left, right = analysis._hemisphere_masks(affine, (4, 1, 1))
        assert list(left[:, 0, 0]) == [True, True, False, False]
        assert list(right[:, 0, 0]) == [False, False, True, True]

        affine[0, 3] = -2.0  # world x: -2, 0, +2, +4 -- index 1 is the midline
        left, right = analysis._hemisphere_masks(affine, (4, 1, 1))
        assert not left[1, 0, 0] and not right[1, 0, 0]

    def test_focal_hemisphere_share_is_one_for_the_side_the_lesion_fills(self, straddling_atlas):
        """Same invariant as the functional lens, on the density.

        A lesion filling the whole LEFT hemisphere takes all of every
        target's left-hemisphere density (1.0) and none of its right (0.0 --
        a measurement, not NaN, so a unilateral lesion carries no null).
        """
        from lacuna.analysis.profiling import Profiling

        root, affine, shape = straddling_atlas
        lesion = np.zeros(shape, dtype=np.float32)
        lesion[:2] = 1.0  # world x < 0 for these voxel planes
        subject = SubjectData(
            mask_img=nib.Nifti1Image(lesion, affine),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-01"},
        )
        results = (
            Profiling(refset_dir=root, lenses=["focal"], focal_score="all")
            .run(subject)
            .results["Profiling"]
        )
        left = results["profile_straddle_focal_shareleft"]
        right = results["profile_straddle_focal_shareright"]
        for target in left.data:
            assert left.data[target] == pytest.approx(1.0), target
            assert right.data[target] == pytest.approx(0.0), target

    def test_hemisphere_share_is_one_for_the_hemisphere_the_lesion_fills(self, straddling_atlas):
        """The invariant that gives the hemisphere shares their unit.

        A lesion filling the whole LEFT hemisphere must take all of every
        target's left-hemisphere mass (share_left == 1.0) and none of its
        right-hemisphere mass (share_right == 0.0, a measurement -- NOT NaN,
        which would put a null on every unilateral lesion).
        """
        from lacuna.analysis.profiling import Profiling

        root, affine, shape = straddling_atlas
        lesion = np.zeros(shape, dtype=np.float32)
        lesion[:2] = 1.0  # world x < 0 for these voxel planes
        subject = SubjectData(
            mask_img=nib.Nifti1Image(lesion, affine),
            space=SPACE,
            resolution=2.0,
            metadata={"subject_id": "sub-01"},
        )
        analysis = Profiling(refset_dir=root, lenses=["functional"], functional_score="all")
        results = analysis.run(subject).results["Profiling"]
        left_parcel = results["profile_straddle_functional_shareleft"]
        right_parcel = results["profile_straddle_functional_shareright"]
        for target in left_parcel.data:
            assert left_parcel.data[target] == pytest.approx(1.0), target
            assert right_parcel.data[target] == pytest.approx(0.0), target

    def test_diversity_is_its_own_single_row_table(self, prepared_atlas):
        """One scalar per lesion, bounded by [1, n_targets]."""
        from lacuna.analysis.profiling import Profiling

        analysis = Profiling(
            refset_dir=prepared_atlas, lenses=["functional"], functional_score="diversity"
        )
        results = analysis.run(_lesion_subject()).results["Profiling"]
        parcel = results["profile_small_functional_diversity"]
        # A one-row element/value table: a scalar, never a 23rd target row.
        assert list(parcel.data) == ["diversity"]
        assert parcel.metadata["scalar"] is True
        diversity = parcel.data["diversity"]
        assert 1.0 - 1e-6 <= diversity <= 2.0 + 1e-6  # the fixture set has two targets

    def test_missing_diversity_map_omits_the_score_without_failing(self, prepared_atlas):
        """An atlas prepared before the diversity map still scores its profile.

        The diversity score is an enrichment alongside the profile, not the
        requested output, so its absence must not take the run down with it.
        """
        from lacuna.analysis.profiling import Profiling

        (prepared_atlas / "lens-functional_desc-diversity_map.nii.gz").unlink()
        analysis = Profiling(
            refset_dir=prepared_atlas, lenses=["functional"], functional_score="all"
        )
        results = analysis.run(_lesion_subject()).results["Profiling"]
        assert np.isnan(results["profile_small_functional_diversity"].data["diversity"])
        assert results[
            "profile_small_functional_mean"
        ].data, "the profile itself must still be scored"

    def test_spatial_score_both_emits_both_aggregates(self, prepared_atlas):
        from lacuna.analysis.profiling import Profiling

        analysis = Profiling(
            refset_dir=prepared_atlas,
            lenses=["functional"],
            functional_score="all",
        )
        results = analysis.run(_lesion_subject()).results["Profiling"]
        mean_parcel = results["profile_small_functional_mean"]
        sum_parcel = results["profile_small_functional_share"]
        # Each file holds only its own aggregate; they are genuinely different.
        assert mean_parcel.metadata["method"] == "mean"
        assert sum_parcel.metadata["method"] == "share"
        assert mean_parcel.data != pytest.approx(sum_parcel.data, nan_ok=True)

    def test_invalid_functional_score_value_raises(self, reference_dir):
        from lacuna.analysis.profiling import Profiling

        with pytest.raises(ValueError, match="functional_score"):
            Profiling(refset_dir=reference_dir, functional_score="max")

    def test_spatial_needs_no_connectome(self, prepared_atlas):
        """Explicitly requesting the functional lens with spatial scoring
        must NOT demand --func-connectome-path."""
        from lacuna.analysis.profiling import Profiling

        analysis = Profiling(
            refset_dir=prepared_atlas, lenses=["functional"], functional_score="mean"
        )
        assert analysis._lenses_by_set == {"small": ["functional"]}

    def test_both_emits_both_aggregates(self, prepared_atlas):
        from lacuna.analysis.profiling import Profiling

        analysis = Profiling(
            refset_dir=prepared_atlas, lenses=["functional"], functional_score="all"
        )
        results = analysis.run(_lesion_subject()).results["Profiling"]
        assert "profile_small_functional_mean" in results
        assert "profile_small_functional_share" in results

    def test_spatial_without_networkmaps_errors_actionably(self, reference_dir):
        """A maps-only atlas (no prepare run) has no networkmaps: the error
        must say so and point at prepare, not crash on a missing file."""
        from lacuna.analysis.profiling import Profiling
        from lacuna.reference.errors import ReferenceSetError

        with pytest.raises(ReferenceSetError, match="network map"):
            Profiling(refset_dir=reference_dir, lenses=["functional"], functional_score="mean")

    def test_invalid_functional_score_raises(self, reference_dir):
        from lacuna.analysis.profiling import Profiling

        with pytest.raises(ValueError, match="functional_score"):
            Profiling(refset_dir=reference_dir, functional_score="fancy")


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


class TestCohortProgressReporting:
    """A cohort run is long enough (one connectome pass, one tractogram
    intersection per lesion) that it must report progress. The bars are
    TTY-gated, so the wiring is asserted by spying on the shared helper."""

    def _spy(self, monkeypatch):
        import lacuna.analysis.profiling as profiling_mod

        seen: list[dict] = []
        original = profiling_mod.progress_bar

        def spy(iterable, **kwargs):
            seen.append(kwargs)
            return original(iterable, **kwargs)

        monkeypatch.setattr(profiling_mod, "progress_bar", spy)
        return seen

    def test_reports_over_lesions_without_a_connectome_bar(
        self, tmp_path, planted_connectome, monkeypatch
    ):
        from lacuna.analysis.profiling import Profiling

        conn_dir, refset = planted_connectome
        root = tmp_path / "reference"
        save_set(refset, root)
        build_functional_product(refset, connectome_path=conn_dir, output_dir=root)

        subjects = _cohort_subjects()
        seen = self._spy(monkeypatch)
        analysis = Profiling(refset_dir=root, lenses=["functional"])
        analysis.run_batch(subjects)

        # No connectome is streamed at run time any more -- the functional
        # lens reads prepared network maps -- so the only bar is over lesions.
        units = [k["unit"] for k in seen]
        assert "batch" not in units, seen
        lesion_bars = [k for k in seen if k["unit"] == "lesion"]
        assert lesion_bars, seen
        assert all(k["total"] == len(subjects) for k in lesion_bars)

    def test_reports_over_lesions_for_the_structural_lens(
        self, reference_dir, small_refset, tiny_tck, monkeypatch
    ):
        from lacuna.analysis.profiling import Profiling

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)
        seen = self._spy(monkeypatch)
        analysis = Profiling(
            refset_dir=reference_dir, lenses=["structural"], tractogram_path=tiny_tck
        )
        analysis.run_batch([_lesion_subject()])

        descs = [k["desc"] for k in seen if k["unit"] == "lesion"]
        assert any("intersection" in d for d in descs), descs


class TestLensAutoSelection:
    def test_focal_only_without_products(self, reference_dir):
        from lacuna.analysis.profiling import Profiling

        analysis = Profiling(refset_dir=reference_dir)
        result = analysis.run(_lesion_subject())
        keys = set(result.results["Profiling"])
        assert keys == {"profile_small_focal_mean"}

    def test_functional_auto_selected_from_networkmaps(
        self, reference_dir, small_refset, fake_connectome
    ):
        from lacuna.analysis.profiling import Profiling

        build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=reference_dir
        )
        analysis = Profiling(refset_dir=reference_dir)
        result = analysis.run(_lesion_subject())
        keys = set(result.results["Profiling"])
        assert keys == {"profile_small_focal_mean", "profile_small_functional_mean"}

    def test_empty_ntatlas_dir_raises(self, tmp_path):
        from lacuna.analysis.profiling import Profiling

        with pytest.raises(ReferenceSetError, match="lacuna fetch ntatlas"):
            Profiling(refset_dir=tmp_path / "empty")

    def test_missing_ntatlas_dir_fails_fast_naming_the_path(self, tmp_path):
        from lacuna.analysis.profiling import Profiling

        missing = tmp_path / "does_not_exist"
        with pytest.raises(
            ReferenceSetError, match=r"--ntatlas-dir does not exist.*does_not_exist"
        ):
            Profiling(refset_dir=missing)

    def test_missing_tractogram_path_fails_at_construction(self, reference_dir, tmp_path):
        from lacuna.analysis.profiling import Profiling

        missing = tmp_path / "no_such_tractogram.tck"
        with pytest.raises(
            ReferenceSetError, match=r"--tractogram-path does not exist.*no_such_tractogram"
        ):
            Profiling(refset_dir=reference_dir, tractogram_path=missing)


# ----------------------------------------------------------------------
# Follow-ups: voxelization caching, empty-lesion identity validation
# ----------------------------------------------------------------------


class TestTractogramVoxelizationCache:
    def test_tractogram_loaded_once_across_subjects(
        self, reference_dir, small_refset, tiny_tck, monkeypatch
    ):
        import nibabel.streamlines as nib_streamlines

        from lacuna.analysis.profiling import Profiling

        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=reference_dir)

        original_load = nib_streamlines.load
        calls = []

        def counting_load(*args, **kwargs):
            calls.append(args)
            return original_load(*args, **kwargs)

        monkeypatch.setattr(nib_streamlines, "load", counting_load)

        analysis = Profiling(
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
        p1 = result_1.results["Profiling"]["profile_small_structural_mean"]
        p2 = result_2.results["Profiling"]["profile_small_structural_mean"]
        assert p1.metadata["n_streamlines"] > 0
        assert set(p1.data) == set(p2.data)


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
    from lacuna.analysis.profiling import Profiling

    analysis = Profiling(refset_dir=atlas_dir, lenses=["focal"], **kwargs)
    result = analysis.run(_lesion_subject())
    return result.results["Profiling"]["profile_wide_focal_mean"]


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

    def test_normalize_rescales_values_but_not_counts(
        self, tmp_path, fake_connectome, small_refset
    ):
        """normalize_targets rescales the values but never the counts.

        Each aggregate is now its own file holding only itself, so there is
        no ``value`` copy to keep in step -- what must hold is that the data
        moves and the per-lesion counts do not.
        """
        from lacuna.analysis.profiling import Profiling

        root = tmp_path / "atlas_functional"
        save_set(small_refset, root)
        build_functional_product(small_refset, connectome_path=fake_connectome, output_dir=root)

        def run(**kwargs):
            analysis = Profiling(
                refset_dir=root,
                lenses=["functional"],
                **kwargs,
            )
            return analysis.run(_lesion_subject()).results["Profiling"][
                "profile_small_functional_mean"
            ]

        raw, scaled = run(), run(normalize_targets="zscore")
        assert scaled.data != pytest.approx(raw.data)
        assert scaled.metadata["n_voxels"] == raw.metadata["n_voxels"]  # a count, untouched
        # No aggregate is duplicated into metadata any more, so nothing can
        # fall out of step with the data it describes.
        assert "value" not in scaled.metadata
        assert "share" not in scaled.metadata

    def test_invalid_mode_raises(self, wide_dir):
        from lacuna.analysis.profiling import Profiling

        with pytest.raises(ValueError, match="normalize_targets must be one of"):
            Profiling(refset_dir=wide_dir, lenses=["focal"], normalize_targets="standardize")

    def test_recorded_in_provenance(self, wide_dir):
        from lacuna.analysis.profiling import Profiling

        analysis = Profiling(refset_dir=wide_dir, lenses=["focal"], normalize_targets="zscore")
        assert analysis._get_parameters()["normalize_targets"] == "zscore"


# ----------------------------------------------------------------------
# Sources: the bundled atlas keeps PET and mRNA maps of the same targets in
# pet/ and mrna/, and one run can score either or both.
# ----------------------------------------------------------------------


class TestSources:
    @pytest.fixture
    def sourced_atlas(self, tmp_path):
        rng = np.random.default_rng(7)
        n_vox = len(VOXEL_COORDS)
        sets = {}
        for source in ("pet", "mrna"):
            refset = _make_refset(
                source, {"T1": rng.standard_normal(n_vox), "T2": rng.standard_normal(n_vox)}
            )
            refset.domain = "neurotransmitter"
            save_set(refset, tmp_path / "ntatlas" / source)
            sets[source] = refset
        return tmp_path / "ntatlas", sets

    def test_both_sources_score_in_one_run(self, sourced_atlas):
        from lacuna.analysis.profiling import Profiling

        atlas, sets = sourced_atlas
        analysis = Profiling(refset_dir=atlas, sources=("pet", "mrna"), lenses=["focal"])
        results = analysis.run(_lesion_subject()).results["Profiling"]
        assert set(results) == {"profile_pet_focal_mean", "profile_mrna_focal_mean"}
        for source in ("pet", "mrna"):
            parcel = results[f"profile_{source}_focal_mean"]
            assert parcel.metadata["source"] == source
            # The report draws each source's lesion facets from this.
            assert parcel.metadata["refset_dir"] == str(atlas / source)
            data = np.asarray(sets[source].get_map("T1").dataobj)
            vals = np.array([data[c] for c in LESION_COORDS])
            assert parcel.data["T1"] == pytest.approx(vals[vals != 0].mean(), rel=1e-5)

    def test_default_is_the_pipelines_default_source(self, sourced_atlas):
        from lacuna.analysis.profiling import Profiling

        atlas, _sets = sourced_atlas
        results = Profiling(refset_dir=atlas, lenses=["focal"]).run(_lesion_subject())
        assert set(results.results["Profiling"]) == {"profile_pet_focal_mean"}

    def test_network_maps_are_read_per_source(self, sourced_atlas, fake_connectome):
        """Products live in each source's own directory: a functional
        product built for mrna only must not be looked for under pet."""
        from lacuna.analysis.profiling import Profiling

        atlas, sets = sourced_atlas
        build_functional_product(
            sets["mrna"], connectome_path=fake_connectome, output_dir=atlas / "mrna"
        )
        analysis = Profiling(refset_dir=atlas, sources=("pet", "mrna"))
        keys = set(analysis.run(_lesion_subject()).results["Profiling"])
        assert keys == {
            "profile_pet_focal_mean",
            "profile_mrna_focal_mean",
            "profile_mrna_functional_mean",
        }

    def test_missing_source_names_fetch(self, sourced_atlas):
        import shutil

        from lacuna.analysis.profiling import Profiling

        atlas, _sets = sourced_atlas
        shutil.rmtree(atlas / "mrna")
        with pytest.raises(ReferenceSetError, match="mrna.*lacuna fetch ntatlas"):
            Profiling(refset_dir=atlas, sources=("mrna",))

    def test_flat_set_records_no_source(self, reference_dir):
        from lacuna.analysis.profiling import Profiling

        results = Profiling(refset_dir=reference_dir, lenses=["focal"]).run(_lesion_subject())
        parcel = results.results["Profiling"]["profile_small_focal_mean"]
        assert "source" not in parcel.metadata
        assert parcel.metadata["refset_dir"] == str(reference_dir)
