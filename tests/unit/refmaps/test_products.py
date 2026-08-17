"""Tests for prepare-time products: stage-1 reference timeseries and
per-streamline endpoint values.

Fake connectome batches mimic the real HDF5 layout used by
``lacuna.assets.connectomes.functional_io`` / ``lacuna.io.convert.gsp1000_to_hdf5``
(``timeseries``, ``mask_indices``, ``mask_affine``, attr ``mask_shape``) --
adapted from ``tests/unit/test_prepare_parcellate_functional.py``'s
``_write_connectome`` fixture helper, the closest existing "prepare pass over
connectome batches" test in the repo.
"""

from __future__ import annotations

import json
import logging

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from nibabel.streamlines import Tractogram

from lacuna.assets.connectomes.functional_io import list_connectome_batch_files
from lacuna.refmaps.errors import RefmapError
from lacuna.refmaps.products import (
    _parcel_partition,
    _stage1_timeseries,
    _stream_endpoints,
    build_functional_product,
    build_structural_product,
    iter_connectome_subject_keys,
    list_sets,
    load_functional_product,
    load_structural_product,
    subject_key,
)
from lacuna.refmaps.roi import build_set_from_roi_table
from lacuna.refmaps.types import ReferenceMapSet

MASK_SHAPE = (4, 4, 4)
MASK_AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
# 8 in-mask voxels: a 2x2x2 corner block.
VOXEL_COORDS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]

N_FAKE_SUBJECTS = 5
T_FAKE = 15
N_FAKE_STREAMLINES = 20


def _write_connectome(path, timeseries, mask_indices, mask_affine, mask_shape):
    with h5py.File(path, "w") as hf:
        hf.create_dataset("timeseries", data=timeseries)
        hf.create_dataset("mask_indices", data=mask_indices)
        hf.create_dataset("mask_affine", data=mask_affine)
        hf.attrs["mask_shape"] = np.asarray(mask_shape, dtype=np.int32)


def _make_refset(name: str, targets: dict[str, np.ndarray]) -> ReferenceMapSet:
    """Build a ReferenceMapSet on MASK_SHAPE/MASK_AFFINE with values at VOXEL_COORDS."""
    maps = {}
    for target, values in targets.items():
        data = np.zeros(MASK_SHAPE, dtype=np.float32)
        for (x, y, z), v in zip(VOXEL_COORDS, values, strict=True):
            data[x, y, z] = v
        maps[target] = nib.Nifti1Image(data, MASK_AFFINE)
    return ReferenceMapSet(
        name=name, maps=maps, space="MNI152NLin6Asym", resolution=2.0, domain="custom"
    )


@pytest.fixture
def small_refset():
    rng = np.random.default_rng(1)
    n_vox = len(VOXEL_COORDS)
    return _make_refset(
        "small",
        {
            "T1": rng.standard_normal(n_vox),
            "T2": rng.standard_normal(n_vox),
        },
    )


@pytest.fixture
def second_refset():
    rng = np.random.default_rng(2)
    n_vox = len(VOXEL_COORDS)
    return _make_refset("second", {"T3": rng.standard_normal(n_vox)})


@pytest.fixture
def fake_connectome(tmp_path):
    """Two batch files splitting N_FAKE_SUBJECTS subjects, mimicking real layout."""
    rng = np.random.default_rng(0)
    n_vox = len(VOXEL_COORDS)
    mask_indices = np.array(VOXEL_COORDS).T  # (3, n_vox)

    ts = rng.standard_normal((N_FAKE_SUBJECTS, T_FAKE, n_vox)).astype(np.float32)

    conn_dir = tmp_path / "connectome"
    conn_dir.mkdir()
    # Split 5 subjects across two batch files: 3 + 2.
    _write_connectome(conn_dir / "batch0.h5", ts[:3], mask_indices, MASK_AFFINE, MASK_SHAPE)
    _write_connectome(conn_dir / "batch1.h5", ts[3:], mask_indices, MASK_AFFINE, MASK_SHAPE)
    return conn_dir


@pytest.fixture
def tiny_tck(tmp_path):
    """~20 straight-line streamlines living inside the refset grid's world extent."""
    rng = np.random.default_rng(3)
    streams = []
    for _ in range(N_FAKE_STREAMLINES):
        start = rng.uniform(0.5, 5.5, size=3)
        end = rng.uniform(0.5, 5.5, size=3)
        pts = np.linspace(start, end, num=5).astype(np.float32)
        streams.append(pts)
    path = tmp_path / "tiny.tck"
    nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(path))
    return path


class TestFunctionalProduct:
    def test_stage1_timeseries_shape_and_keys(self, fake_connectome, small_refset, tmp_path):
        build_functional_product(
            [small_refset], connectome_path=fake_connectome, output_dir=tmp_path
        )
        prod = load_functional_product(tmp_path, small_refset.name)
        assert prod.timeseries.shape == (N_FAKE_SUBJECTS, T_FAKE, len(small_refset.targets))
        assert list(prod.targets) == list(small_refset.targets)
        assert len(prod.subject_keys) == N_FAKE_SUBJECTS
        assert len(set(prod.subject_keys)) == N_FAKE_SUBJECTS  # all unique
        # Positional identity spans both batch files.
        assert prod.subject_keys[0] == "batch0.h5::0"
        assert prod.subject_keys[3] == "batch1.h5::0"

    def test_multiple_sets_one_pass(
        self, fake_connectome, small_refset, second_refset, tmp_path, monkeypatch
    ):
        import lacuna.refmaps.products as products_mod

        original = products_mod.read_batch_timeseries
        calls = []

        def counting_read(path):
            calls.append(path)
            return original(path)

        monkeypatch.setattr(products_mod, "read_batch_timeseries", counting_read)

        build_functional_product(
            [small_refset, second_refset], connectome_path=fake_connectome, output_dir=tmp_path
        )

        n_batches = len(list_connectome_batch_files(fake_connectome))
        # One read per batch file, regardless of the number of sets.
        assert len(calls) == n_batches

    def test_set_independence(self, fake_connectome, small_refset, second_refset, tmp_path):
        # Spec model-boundary rule: preparing set A alone vs. together with
        # set B must yield IDENTICAL timeseries for A (sets are separate
        # models).
        out_a = tmp_path / "alone"
        out_ab = tmp_path / "together"
        build_functional_product([small_refset], connectome_path=fake_connectome, output_dir=out_a)
        build_functional_product(
            [small_refset, second_refset], connectome_path=fake_connectome, output_dir=out_ab
        )
        a1 = load_functional_product(out_a, small_refset.name).timeseries
        a2 = load_functional_product(out_ab, small_refset.name).timeseries
        np.testing.assert_allclose(a1, a2)

    def test_planted_pattern_recovered(self, tmp_path):
        rng = np.random.default_rng(7)
        n_vox = len(VOXEL_COORDS)
        mask_indices = np.array(VOXEL_COORDS).T

        T = 100
        known_ts = rng.standard_normal(T)
        map_pattern = rng.standard_normal(n_vox)

        refset = _make_refset("planted", {"T1": map_pattern})

        noise = 0.05 * rng.standard_normal((T, n_vox))
        bold = known_ts[:, None] * map_pattern[None, :] + noise  # (T, n_vox)

        full_bold = np.zeros((1, T, n_vox), dtype=np.float32)
        full_bold[0] = bold

        conn_dir = tmp_path / "conn"
        conn_dir.mkdir()
        _write_connectome(conn_dir / "batch0.h5", full_bold, mask_indices, MASK_AFFINE, MASK_SHAPE)

        out = tmp_path / "out"
        build_functional_product([refset], connectome_path=conn_dir, output_dir=out)
        prod = load_functional_product(out, "planted")
        stage1_ts = prod.timeseries[0, :, 0]

        r = np.corrcoef(stage1_ts, known_ts)[0, 1]
        assert abs(r) > 0.9

    def test_resamples_mismatched_grid(self, fake_connectome, tmp_path):
        # Refset on a different (finer) grid than the connectome mask; must
        # be resampled onto the connectome grid rather than erroring.
        fine_affine = np.diag([1.0, 1.0, 1.0, 1.0])
        fine_shape = (8, 8, 8)
        # Varying (and everywhere-nonzero) so the resampled map still has
        # variance over the stage-1 mask: a constant map is rejected by the
        # zero-variance guard, which is a different behaviour than the
        # resampling this test is about.
        data = (np.arange(np.prod(fine_shape), dtype=np.float32) + 1.0).reshape(fine_shape)
        refset = ReferenceMapSet(
            name="fine",
            maps={"F1": nib.Nifti1Image(data, fine_affine)},
            space="MNI152NLin6Asym",
            resolution=1.0,
            domain="custom",
        )
        out = tmp_path / "out"
        build_functional_product([refset], connectome_path=fake_connectome, output_dir=out)
        prod = load_functional_product(out, "fine")
        assert prod.timeseries.shape == (N_FAKE_SUBJECTS, T_FAKE, 1)
        assert np.isfinite(prod.timeseries).all()

    def test_empty_sets_raises(self, fake_connectome, tmp_path):
        with pytest.raises(RefmapError):
            build_functional_product([], connectome_path=fake_connectome, output_dir=tmp_path)

    def test_duplicate_set_names_raises(self, fake_connectome, small_refset, tmp_path):
        dup = _make_refset("small", {"T1": np.ones(len(VOXEL_COORDS))})
        with pytest.raises(RefmapError):
            build_functional_product(
                [small_refset, dup], connectome_path=fake_connectome, output_dir=tmp_path
            )

    def test_overwrite_protection(self, fake_connectome, small_refset, tmp_path):
        build_functional_product(
            [small_refset], connectome_path=fake_connectome, output_dir=tmp_path
        )
        with pytest.raises(FileExistsError):
            build_functional_product(
                [small_refset], connectome_path=fake_connectome, output_dir=tmp_path
            )
        # overwrite=True succeeds
        build_functional_product(
            [small_refset], connectome_path=fake_connectome, output_dir=tmp_path, overwrite=True
        )

    def test_empty_stage1_mask_raises(self, fake_connectome, tmp_path):
        # A target with an all-zero map means the intersection-of-nonzero
        # stage-1 mask is empty.
        refset = _make_refset("allzero", {"Z": np.zeros(len(VOXEL_COORDS))})
        with pytest.raises(RefmapError):
            build_functional_product([refset], connectome_path=fake_connectome, output_dir=tmp_path)

    def test_warns_on_high_collinearity(self, fake_connectome, tmp_path, caplog):
        # T2 is T1 plus a tiny perturbation: extremely collinear (huge
        # condition number) but not exactly rank-deficient.
        rng = np.random.default_rng(11)
        n_vox = len(VOXEL_COORDS)
        t1 = rng.standard_normal(n_vox)
        t2 = t1 + 1e-8 * rng.standard_normal(n_vox)
        refset = _make_refset("collinear", {"T1": t1, "T2": t2})

        with caplog.at_level(logging.WARNING, logger="lacuna.refmaps.products"):
            build_functional_product([refset], connectome_path=fake_connectome, output_dir=tmp_path)
        messages = [record.getMessage() for record in caplog.records]
        assert any("condition number" in m for m in messages)
        assert any("collinear" in m for m in messages)

    def test_vif_warns_and_names_collinear_targets(self, fake_connectome, tmp_path, caplog):
        # T2 = 0.95*T1 + noise (rho tuned so the realized sample correlation
        # over 8 voxels lands ~0.977): collinear enough to push VIF well
        # past the warning threshold for both targets, but not exactly
        # rank-deficient.
        rng = np.random.default_rng(1)
        n_vox = len(VOXEL_COORDS)
        t1 = rng.standard_normal(n_vox)
        e = rng.standard_normal(n_vox)
        t2 = 0.95 * t1 + np.sqrt(1 - 0.95**2) * e
        refset = _make_refset("vifpair", {"T1": t1, "T2": t2})

        with caplog.at_level(logging.WARNING, logger="lacuna.refmaps.products"):
            build_functional_product([refset], connectome_path=fake_connectome, output_dir=tmp_path)

        prod = load_functional_product(tmp_path, "vifpair")
        assert prod.metadata["vif"]["T1"] > 5
        assert prod.metadata["vif"]["T2"] > 5
        assert prod.metadata["max_vif"] == pytest.approx(max(prod.metadata["vif"].values()))
        assert isinstance(prod.metadata["condition_number"], float)

        messages = [record.getMessage() for record in caplog.records]
        assert any("T1" in m and "T2" in m and "VIF" in m for m in messages)

    def test_collinearity_diagnostics_are_scale_invariant(self, fake_connectome, tmp_path, caplog):
        """Per-target rescaling must not move ANY reported diagnostic.

        Two designs that are per-target affine transforms of one another are
        statistically identical -- same VIFs, same partial betas up to a
        positive rescaling. ``cond(X^T X)`` is not scale-invariant and used
        to swing by orders of magnitude between such arms (measured: 4.6x on
        real sets, with the old ``cond > 1000`` warning firing on the
        better-conditioned one). The reported condition number is now that
        of the correlation matrix, so it cannot.
        """
        rng = np.random.default_rng(5)
        n_vox = len(VOXEL_COORDS)
        t1 = rng.standard_normal(n_vox) + 5.0
        t2 = rng.standard_normal(n_vox) + 5.0
        plain = _make_refset("plain", {"T1": t1, "T2": t2})
        rescaled = _make_refset("rescaled", {"T1": 1000.0 * t1 + 7.0, "T2": 0.001 * t2 - 2.0})

        with caplog.at_level(logging.WARNING, logger="lacuna.refmaps.products"):
            build_functional_product(
                [plain, rescaled], connectome_path=fake_connectome, output_dir=tmp_path
            )

        a = load_functional_product(tmp_path, "plain").metadata
        b = load_functional_product(tmp_path, "rescaled").metadata
        # Tolerance is float32 map storage, not the diagnostic: the two arms
        # are the same design in exact arithmetic.
        for target in ("T1", "T2"):
            assert a["vif"][target] == pytest.approx(b["vif"][target], rel=1e-4)
        assert a["condition_number"] == pytest.approx(b["condition_number"], rel=1e-4)

        # Neither arm is actually collinear, so neither warns -- in
        # particular the rescaled one does not, which cond(X^T X) > 1000
        # could not have managed (its X^T X condition number is ~1e12).
        messages = [record.getMessage() for record in caplog.records]
        assert not any("condition number" in m for m in messages)

    def test_condition_number_is_the_correlation_matrix_one(
        self, fake_connectome, small_refset, tmp_path
    ):
        build_functional_product(
            [small_refset], connectome_path=fake_connectome, output_dir=tmp_path
        )
        prod = load_functional_product(tmp_path, small_refset.name)
        x = np.column_stack(
            [
                np.asarray(small_refset.get_map(t).dataobj)[tuple(np.array(VOXEL_COORDS).T)]
                for t in small_refset.targets
            ]
        )
        expected = float(np.linalg.cond(np.corrcoef(x, rowvar=False)))
        assert prod.metadata["condition_number"] == pytest.approx(expected, rel=1e-6)

    def test_no_vif_warning_for_near_orthogonal_maps(self, fake_connectome, tmp_path, caplog):
        rng = np.random.default_rng(2)
        n_vox = len(VOXEL_COORDS)
        refset = _make_refset(
            "orthogonalish",
            {"T1": rng.standard_normal(n_vox), "T2": rng.standard_normal(n_vox)},
        )

        with caplog.at_level(logging.WARNING, logger="lacuna.refmaps.products"):
            build_functional_product([refset], connectome_path=fake_connectome, output_dir=tmp_path)

        prod = load_functional_product(tmp_path, "orthogonalish")
        assert prod.metadata["vif"]["T1"] < 5
        assert prod.metadata["vif"]["T2"] < 5

        messages = [record.getMessage() for record in caplog.records]
        assert not any("VIF" in m for m in messages)

    def test_vif_metadata_round_trips_and_is_json_serializable(
        self, fake_connectome, small_refset, tmp_path
    ):
        build_functional_product(
            [small_refset], connectome_path=fake_connectome, output_dir=tmp_path
        )
        prod = load_functional_product(tmp_path, small_refset.name)

        assert set(prod.metadata["vif"]) == set(small_refset.targets)
        for v in prod.metadata["vif"].values():
            assert isinstance(v, float)
        assert isinstance(prod.metadata["max_vif"], float)
        assert isinstance(prod.metadata["condition_number"], float)
        # Round-trips through JSON with no numpy scalar types surviving.
        json.loads(json.dumps(prod.metadata))

    def test_rank_deficient_painted_set_raises(self, fake_connectome, tmp_path):
        # A parcellation matching the connectome grid, split into 2 parcels
        # over the 8 in-mask voxels (4 voxels each), painted with an ROI
        # table that has MORE target columns (3) than parcels (2): every
        # target column is then a linear combination of the same 2
        # parcel-indicator vectors, so the stage-1 design is guaranteed
        # rank-deficient (rank <= 2 < 3 targets).
        parc_data = np.zeros(MASK_SHAPE, dtype="int16")
        for i, (x, y, z) in enumerate(VOXEL_COORDS):
            parc_data[x, y, z] = 1 if i < 4 else 2
        parc_img = nib.Nifti1Image(parc_data, MASK_AFFINE)
        parc_path = tmp_path / "parc.nii.gz"
        nib.save(parc_img, parc_path)
        labels_path = tmp_path / "labels.txt"
        labels_path.write_text("1 parcelA\n2 parcelB\n")

        table_path = tmp_path / "expr.tsv"
        pd.DataFrame(
            {
                "region": ["parcelA", "parcelB"],
                "T1": [1.0, 2.0],
                "T2": [3.0, 4.0],
                "T3": [5.0, 6.0],
            }
        ).to_csv(table_path, sep="\t", index=False)

        refset = build_set_from_roi_table(
            table_path,
            parcellation_img=parc_path,
            parcellation_labels=labels_path,
            name="painted",
            space="MNI152NLin6Asym",
            resolution=2.0,
            normalize="none",
        )

        with pytest.raises(RefmapError, match="rank-deficient"):
            build_functional_product(
                [refset], connectome_path=fake_connectome, output_dir=tmp_path / "out"
            )

    def test_constant_target_raises_naming_set_and_target(self, fake_connectome, tmp_path):
        """A zero-variance target is reported by name, not as an opaque SVD failure.

        A map that is constant (but nonzero) over the stage-1 mask used to
        survive the rank check -- which ran on the UNCENTERED matrix, where a
        constant column is rank-1 on its own -- and then produce a NaN row out
        of ``np.corrcoef``. ``np.linalg.inv`` accepts NaN silently, so the VIF
        comparisons quietly did nothing and ``np.linalg.cond`` finally raised
        a bare ``LinAlgError: SVD did not converge``, which surfaced through
        the CLI as "Error: SVD did not converge" naming neither the set nor
        the target.
        """
        rng = np.random.default_rng(11)
        n_vox = len(VOXEL_COORDS)
        refset = _make_refset(
            "flat",
            {
                "T1": rng.standard_normal(n_vox) + 5.0,
                "T2": rng.standard_normal(n_vox) + 5.0,
                "FLAT": np.full(n_vox, 3.0),
            },
        )
        with pytest.raises(RefmapError) as excinfo:
            build_functional_product(
                [refset], connectome_path=fake_connectome, output_dir=tmp_path / "out"
            )
        message = str(excinfo.value)
        assert "flat" in message  # the set
        assert "FLAT" in message  # the offending target
        assert "constant" in message
        assert "SVD" not in message

    def test_rank_check_runs_on_the_centered_design(self):
        """Rank deficiency that only appears after centring is still caught.

        ``_stage1_timeseries`` demeans every column before ``lstsq``, so the
        design the solver sees is the centred one. ``T2 = 1 - T1`` is
        full-rank uncentred but collapses to a single direction once centred,
        so the solver has a rank-1 problem for 2 targets; the check must fail
        it, with the actionable rank-deficiency message.
        """
        from lacuna.refmaps.products import _check_stage1_collinearity

        rng = np.random.default_rng(12)
        t1 = rng.uniform(0.2, 0.8, 64)
        matrix = np.vstack([t1, 1.0 - t1])  # (n_targets, n_voxels), float64
        mask = np.ones(matrix.shape[1], dtype=bool)

        x = matrix.T
        assert np.linalg.matrix_rank(x) == 2  # full rank BEFORE centring
        assert np.linalg.matrix_rank(x - x.mean(axis=0)) == 1  # deficient after

        with pytest.raises(RefmapError, match="rank-deficient"):
            _check_stage1_collinearity("mirror", ["T1", "T2"], matrix, mask)

    def test_constant_column_check_precedes_corrcoef(self):
        """The zero-variance guard fires before np.corrcoef can emit a NaN row."""
        from lacuna.refmaps.products import _check_stage1_collinearity

        rng = np.random.default_rng(13)
        matrix = np.vstack(
            [rng.standard_normal(64) + 5.0, np.full(64, 3.0), rng.standard_normal(64) + 5.0]
        )
        mask = np.ones(matrix.shape[1], dtype=bool)
        with pytest.raises(RefmapError, match="constant"):
            _check_stage1_collinearity("s", ["A", "FLAT", "B"], matrix, mask)

    def test_parcel_fast_path_matches_voxel_space_exactly(self, fake_connectome, tmp_path):
        """A piecewise-constant design is solved in parcel space, identically.

        Voxel-space OLS on a painted set and voxel-count-weighted parcel-space
        WLS are the same estimator (an algebraic identity, verified to 1.4e-15
        relative on the real sets), so the product must be unchanged.
        """
        n_vox = len(VOXEL_COORDS)
        parcel_of = np.array([0, 0, 0, 1, 1, 1, 2, 2])
        t1 = np.array([1.0, -0.5, 2.0])[parcel_of]
        t2 = np.array([0.25, 3.0, -1.5])[parcel_of]
        refset = _make_refset("painted", {"T1": t1, "T2": t2})

        build_functional_product([refset], connectome_path=fake_connectome, output_dir=tmp_path)
        prod = load_functional_product(tmp_path, "painted")

        matrix = np.vstack([t1, t2]).astype(np.float64)
        mask1 = np.ones(n_vox, dtype=bool)
        assert _parcel_partition(matrix[:, mask1].T)["x"].shape[0] == 3

        expected = []
        for bf in list_connectome_batch_files(fake_connectome):
            with h5py.File(bf, "r") as hf:
                batch = hf["timeseries"][:]
            for i in range(batch.shape[0]):
                expected.append(_stage1_timeseries(batch[i], matrix, mask1))
        np.testing.assert_allclose(prod.timeseries, np.stack(expected), rtol=1e-5, atol=1e-6)

    def test_voxel_native_design_does_not_take_the_parcel_fast_path(self, small_refset):
        x = np.column_stack(
            [
                np.asarray(small_refset.get_map(t).dataobj)[tuple(np.array(VOXEL_COORDS).T)]
                for t in small_refset.targets
            ]
        )
        assert _parcel_partition(x) is None

    def test_subject_keys_match_shared_helper(self, fake_connectome, small_refset, tmp_path):
        build_functional_product(
            [small_refset], connectome_path=fake_connectome, output_dir=tmp_path
        )
        prod = load_functional_product(tmp_path, small_refset.name)
        assert list(iter_connectome_subject_keys(fake_connectome)) == prod.subject_keys

    def test_subject_key_helper_format(self, tmp_path):
        assert subject_key(tmp_path / "batch3.h5", 7) == "batch3.h5::7"


class TestStructuralProduct:
    def test_endpoint_values_shape(self, small_refset, tiny_tck, tmp_path):
        build_structural_product([small_refset], tractogram_path=tiny_tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path, small_refset.name)
        # (n_streamlines, 2 endpoints, n_targets): both endpoints kept apart.
        assert prod.endpoint_values_raw.shape == (
            N_FAKE_STREAMLINES,
            2,
            len(small_refset.targets),
        )
        assert prod.normalization_mean.shape == (len(small_refset.targets),)
        assert prod.normalization_sd.shape == (len(small_refset.targets),)
        assert prod.endpoints_start.shape == (N_FAKE_STREAMLINES, 3)
        assert prod.endpoints_end.shape == (N_FAKE_STREAMLINES, 3)
        assert list(prod.targets) == list(small_refset.targets)
        assert prod.metadata["endpoint_values"] == "raw_per_endpoint"

    def test_raw_endpoint_values_are_the_two_sampled_endpoints(
        self, small_refset, tiny_tck, tmp_path
    ):
        """An un-normalized set's maps ARE the raw values, so each stored
        endpoint must equal the map sampled at that endpoint's voxel."""
        build_structural_product([small_refset], tractogram_path=tiny_tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path, small_refset.name)

        t_idx = prod.targets.index("T1")
        data = np.asarray(small_refset.get_map("T1").dataobj)
        starts = prod.endpoints_start
        ends = prod.endpoints_end
        np.testing.assert_allclose(
            prod.endpoint_values_raw[:, 0, t_idx],
            data[starts[:, 0], starts[:, 1], starts[:, 2]],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            prod.endpoint_values_raw[:, 1, t_idx],
            data[ends[:, 0], ends[:, 1], ends[:, 2]],
            atol=1e-6,
        )

    def test_mean_combination_matches_the_endpoint_mean(self, small_refset, tiny_tck, tmp_path):
        build_structural_product([small_refset], tractogram_path=tiny_tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path, small_refset.name)

        t_idx = prod.targets.index("T1")
        data = np.asarray(small_refset.get_map("T1").dataobj)
        starts = prod.endpoints_start
        ends = prod.endpoints_end
        expected = (
            data[starts[:, 0], starts[:, 1], starts[:, 2]]
            + data[ends[:, 0], ends[:, 1], ends[:, 2]]
        ) / 2.0
        np.testing.assert_allclose(
            prod.combined_values("mean")[:, t_idx], expected, rtol=1e-6, atol=1e-6
        )

    def test_unknown_combination_rule_raises(self, small_refset, tiny_tck, tmp_path):
        build_structural_product([small_refset], tractogram_path=tiny_tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path, small_refset.name)
        with pytest.raises(RefmapError, match="endpoint_combine"):
            prod.combined_values("product")

    def test_normalized_set_stores_pre_normalization_values(self, tmp_path, tiny_tck):
        """The set on disk is z-scored; the product must store what the maps
        held BEFORE that transform, plus the parameters to undo/redo it."""
        from lacuna.refmaps.store import build_reference_set

        source = tmp_path / "maps"
        source.mkdir()
        rng = np.random.default_rng(7)
        raw = {}
        for label in ("A", "B"):
            data = np.zeros(MASK_SHAPE, dtype=np.float32)
            for x, y, z in VOXEL_COORDS:
                data[x, y, z] = rng.uniform(10.0, 90.0)
            # target names are derived from the filename stem
            raw[f"{label}_space-MNI152NLin6Asym"] = data
            nib.save(
                nib.Nifti1Image(data, MASK_AFFINE),
                source / f"{label}_space-MNI152NLin6Asym.nii.gz",
            )

        refset = build_reference_set(source, name="normed", normalize="common-support")
        target_a = refset.targets[0]
        # sanity: the set's maps are NOT the raw values any more
        assert not np.allclose(np.asarray(refset.get_map(target_a).dataobj), raw[target_a])

        out = tmp_path / "out"
        build_structural_product([refset], tractogram_path=tiny_tck, output_dir=out)
        prod = load_structural_product(out, "normed")

        t_idx = prod.targets.index(target_a)
        starts = prod.endpoints_start
        expected_raw = raw[target_a][starts[:, 0], starts[:, 1], starts[:, 2]]
        np.testing.assert_allclose(
            prod.endpoint_values_raw[:, 0, t_idx], expected_raw, rtol=1e-5, atol=1e-4
        )

        nz = raw[target_a][raw[target_a] != 0]
        assert prod.normalization_sd[t_idx] > 0
        assert prod.normalization_mean[t_idx] == pytest.approx(nz.mean(), rel=1e-5)

    def test_mean_combination_reproduces_the_previous_implementation(self, tmp_path, tiny_tck):
        """Regression guard for the schema change: for the `mean` rule the
        product must yield exactly what the old implementation stored --
        the mean of the two values sampled from the NORMALIZED maps."""
        from lacuna.refmaps.store import build_reference_set

        source = tmp_path / "maps"
        source.mkdir()
        rng = np.random.default_rng(11)
        for label in ("A", "B"):
            data = np.zeros(MASK_SHAPE, dtype=np.float32)
            for x, y, z in VOXEL_COORDS:
                data[x, y, z] = rng.uniform(1.0, 50.0)
            nib.save(
                nib.Nifti1Image(data, MASK_AFFINE),
                source / f"{label}_space-MNI152NLin6Asym.nii.gz",
            )
        refset = build_reference_set(source, name="normed", normalize="common-support")

        out = tmp_path / "out"
        build_structural_product([refset], tractogram_path=tiny_tck, output_dir=out)
        prod = load_structural_product(out, "normed")

        for t_idx, target in enumerate(prod.targets):
            normalized = np.asarray(refset.get_map(target).dataobj)
            starts, ends = prod.endpoints_start, prod.endpoints_end
            # exactly the old build_structural_product line
            previous = (
                normalized[starts[:, 0], starts[:, 1], starts[:, 2]]
                + normalized[ends[:, 0], ends[:, 1], ends[:, 2]]
            ) / 2.0
            np.testing.assert_allclose(
                prod.combined_values("mean")[:, t_idx], previous, rtol=1e-5, atol=1e-6
            )

    def test_set_without_recorded_normalization_params_is_rejected(
        self, small_refset, tiny_tck, tmp_path
    ):
        """No silent fallback: a set that says it was z-scored but cannot say
        with what has no recoverable raw values."""
        small_refset.metadata["normalize"] = "common-support"
        with pytest.raises(RefmapError, match="normalization parameters"):
            build_structural_product([small_refset], tractogram_path=tiny_tck, output_dir=tmp_path)

    def test_old_schema_product_is_rejected_with_an_actionable_error(
        self, small_refset, tiny_tck, tmp_path
    ):
        build_structural_product([small_refset], tractogram_path=tiny_tck, output_dir=tmp_path)
        path = tmp_path / "sets" / small_refset.name / "structural_endpoints.h5"
        with h5py.File(path, "r+") as hf:
            hf.attrs["schema_version"] = 1
        with pytest.raises(RefmapError, match="--overwrite"):
            load_structural_product(tmp_path, small_refset.name)

    def test_multiple_sets(self, small_refset, second_refset, tiny_tck, tmp_path):
        build_structural_product(
            [small_refset, second_refset], tractogram_path=tiny_tck, output_dir=tmp_path
        )
        assert sorted(list_sets(tmp_path)) == ["second", "small"]
        prod_small = load_structural_product(tmp_path, "small")
        prod_second = load_structural_product(tmp_path, "second")
        assert prod_small.endpoint_values_raw.shape[2] == 2
        assert prod_second.endpoint_values_raw.shape[2] == 1

    def test_empty_tractogram(self, small_refset, tmp_path):
        empty_path = tmp_path / "empty.tck"
        nib.streamlines.save(Tractogram([], affine_to_rasmm=np.eye(4)), str(empty_path))
        build_structural_product(
            [small_refset], tractogram_path=empty_path, output_dir=tmp_path / "out"
        )
        prod = load_structural_product(tmp_path / "out", small_refset.name)
        assert prod.endpoint_values_raw.shape == (0, 2, len(small_refset.targets))
        assert prod.combined_values("mean").shape == (0, len(small_refset.targets))

    def test_overwrite_protection(self, small_refset, tiny_tck, tmp_path):
        build_structural_product([small_refset], tractogram_path=tiny_tck, output_dir=tmp_path)
        with pytest.raises(FileExistsError):
            build_structural_product([small_refset], tractogram_path=tiny_tck, output_dir=tmp_path)
        build_structural_product(
            [small_refset], tractogram_path=tiny_tck, output_dir=tmp_path, overwrite=True
        )


class TestProgressReporting:
    """Both prepare-time passes are long enough that they must report
    progress; the bars themselves are TTY-gated (see
    tests/unit/test_progress_reporting.py), so the wiring is asserted by
    spying on the shared helper."""

    def _spy(self, monkeypatch):
        import lacuna.refmaps.products as products_mod

        seen: list[dict] = []
        original = products_mod.progress_bar

        def spy(iterable, **kwargs):
            seen.append(kwargs)
            return original(iterable, **kwargs)

        monkeypatch.setattr(products_mod, "progress_bar", spy)
        return seen

    def test_functional_build_reports_over_connectome_batches(
        self, fake_connectome, small_refset, tmp_path, monkeypatch
    ):
        seen = self._spy(monkeypatch)
        build_functional_product(
            [small_refset], connectome_path=fake_connectome, output_dir=tmp_path
        )
        batch_bars = [k for k in seen if k["unit"] == "batch"]
        assert batch_bars, seen
        assert batch_bars[0]["total"] == len(list_connectome_batch_files(fake_connectome))
        assert small_refset.name in batch_bars[0]["desc"]

    def test_structural_build_reports_over_targets(
        self, small_refset, tiny_tck, tmp_path, monkeypatch
    ):
        seen = self._spy(monkeypatch)
        build_structural_product([small_refset], tractogram_path=tiny_tck, output_dir=tmp_path)
        target_bars = [k for k in seen if k["unit"] == "target"]
        assert target_bars, seen
        assert target_bars[0]["total"] == len(small_refset.targets)
        assert small_refset.name in target_bars[0]["desc"]


class TestListSets:
    def test_no_sets_dir_returns_empty(self, tmp_path):
        assert list_sets(tmp_path) == []

    def test_lists_functional_and_structural_sets(
        self, fake_connectome, small_refset, second_refset, tiny_tck, tmp_path
    ):
        build_functional_product(
            [small_refset], connectome_path=fake_connectome, output_dir=tmp_path
        )
        build_structural_product([second_refset], tractogram_path=tiny_tck, output_dir=tmp_path)
        assert sorted(list_sets(tmp_path)) == ["second", "small"]


class TestStreamEndpoints:
    """``_stream_endpoints`` reads endpoints lazily; it must match the eager form.

    The eager form -- ``nib.streamlines.load(path)`` then a list comprehension
    over ``streamlines`` -- is what this replaced. It materialised every point
    of every streamline (~12.5 GB for the full dTOR-985 tractogram) purely to
    read two points per streamline.
    """

    @staticmethod
    def _eager(path):
        tractogram = nib.streamlines.load(str(path))
        streamlines = tractogram.streamlines
        if not len(streamlines):
            return np.zeros((0, 3)), np.zeros((0, 3)), 0
        return (
            np.asarray([s[0] for s in streamlines], dtype=np.float64),
            np.asarray([s[-1] for s in streamlines], dtype=np.float64),
            len(streamlines),
        )

    def test_matches_the_eager_implementation(self, tiny_tck):
        starts, ends, n = _stream_endpoints(tiny_tck)
        e_starts, e_ends, e_n = self._eager(tiny_tck)
        assert n == e_n == N_FAKE_STREAMLINES
        np.testing.assert_array_equal(starts, e_starts)
        np.testing.assert_array_equal(ends, e_ends)

    def test_empty_tractogram(self, tmp_path):
        path = tmp_path / "empty.tck"
        nib.streamlines.save(Tractogram([], affine_to_rasmm=np.eye(4)), str(path))
        starts, ends, n = _stream_endpoints(path)
        assert n == 0
        assert starts.shape == (0, 3) and ends.shape == (0, 3)

    def test_single_point_streamlines(self, tmp_path):
        """A one-point streamline has start == end; it must not be skipped."""
        pts = [np.array([[1.0, 2.0, 3.0]], dtype=np.float32)]
        path = tmp_path / "one.tck"
        nib.streamlines.save(Tractogram(pts, affine_to_rasmm=np.eye(4)), str(path))
        starts, ends, n = _stream_endpoints(path)
        assert n == 1
        np.testing.assert_allclose(starts[0], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(starts, ends)

    def test_header_count_is_only_a_hint(self, tiny_tck, monkeypatch):
        """A wrong header count must not truncate or pad the result."""
        import nibabel as nib_mod

        real_load = nib_mod.streamlines.load

        def lying_load(path, **kwargs):
            tractogram = real_load(path, **kwargs)
            tractogram.header["count"] = 3  # far fewer than actually present
            return tractogram

        monkeypatch.setattr(nib_mod.streamlines, "load", lying_load)
        starts, ends, n = _stream_endpoints(tiny_tck)
        assert n == N_FAKE_STREAMLINES
        assert starts.shape == (N_FAKE_STREAMLINES, 3)
        np.testing.assert_array_equal(starts, self._eager(tiny_tck)[0])
