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

import logging

import h5py
import nibabel as nib
import numpy as np
import pytest
from nibabel.streamlines import Tractogram
from scipy.stats import spearmanr

from lacuna.assets.connectomes.functional_io import list_connectome_batch_files
from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.products import (
    StructuralProduct,
    _stream_endpoints,
    build_functional_product,
    build_structural_product,
    iter_connectome_subject_keys,
    load_functional_product,
    load_structural_product,
    subject_key,
)
from lacuna.reference.types import ReferenceMapSet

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


class TestEffectiveNSystems:
    """The diversity statistic: exp(Shannon entropy) over the target axis."""

    def test_single_dominant_target_scores_one(self):
        from lacuna.reference.products import effective_n_systems

        presence = np.array([[1.0, 5.0], [0.0, 0.0], [0.0, 0.0]])
        np.testing.assert_allclose(effective_n_systems(presence), [1.0, 1.0])

    def test_all_targets_equal_scores_the_target_count(self):
        from lacuna.reference.products import effective_n_systems

        presence = np.full((7, 3), 0.4)
        np.testing.assert_allclose(effective_n_systems(presence), [7.0] * 3)

    def test_scale_invariant_within_a_voxel(self):
        """Only the SHAPE of a voxel's presence vector matters, not its size."""
        from lacuna.reference.products import effective_n_systems

        base = np.array([[3.0], [1.0], [0.5]])
        np.testing.assert_allclose(effective_n_systems(base), effective_n_systems(base * 100.0))

    def test_non_finite_values_are_absence_not_dominance(self):
        """An infinity must not read as "one target owns this voxel".

        np.nan_to_num turns inf into 1.8e308, which then takes the whole of
        its voxel's composition and yields a diversity of exactly 1 -- an
        artifact indistinguishable from a real, strongly selective voxel.
        """
        import nibabel as nib
        import numpy as np

        from lacuna.reference.products import write_diversity_map

        affine = np.eye(4)
        a = np.array([[[1.0, np.inf, 2.0]]], dtype=np.float32)
        b = np.ones((1, 1, 3), dtype=np.float32)
        import tempfile
        from pathlib import Path as _Path

        out = _Path(tempfile.mkdtemp())
        path = write_diversity_map(
            {"A": nib.Nifti1Image(a, affine), "B": nib.Nifti1Image(b, affine)}, "focal", out
        )
        values = np.asarray(nib.load(path).dataobj).ravel()
        # Voxel 1: A is not a measurement there, B is -- one present target.
        assert values[1] == pytest.approx(1.0)
        # Voxel 0 has both, so it must exceed the single-target floor.
        assert values[0] > 1.0

    def test_empty_voxel_is_nan_not_zero(self):
        """No system present is absent data -- 0 is outside the statistic's range."""
        from lacuna.reference.products import effective_n_systems

        out = effective_n_systems(np.array([[0.0, 2.0], [0.0, 2.0]]))
        assert np.isnan(out[0])
        np.testing.assert_allclose(out[1], 2.0)

    def test_partial_mixture_lands_between_the_bounds(self):
        from lacuna.reference.products import effective_n_systems

        out = effective_n_systems(np.array([[0.7], [0.2], [0.1]]))
        assert 1.0 < out[0] < 3.0


class TestFunctionalProduct:
    def test_stage1_timeseries_shape_and_keys(self, fake_connectome, small_refset, tmp_path):
        build_functional_product(small_refset, connectome_path=fake_connectome, output_dir=tmp_path)
        prod = load_functional_product(tmp_path)
        assert prod.timeseries.shape == (N_FAKE_SUBJECTS, T_FAKE, len(small_refset.targets))
        assert list(prod.targets) == list(small_refset.targets)
        assert len(prod.subject_keys) == N_FAKE_SUBJECTS
        assert len(set(prod.subject_keys)) == N_FAKE_SUBJECTS  # all unique
        # Positional identity spans both batch files.
        assert prod.subject_keys[0] == "batch0.h5::0"
        assert prod.subject_keys[3] == "batch1.h5::0"

    def test_networkmaps_written_per_target_in_the_same_pass(
        self, fake_connectome, small_refset, tmp_path, monkeypatch
    ):
        """One networkmap per target, on the connectome grid, from ONE pass.

        The maps are a prepare-only by-product of the batch loop; requiring a
        second connectome read to produce them would double the cost of the
        most expensive prepare step.
        """
        import lacuna.reference.products as products_mod

        original = products_mod.read_batch_timeseries
        calls = []

        def counting_read(path):
            calls.append(path)
            return original(path)

        monkeypatch.setattr(products_mod, "read_batch_timeseries", counting_read)

        build_functional_product(small_refset, connectome_path=fake_connectome, output_dir=tmp_path)
        assert len(calls) == len(list_connectome_batch_files(fake_connectome))

        for target in small_refset.targets:
            path = tmp_path / f"target-{target}_lens-functional_networkmap.nii.gz"
            assert path.exists()
            img = nib.load(path)
            assert img.shape == MASK_SHAPE
            np.testing.assert_allclose(img.affine, MASK_AFFINE)
            data = img.get_fdata()
            # Mean correlations: bounded, and zero off the connectome mask.
            assert np.all(np.abs(data) <= 1.0 + 1e-6)
            off_mask = np.ones(MASK_SHAPE, dtype=bool)
            for x, y, z in VOXEL_COORDS:
                off_mask[x, y, z] = False
            assert np.all(data[off_mask] == 0)

    def test_networkmap_is_the_mean_voxel_correlation_oracle(
        self, fake_connectome, small_refset, tmp_path
    ):
        """Each voxel's value = mean over subjects of corr(voxel BOLD, stage-1 ts)."""
        prod = build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=tmp_path
        )

        bolds = []
        for batch in ("batch0.h5", "batch1.h5"):
            with h5py.File(fake_connectome / batch, "r") as hf:
                bolds.extend(hf["timeseries"][:])

        for j, target in enumerate(small_refset.targets):
            img = nib.load(tmp_path / f"target-{target}_lens-functional_networkmap.nii.gz")
            data = img.get_fdata()
            for v, (x, y, z) in enumerate(VOXEL_COORDS):
                expected = np.mean(
                    [
                        np.corrcoef(bold[:, v], prod.timeseries[s, :, j])[0, 1]
                        for s, bold in enumerate(bolds)
                    ]
                )
                np.testing.assert_allclose(data[x, y, z], expected, rtol=1e-4, atol=1e-6)

    def test_networkmap_peaks_where_the_signal_was_planted(self, tmp_path):
        """A planted target timeseries lights up the voxels that carry it."""
        rng = np.random.default_rng(21)
        n_vox = len(VOXEL_COORDS)
        mask_indices = np.array(VOXEL_COORDS).T

        T = 120
        known_ts = rng.standard_normal(T)
        planted = np.zeros(n_vox, dtype=bool)
        planted[:3] = True  # first three in-mask voxels carry the signal

        # Map: strong on the planted voxels, small-but-nonzero elsewhere so
        # the stage-1 mask still covers all 8 voxels.
        map_pattern = np.where(planted, 3.0, 0.1) + 0.01 * rng.standard_normal(n_vox)
        refset = _make_refset("net", {"T1": map_pattern})

        bold = 0.3 * rng.standard_normal((T, n_vox))
        bold[:, planted] += known_ts[:, None]

        full_bold = np.zeros((1, T, n_vox), dtype=np.float32)
        full_bold[0] = bold
        conn_dir = tmp_path / "conn"
        conn_dir.mkdir()
        _write_connectome(conn_dir / "batch0.h5", full_bold, mask_indices, MASK_AFFINE, MASK_SHAPE)

        out = tmp_path / "out"
        build_functional_product(refset, connectome_path=conn_dir, output_dir=out)

        img = nib.load(out / "target-T1_lens-functional_networkmap.nii.gz")
        data = img.get_fdata()
        values = np.array([data[x, y, z] for x, y, z in VOXEL_COORDS])
        assert values[planted].min() > values[~planted].max()
        assert values[planted].min() > 0.8  # strongly coupled where planted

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
        build_functional_product(refset, connectome_path=conn_dir, output_dir=out)
        prod = load_functional_product(out)
        stage1_ts = prod.timeseries[0, :, 0]

        # A correlation-valued stage 1 recovers the planted timecourse
        # MONOTONICALLY, not linearly: r_j(t) is the cosine between the frame
        # and the map, so as the planted amplitude grows the frame aligns ever
        # more closely with the map and the cosine saturates towards +/-1.
        # Rank agreement is therefore the property to assert. (Pearson lands
        # at ~0.80 here only because this fixture is a deliberately extreme
        # 8-voxel, near-noiseless toy; swept across realistic voxel counts and
        # BOLD-like SNR, correlation matches or beats the old beta-valued
        # stage 1 -- 0.9496 vs 0.9430 at 97k voxels with a shared global gain.)
        rho = spearmanr(stage1_ts, known_ts).statistic
        assert abs(rho) > 0.95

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
        build_functional_product(refset, connectome_path=fake_connectome, output_dir=out)
        prod = load_functional_product(out)
        assert prod.timeseries.shape == (N_FAKE_SUBJECTS, T_FAKE, 1)
        assert np.isfinite(prod.timeseries).all()

    def test_overwrite_protection(self, fake_connectome, small_refset, tmp_path):
        build_functional_product(small_refset, connectome_path=fake_connectome, output_dir=tmp_path)
        with pytest.raises(FileExistsError):
            build_functional_product(
                small_refset, connectome_path=fake_connectome, output_dir=tmp_path
            )
        # overwrite=True succeeds
        build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=tmp_path, overwrite=True
        )

    def test_empty_stage1_mask_raises(self, fake_connectome, tmp_path):
        # A target with an all-zero map means the intersection-of-nonzero
        # stage-1 mask is empty.
        refset = _make_refset("allzero", {"Z": np.zeros(len(VOXEL_COORDS))})
        with pytest.raises(ReferenceSetError):
            build_functional_product(refset, connectome_path=fake_connectome, output_dir=tmp_path)

    def test_diversity_map_is_written_and_bounded(self, fake_connectome, small_refset, tmp_path):
        """The prepared diversity map exists, is on the connectome grid, and is
        bounded by [1, n_informative_targets] wherever it is defined."""
        from lacuna.reference.products import build_functional_product

        build_functional_product(small_refset, connectome_path=fake_connectome, output_dir=tmp_path)
        path = tmp_path / "lens-functional_desc-diversity_map.nii.gz"
        assert path.exists()
        data = np.asarray(nib.load(path).dataobj)
        assert data.shape == MASK_SHAPE
        finite = data[np.isfinite(data)]
        assert finite.size, "diversity map is NaN everywhere"
        assert finite.min() >= 1.0 - 1e-6
        assert finite.max() <= len(small_refset.targets) + 1e-6

    def test_diversity_map_ignores_empty_targets(self, fake_connectome, tmp_path):
        """An empty target must not count as a system that is absent everywhere.

        Adding one to a set may not change the diversity map at all -- otherwise
        a declared-empty placeholder would silently deflate every voxel.
        """
        from lacuna.reference.products import build_functional_product

        n_vox = len(VOXEL_COORDS)
        rng = np.random.default_rng(31)
        a, b = rng.standard_normal(n_vox), rng.standard_normal(n_vox)
        build_functional_product(
            _make_refset("plain", {"A": a, "B": b}),
            connectome_path=fake_connectome,
            output_dir=tmp_path / "plain",
        )
        build_functional_product(
            _make_refset("padded", {"A": a, "Z": np.zeros(n_vox), "B": b}),
            connectome_path=fake_connectome,
            output_dir=tmp_path / "padded",
        )
        plain = np.asarray(
            nib.load(tmp_path / "plain" / "lens-functional_desc-diversity_map.nii.gz").dataobj
        )
        padded = np.asarray(
            nib.load(tmp_path / "padded" / "lens-functional_desc-diversity_map.nii.gz").dataobj
        )
        np.testing.assert_allclose(plain, padded, equal_nan=True)

    def test_absent_target_scores_nan_not_the_tractogram_mean(self, tiny_tck, tmp_path):
        """An empty target must be NaN on BOTH structural aggregates.

        combined_values returns z-scored product weights, so 0.0 is exactly
        the tractogram mean: leaving an absent target at 0 ranks it as a
        perfectly ordinary target rather than as missing. The focal and
        functional lenses already score such a target NaN.
        """
        from lacuna.reference.products import build_structural_product

        n_vox = len(VOXEL_COORDS)
        rng = np.random.default_rng(41)
        refset = _make_refset(
            "absent",
            {
                "A": rng.standard_normal(n_vox),
                "Z": np.zeros(n_vox),
                "B": rng.standard_normal(n_vox),
            },
        )
        refset.metadata.update(
            {
                "normalize": "zscore",
                "normalize_params": {t: {"mean": 0.5, "sd": 0.2} for t in ("A", "Z", "B")},
            }
        )
        prod = build_structural_product(refset, tractogram_path=tiny_tck, output_dir=tmp_path)

        z = prod.targets.index("Z")
        for rule in ("product", "mean"):
            column = prod.combined_values(rule)[:, z]
            assert np.all(np.isnan(column)), f"{rule}: absent target is not NaN"
        for rule in ("product", "mean"):
            for present in ("A", "B"):
                column = prod.combined_values(rule)[:, prod.targets.index(present)]
                assert np.all(np.isfinite(column)), f"{rule}: {present} was collaterally NaN"

    def test_present_but_constant_target_stays_zero(self, tiny_tck, tmp_path):
        """A target that IS present but whose weights never vary keeps 0.

        Every streamline then sits exactly at the mean, so 0 is the correct
        z-score -- this case must not be swept up by the absent-target rule.
        """
        from lacuna.reference.products import build_structural_product

        n_vox = len(VOXEL_COORDS)
        refset = _make_refset("flat", {"C": np.ones(n_vox), "D": np.ones(n_vox)})
        refset.metadata.update(
            {
                "normalize": "zscore",
                "normalize_params": {t: {"mean": 0.0, "sd": 1.0} for t in ("C", "D")},
            }
        )
        prod = build_structural_product(refset, tractogram_path=tiny_tck, output_dir=tmp_path)
        column = prod.combined_values("product")[:, prod.targets.index("C")]
        assert np.all(column == 0.0), "a present-but-constant target must stay 0, not NaN"

    def test_empty_target_does_not_veto_the_others(self, fake_connectome, tmp_path):
        """An empty target must not change any other target's stage-1 timeseries.

        A declared-empty axis (an intentionally empty gene set, say) is all
        zeros, so intersecting it into the stage-1 mask would empty the mask
        and fail the whole build. It must instead be dropped from the
        intersection and scored NaN, leaving the informative targets bit-for-bit
        identical to a set that never contained it -- that is the univariate
        contract.
        """
        rng = np.random.default_rng(23)
        n_vox = len(VOXEL_COORDS)
        a, b = rng.standard_normal(n_vox), rng.standard_normal(n_vox)

        with_empty = build_functional_product(
            _make_refset("withempty", {"A": a, "Z": np.zeros(n_vox), "B": b}),
            connectome_path=fake_connectome,
            output_dir=tmp_path / "with",
        )
        without = build_functional_product(
            _make_refset("without", {"A": a, "B": b}),
            connectome_path=fake_connectome,
            output_dir=tmp_path / "without",
        )

        assert with_empty.targets == ["A", "Z", "B"]
        z = with_empty.targets.index("Z")
        assert np.all(np.isnan(with_empty.timeseries[:, :, z]))

        for target in ("A", "B"):
            np.testing.assert_array_equal(
                with_empty.timeseries[:, :, with_empty.targets.index(target)],
                without.timeseries[:, :, without.targets.index(target)],
            )

    def test_empty_target_networkmap_is_all_nan(self, fake_connectome, tmp_path):
        """The empty target still gets a map file, and it is NaN, not zeros.

        The spatial scorer requires one network map per target, so the file
        must exist; zeros would read as a genuine correlation of zero.
        """
        n_vox = len(VOXEL_COORDS)
        rng = np.random.default_rng(24)
        build_functional_product(
            _make_refset("nanmap", {"A": rng.standard_normal(n_vox), "Z": np.zeros(n_vox)}),
            connectome_path=fake_connectome,
            output_dir=tmp_path,
        )
        z_map = tmp_path / "target-Z_lens-functional_networkmap.nii.gz"
        a_map = tmp_path / "target-A_lens-functional_networkmap.nii.gz"
        assert z_map.exists() and a_map.exists()
        assert np.all(np.isnan(np.asarray(nib.load(z_map).dataobj)))
        assert np.any(np.isfinite(np.asarray(nib.load(a_map).dataobj)))

    def test_each_target_is_correlated_independently(self, fake_connectome, tmp_path):
        """Stage 1 must equal a naive per-frame, per-target correlation loop.

        Checked for EVERY subject across both batch files, so the oracle also
        pins the cross-batch stacking order numerically (subject 3 is the
        first subject of batch1.h5), not just via the subject_keys strings.
        """
        rng = np.random.default_rng(11)
        n_vox = len(VOXEL_COORDS)
        a, b = rng.standard_normal(n_vox), rng.standard_normal(n_vox)
        refset = _make_refset("uni", {"A": a, "B": b})
        prod = build_functional_product(
            refset, connectome_path=fake_connectome, output_dir=tmp_path
        )

        bolds = []
        for batch in ("batch0.h5", "batch1.h5"):
            with h5py.File(fake_connectome / batch, "r") as hf:
                bolds.extend(hf["timeseries"][:])  # each (T, n_vox)
        assert len(bolds) == N_FAKE_SUBJECTS
        for s, bold in enumerate(bolds):
            expected = np.empty((bold.shape[0], 2))
            for t in range(bold.shape[0]):
                for j, m in enumerate((a, b)):
                    expected[t, j] = np.corrcoef(bold[t], m)[0, 1]
            np.testing.assert_allclose(prod.timeseries[s], expected, rtol=1e-4, atol=1e-6)

    def test_more_targets_than_painted_parcels_is_legal(self, fake_connectome, tmp_path):
        """A painted (parcel-constant) set with more targets than parcels.

        Under the joint fit this design was guaranteed rank-deficient (three
        columns spanning a two-dimensional painted space) and was rejected up
        front. Univariate stage 1 has no design matrix, so the same set must
        now build, and each target must still equal the naive per-frame
        correlation oracle -- painted maps take the exact same path as
        voxel-native ones (the old parcel fast path is gone).
        """
        parcel_of_voxel = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        painted = {
            "P1": np.where(parcel_of_voxel == 0, 1.0, 2.0),
            "P2": np.where(parcel_of_voxel == 0, 3.0, 1.0),
            "P3": np.where(parcel_of_voxel == 0, 2.0, 5.0),
        }
        refset = _make_refset("painted", painted)
        prod = build_functional_product(
            refset, connectome_path=fake_connectome, output_dir=tmp_path
        )
        assert prod.timeseries.shape == (N_FAKE_SUBJECTS, T_FAKE, 3)
        assert np.isfinite(prod.timeseries).all()

        with h5py.File(fake_connectome / "batch0.h5", "r") as hf:
            bold = hf["timeseries"][0]
        for j, values in enumerate(painted.values()):
            for t in range(bold.shape[0]):
                expected = np.corrcoef(bold[t], values)[0, 1]
                np.testing.assert_allclose(prod.timeseries[0, t, j], expected, rtol=1e-4, atol=1e-6)

    def test_adding_a_target_cannot_change_another_targets_timeseries(
        self, fake_connectome, tmp_path
    ):
        """The defining property of a univariate model.

        Under the previous joint fit every coefficient was conditional on the
        rest of the design, so adding a collinear target changed its
        neighbours' values. Independence is the whole point of the switch, so
        it is asserted directly -- with a deliberately near-duplicate second
        map, the case the joint fit handled worst.
        """
        rng = np.random.default_rng(12)
        a = rng.standard_normal(len(VOXEL_COORDS))
        near_duplicate = a + 0.01 * rng.standard_normal(len(VOXEL_COORDS))

        alone = build_functional_product(
            _make_refset("one", {"A": a}),
            connectome_path=fake_connectome,
            output_dir=tmp_path / "a",
        )
        with_b = build_functional_product(
            _make_refset("two", {"A": a, "B": near_duplicate}),
            connectome_path=fake_connectome,
            output_dir=tmp_path / "b",
        )
        np.testing.assert_array_equal(alone.timeseries[:, :, 0], with_b.timeseries[:, :, 0])

    def test_values_are_bounded_correlations(self, fake_connectome, small_refset, tmp_path):
        prod = build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=tmp_path
        )
        assert np.all(np.abs(prod.timeseries) <= 1.0 + 1e-6)

    def test_constant_target_raises(self, fake_connectome, tmp_path, monkeypatch):
        """A map with no spatial variation has an undefined correlation.

        The error must be actionable and cheap: it names the set and the
        offending target BY NAME (a CLI user cannot act on a bare column
        index), and it fires up front, before a single connectome batch is
        read -- an hour into a GSP1000 pass is too late to learn a map was
        flat.
        """
        import lacuna.reference.products as products_mod

        def forbidden_read(path):
            raise AssertionError("constant-map check must run before any batch read")

        monkeypatch.setattr(products_mod, "read_batch_timeseries", forbidden_read)

        rng = np.random.default_rng(13)
        refset = _make_refset(
            "flat",
            {
                "GOODTGT": rng.standard_normal(len(VOXEL_COORDS)),
                "FLATTGT": np.full(len(VOXEL_COORDS), 2.0),
            },
        )
        with pytest.raises(ReferenceSetError, match="constant") as excinfo:
            build_functional_product(refset, connectome_path=fake_connectome, output_dir=tmp_path)
        message = str(excinfo.value)
        assert "flat" in message  # the set
        assert "FLATTGT" in message  # the offending target, by name
        assert "GOODTGT" not in message  # not the healthy one

    def test_no_collinearity_diagnostics_in_metadata(self, fake_connectome, small_refset, tmp_path):
        """VIF/condition number described a joint fit that no longer exists."""
        prod = build_functional_product(
            small_refset, connectome_path=fake_connectome, output_dir=tmp_path
        )
        for gone in ("vif", "max_vif", "condition_number"):
            assert gone not in prod.metadata
        assert prod.metadata["method"] == "stage1_univariate_spatial_correlation"

    def test_correlated_targets_are_reported(self, fake_connectome, tmp_path, caplog):
        """Interpretive only: correlated maps yield correlated fingerprints."""
        rng = np.random.default_rng(14)
        a = rng.standard_normal(len(VOXEL_COORDS))
        refset = _make_refset(
            "corr", {"A": a, "B": a + 0.01 * rng.standard_normal(len(VOXEL_COORDS))}
        )
        with caplog.at_level(logging.INFO, logger="lacuna.reference.products"):
            build_functional_product(refset, connectome_path=fake_connectome, output_dir=tmp_path)
        assert "target pair(s) with |r| >=" in caplog.text
        assert "A vs B" in caplog.text

    def test_uncorrelated_targets_are_not_reported(self, fake_connectome, tmp_path, caplog):
        """The pair report must stay silent below its threshold."""
        rng = np.random.default_rng(15)
        n_vox = len(VOXEL_COORDS)
        a = rng.standard_normal(n_vox)
        b = rng.standard_normal(n_vox)
        # Orthogonalize b to a after centering, so their Pearson r is exactly
        # 0 by construction -- with only 8 voxels a random pair can approach
        # the 0.7 report threshold by chance.
        a_c = a - a.mean()
        b_c = b - b.mean()
        b_orth = b_c - (b_c @ a_c) / (a_c @ a_c) * a_c + b.mean()
        refset = _make_refset("indep", {"A": a, "B": b_orth})
        with caplog.at_level(logging.INFO, logger="lacuna.reference.products"):
            build_functional_product(refset, connectome_path=fake_connectome, output_dir=tmp_path)
        assert "target pair(s) with |r| >=" not in caplog.text

    def test_subject_keys_match_shared_helper(self, fake_connectome, small_refset, tmp_path):
        build_functional_product(small_refset, connectome_path=fake_connectome, output_dir=tmp_path)
        prod = load_functional_product(tmp_path)
        assert list(iter_connectome_subject_keys(fake_connectome)) == prod.subject_keys

    def test_subject_key_helper_format(self, tmp_path):
        assert subject_key(tmp_path / "batch3.h5", 7) == "batch3.h5::7"


class TestStructuralProduct:
    def test_endpoint_values_shape(self, small_refset, tiny_tck, tmp_path):
        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path)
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
        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path)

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
        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path)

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
        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path)
        with pytest.raises(ReferenceSetError, match="endpoint_combine"):
            prod.combined_values("median")

    @staticmethod
    def _voxel_center_tck(path, endpoint_voxels):
        """A tck whose streamline endpoints land exactly at given voxel centers.

        *endpoint_voxels* is a list of ``(start_voxel, end_voxel)`` pairs on
        the MASK_AFFINE = diag(2, 2, 2, 1) grid, so the raw values sampled at
        the endpoints are exactly the map values of those voxels.
        """
        streams = []
        for start_vox, end_vox in endpoint_voxels:
            start = np.asarray(start_vox, dtype=np.float64) * 2.0
            end = np.asarray(end_vox, dtype=np.float64) * 2.0
            streams.append(np.linspace(start, end, num=3).astype(np.float32))
        nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(path))
        return path

    @pytest.fixture
    def in_support_tck(self, tmp_path):
        """12 streamlines whose endpoints all lie on the 8 in-support voxels."""
        rng = np.random.default_rng(5)
        pairs = []
        for _ in range(12):
            start = VOXEL_COORDS[rng.integers(0, len(VOXEL_COORDS))]
            end = VOXEL_COORDS[rng.integers(0, len(VOXEL_COORDS))]
            pairs.append((start, end))
        return self._voxel_center_tck(tmp_path / "support.tck", pairs)

    def test_product_rule_matches_hand_computed_weights(
        self, small_refset, in_support_tck, tmp_path
    ):
        """Koch-style rule: multiply the two RAW endpoint values, then z-score
        the per-streamline weights across the whole tractogram."""
        build_structural_product(small_refset, tractogram_path=in_support_tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path)

        values = prod.combined_values("product")
        assert values.shape == (12, len(prod.targets))
        for t_idx in range(len(prod.targets)):
            raw = prod.endpoint_values_raw[:, :, t_idx].astype(np.float64)
            w = raw[:, 0] * raw[:, 1]
            assert w.std() > 0  # fixture sanity: weights must vary
            expected = (w - w.mean()) / w.std()
            np.testing.assert_allclose(values[:, t_idx], expected, rtol=1e-5, atol=1e-6)

    def test_out_of_support_endpoint_floors_the_product_weight(self, tmp_path):
        """An endpoint outside a target's support is absent, not average.

        Its raw value is exactly 0, so the raw product weight is exactly 0 --
        the hard floor of the non-negative weight distribution -- and every
        such streamline gets the identical (minimal) z-scored weight. Under
        the old normalized-mean-only storage the out-of-support endpoint
        entered as the value 0 on the *z scale*, i.e. as if it sat at the
        set's mean.
        """
        rng = np.random.default_rng(23)
        n_vox = len(VOXEL_COORDS)
        # Support only on the x == 0 half: endpoints in the x == 1 half
        # sample raw 0 (background).
        half_support = np.concatenate([rng.uniform(1.0, 5.0, 4), np.zeros(4)])
        full_support = rng.uniform(1.0, 5.0, n_vox)
        refset = _make_refset("half", {"HALF": half_support, "FULL": full_support})

        in_half = VOXEL_COORDS[:4]  # x == 0: inside HALF's support
        out_half = VOXEL_COORDS[4:]  # x == 1: outside HALF's support
        pairs = [
            (in_half[0], in_half[1]),
            (in_half[2], in_half[3]),
            (in_half[1], in_half[2]),
            (in_half[0], out_half[0]),  # one endpoint out of support
            (out_half[1], in_half[3]),
            (out_half[2], out_half[3]),  # both endpoints out of support
        ]
        tck = self._voxel_center_tck(tmp_path / "mixed.tck", pairs)

        build_structural_product(refset, tractogram_path=tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path)

        t_idx = prod.targets.index("HALF")
        raw = prod.endpoint_values_raw[:, :, t_idx].astype(np.float64)
        out_of_support = (raw == 0).any(axis=1)
        np.testing.assert_array_equal(out_of_support, [False, False, False, True, True, True])

        values = prod.combined_values("product")[:, t_idx]
        floored = values[out_of_support]
        # All out-of-support streamlines share one weight: the z-score of the
        # raw floor 0, which is the distribution's minimum (weights are
        # products of non-negative densities).
        assert len(set(np.round(floored, 6))) == 1
        w = raw[:, 0] * raw[:, 1]
        np.testing.assert_allclose(floored, (0.0 - w.mean()) / w.std(), rtol=1e-5)
        assert floored.max() <= values[~out_of_support].min()

    def test_share_recoverable_from_product_stats(self, small_refset, in_support_tck, tmp_path):
        """The disconnected-weight share (Koch 'Percent'-style fraction of the
        tractogram's total weight) must follow exactly from the per-streamline
        mean and the whole-tractogram weight stats:
        ``share = n_disc * (mean_z * sd + mean) / sum`` -- the identity the
        structural lens uses to report ``share`` without re-touching raw rows."""
        build_structural_product(small_refset, tractogram_path=in_support_tck, output_dir=tmp_path)
        prod = load_structural_product(tmp_path)

        stats = prod.product_weight_stats()
        assert set(stats) == {"sum", "mean", "sd"}
        for key in stats:
            assert set(stats[key]) == set(prod.targets)

        ids = np.array([0, 3, 4, 9])  # an arbitrary "disconnected" subset
        zw = prod.combined_values("product")
        for t_idx, target in enumerate(prod.targets):
            raw = prod.endpoint_values_raw[:, :, t_idx].astype(np.float64)
            w = raw[:, 0] * raw[:, 1]
            extensive_direct = w[ids].sum() / w.sum()

            intensive = float(zw[ids, t_idx].mean())
            reconstructed = (
                len(ids)
                * (intensive * stats["sd"][target] + stats["mean"][target])
                / stats["sum"][target]
            )
            np.testing.assert_allclose(reconstructed, extensive_direct, rtol=1e-5)

    def test_normalized_set_stores_pre_normalization_values(self, tmp_path, tiny_tck):
        """The set on disk is z-scored; the product must store what the maps
        held BEFORE that transform, plus the parameters to undo/redo it."""
        from lacuna.reference.store import build_reference_set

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
        build_structural_product(refset, tractogram_path=tiny_tck, output_dir=out)
        prod = load_structural_product(out)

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
        from lacuna.reference.store import build_reference_set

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
        build_structural_product(refset, tractogram_path=tiny_tck, output_dir=out)
        prod = load_structural_product(out)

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

    def test_structural_networkmap_weights_and_command(
        self, small_refset, tiny_tck, tmp_path, monkeypatch
    ):
        """tckmap is invoked once per target with -tck_weights_in, and the
        weights file holds that target's z-scored product weights in
        streamline order."""
        from lacuna.utils import mrtrix as mrtrix_mod

        captured = []

        def fake_run(cmd, **kwargs):
            weights_path = cmd[cmd.index("-tck_weights_in") + 1]
            captured.append({"cmd": list(cmd), "weights": np.loadtxt(weights_path, ndmin=1)})

        monkeypatch.setattr(mrtrix_mod, "check_mrtrix_available", lambda: True)
        monkeypatch.setattr(mrtrix_mod, "run_mrtrix_command", fake_run)

        prod = build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)

        assert len(captured) == len(small_refset.targets)
        expected = prod.combined_values("product")
        for j, (target, call) in enumerate(zip(small_refset.targets, captured, strict=True)):
            assert call["cmd"][0] == "tckmap"
            assert str(tiny_tck) in call["cmd"]
            out = tmp_path / f"target-{target}_lens-structural_networkmap.nii.gz"
            assert str(out) in call["cmd"]
            np.testing.assert_allclose(call["weights"], expected[:, j], rtol=1e-5, atol=1e-6)

    @pytest.mark.requires_mrtrix
    def test_structural_networkmaps_written(self, small_refset, in_support_tck, tmp_path):
        """With MRtrix present, one weighted track-density map per target is
        written on the set's grid."""
        build_structural_product(small_refset, tractogram_path=in_support_tck, output_dir=tmp_path)
        for target in small_refset.targets:
            path = tmp_path / f"target-{target}_lens-structural_networkmap.nii.gz"
            assert path.exists()
            img = nib.load(path)
            assert img.shape == MASK_SHAPE
            np.testing.assert_allclose(img.affine, MASK_AFFINE, atol=1e-4)
            assert np.any(img.get_fdata() != 0)

    def test_networkmaps_skipped_without_mrtrix(
        self, small_refset, tiny_tck, tmp_path, monkeypatch, caplog
    ):
        """No MRtrix must not break the build: the product is still written
        and the skip is loud."""
        import logging

        from lacuna.utils import mrtrix as mrtrix_mod
        from lacuna.utils.mrtrix import MRtrixError

        def unavailable():
            raise MRtrixError("tckmap not found")

        monkeypatch.setattr(mrtrix_mod, "check_mrtrix_available", unavailable)

        with caplog.at_level(logging.WARNING, logger="lacuna.reference.products"):
            build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)
        assert "network map" in caplog.text.lower()
        prod = load_structural_product(tmp_path)
        assert prod.endpoint_values_raw.shape[0] == N_FAKE_STREAMLINES

    def test_set_without_recorded_normalization_params_is_rejected(
        self, small_refset, tiny_tck, tmp_path
    ):
        """No silent fallback: a set that says it was z-scored but cannot say
        with what has no recoverable raw values."""
        small_refset.metadata["normalize"] = "common-support"
        with pytest.raises(ReferenceSetError, match="normalization parameters"):
            build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)

    def test_old_schema_product_is_rejected_with_an_actionable_error(
        self, small_refset, tiny_tck, tmp_path
    ):
        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)
        path = tmp_path / "structural_endpoints.h5"
        with h5py.File(path, "r+") as hf:
            hf.attrs["schema_version"] = 1
        with pytest.raises(ReferenceSetError, match="--overwrite"):
            load_structural_product(tmp_path)

    def test_empty_tractogram(self, small_refset, tmp_path):
        empty_path = tmp_path / "empty.tck"
        nib.streamlines.save(Tractogram([], affine_to_rasmm=np.eye(4)), str(empty_path))
        build_structural_product(
            small_refset, tractogram_path=empty_path, output_dir=tmp_path / "out"
        )
        prod = load_structural_product(tmp_path / "out")
        assert prod.endpoint_values_raw.shape == (0, 2, len(small_refset.targets))
        assert prod.combined_values("mean").shape == (0, len(small_refset.targets))

    def test_overwrite_protection(self, small_refset, tiny_tck, tmp_path):
        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)
        with pytest.raises(FileExistsError):
            build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)
        build_structural_product(
            small_refset, tractogram_path=tiny_tck, output_dir=tmp_path, overwrite=True
        )


class TestProgressReporting:
    """Both prepare-time passes are long enough that they must report
    progress; the bars themselves are TTY-gated (see
    tests/unit/test_progress_reporting.py), so the wiring is asserted by
    spying on the shared helper."""

    def _spy(self, monkeypatch):
        import lacuna.reference.products as products_mod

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
        build_functional_product(small_refset, connectome_path=fake_connectome, output_dir=tmp_path)
        batch_bars = [k for k in seen if k["unit"] == "batch"]
        assert batch_bars, seen
        assert batch_bars[0]["total"] == len(list_connectome_batch_files(fake_connectome))
        assert small_refset.name in batch_bars[0]["desc"]

    def test_structural_build_reports_over_targets(
        self, small_refset, tiny_tck, tmp_path, monkeypatch
    ):
        seen = self._spy(monkeypatch)
        build_structural_product(small_refset, tractogram_path=tiny_tck, output_dir=tmp_path)
        target_bars = [k for k in seen if k["unit"] == "target"]
        assert target_bars, seen
        assert target_bars[0]["total"] == len(small_refset.targets)
        assert small_refset.name in target_bars[0]["desc"]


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

    @pytest.mark.parametrize(
        "declared",
        [
            N_FAKE_STREAMLINES + 1,  # off-by-one overcount
            N_FAKE_STREAMLINES * 3,  # gross overcount
            N_FAKE_STREAMLINES - 1,  # off-by-one undercount (grow by 1)
        ],
    )
    def test_header_overcount_and_undercount_are_corrected(self, tiny_tck, monkeypatch, declared):
        """Both lying directions: the overcount path trims the preallocated
        block, the undercount path grows it -- either way the result must be
        byte-identical to the eager read."""
        import nibabel as nib_mod

        real_load = nib_mod.streamlines.load

        def lying_load(path, **kwargs):
            tractogram = real_load(path, **kwargs)
            tractogram.header["count"] = declared
            return tractogram

        monkeypatch.setattr(nib_mod.streamlines, "load", lying_load)
        starts, ends, n = _stream_endpoints(tiny_tck)
        e_starts, e_ends, e_n = self._eager(tiny_tck)
        assert n == e_n == N_FAKE_STREAMLINES
        assert starts.shape == ends.shape == (N_FAKE_STREAMLINES, 3)
        np.testing.assert_array_equal(starts, e_starts)
        np.testing.assert_array_equal(ends, e_ends)


class TestStoredDensityCombineRule:
    def test_mean_rule_is_refused_when_densities_were_stored(self):
        """'mean' re-normalizes endpoints; a stored-density set records the
        identity for that transform, so the rule would return raw averages
        under a normalized name."""
        prod = StructuralProduct(
            set_name="s",
            targets=["A"],
            endpoint_values_raw=np.ones((4, 2, 1), dtype=np.float32),
            normalization_mean=np.zeros(1),
            normalization_sd=np.ones(1),
            endpoints_start=np.zeros((4, 3), dtype=int),
            endpoints_end=np.zeros((4, 3), dtype=int),
            metadata={"density_source": "stored"},
        )
        assert prod.combined_values("product").shape == (4, 1)
        with pytest.raises(ReferenceSetError, match="stored density"):
            prod.combined_values("mean")

    def test_mean_rule_still_works_for_affine_sets(self):
        """The ntf case: densities come from inverting a recorded transform."""
        prod = StructuralProduct(
            set_name="s",
            targets=["A"],
            endpoint_values_raw=np.ones((4, 2, 1), dtype=np.float32),
            normalization_mean=np.zeros(1),
            normalization_sd=np.ones(1),
            endpoints_start=np.zeros((4, 3), dtype=int),
            endpoints_end=np.zeros((4, 3), dtype=int),
            metadata={"density_source": "affine_inverse"},
        )
        assert prod.combined_values("mean").shape == (4, 1)


class TestStructuralNetworkMapWeights:
    """tckmap must accumulate RAW products, never the z-scored weights.

    Raw endpoint products are right-skewed, so z-scoring puts most streamlines
    below zero and tckmap then sums signed contributions along each path: a
    busy voxel can cancel to ~0 and read like one no streamline touches. The
    map also has to match ``share``, which integrates the raw total.
    """

    def test_weights_written_for_tckmap_are_raw_not_zscored(self, tmp_path, monkeypatch):
        import nibabel as nib
        import numpy as np
        from nibabel.streamlines import Tractogram

        import lacuna.utils.mrtrix as mrtrix_mod
        from lacuna.reference.products import build_structural_product

        # Endpoints exactly at in-support voxel centres, so the products are
        # real and varied rather than all zero.
        rng = np.random.default_rng(51)
        refset = _make_refset("tdi", {"A": rng.uniform(1.0, 5.0, len(VOXEL_COORDS))})
        refset.metadata.update(
            {"normalize": "zscore", "normalize_params": {"A": {"mean": 2.0, "sd": 0.7}}}
        )
        streams = []
        for start_vox, end_vox in [
            ((0, 0, 0), (1, 1, 1)),
            ((0, 0, 1), (1, 1, 0)),
            ((0, 1, 0), (1, 0, 1)),
            ((0, 1, 1), (1, 0, 0)),
        ]:
            start = np.asarray(start_vox, dtype=np.float64) * 2.0
            end = np.asarray(end_vox, dtype=np.float64) * 2.0
            streams.append(np.linspace(start, end, num=3).astype(np.float32))
        tck = tmp_path / "tdi.tck"
        nib.streamlines.save(Tractogram(streams, affine_to_rasmm=np.eye(4)), str(tck))

        seen: list[np.ndarray] = []

        def fake_tdi(tractogram_path, template, weights_path, output_path, force=False):
            seen.append(np.loadtxt(weights_path, ndmin=1))
            nib.save(
                nib.Nifti1Image(np.zeros(MASK_SHAPE, dtype=np.float32), MASK_AFFINE),
                str(output_path),
            )

        monkeypatch.setattr(mrtrix_mod, "check_mrtrix_available", lambda: None)
        monkeypatch.setattr(mrtrix_mod, "compute_weighted_tdi_map", fake_tdi)

        prod = build_structural_product(refset, tractogram_path=tck, output_dir=tmp_path)
        assert seen, "tckmap was never called"
        written = seen[0]

        raw = prod.endpoint_values_raw
        expected = raw[:, 0, 0].astype(float) * raw[:, 1, 0].astype(float)
        assert expected.max() > 0, "fixture degenerate: no streamline lands in support"
        np.testing.assert_allclose(written, expected, rtol=1e-6)
        assert (written >= 0).all(), "a track-density weight must never be negative"

        # And decisively NOT the z-scored weights the per-streamline scalar
        # reports -- those go below zero, which is what made the old map cancel.
        zscored = prod.combined_values("product")[:, 0]
        assert (zscored < 0).any(), "fixture degenerate: z-scoring produced no negatives"
        assert not np.allclose(written, zscored)


class TestStreamlineHemispheres:
    """A streamline has TWO endpoints, so it needs three categories.

    16.8% of the dTOR tractogram is interhemispheric: too many to drop (they
    are the commissural system) and impossible to count on both sides without
    the shares summing past the whole.
    """

    @staticmethod
    def _product(tmp_path, starts, ends):
        import numpy as np

        from lacuna.reference.products import StructuralProduct

        return StructuralProduct(
            set_name="s",
            targets=["A"],
            endpoint_values_raw=np.ones((len(starts), 2, 1), dtype=np.float32),
            normalization_mean=np.zeros(1),
            normalization_sd=np.ones(1),
            endpoints_start=np.asarray(starts, dtype=np.int64),
            endpoints_end=np.asarray(ends, dtype=np.int64),
            metadata={},
        )

    def test_three_categories_partition_the_tractogram(self, tmp_path):
        import numpy as np

        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        affine[0, 3] = -3.0  # world x over four planes: -3, -1, +1, +3
        prod = self._product(
            tmp_path,
            starts=[(0, 0, 0), (2, 0, 0), (0, 0, 0), (3, 0, 0)],
            ends=[(1, 0, 0), (3, 0, 0), (2, 0, 0), (0, 0, 0)],
        )
        hemis = prod.streamline_hemispheres(affine)
        assert list(hemis["left"]) == [True, False, False, False]
        assert list(hemis["right"]) == [False, True, False, False]
        assert list(hemis["inter"]) == [False, False, True, True]
        # Exactly one category per streamline: nothing dropped, nothing double
        # counted -- which is the whole reason there are three and not two.
        stacked = np.vstack([hemis["left"], hemis["right"], hemis["inter"]])
        assert (stacked.sum(axis=0) == 1).all()

    def test_a_midline_endpoint_counts_as_interhemispheric(self, tmp_path):
        import numpy as np

        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        affine[0, 3] = -2.0  # world x: -2, 0, +2, +4 -- index 1 is the midline
        prod = self._product(tmp_path, starts=[(1, 0, 0)], ends=[(0, 0, 0)])
        hemis = prod.streamline_hemispheres(affine)
        # Assigned, not silently dropped into a hemisphere it only half meets.
        assert hemis["inter"][0]
        assert not hemis["left"][0] and not hemis["right"][0]
