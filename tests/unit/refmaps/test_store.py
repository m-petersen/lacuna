"""Tests for lacuna.refmaps.store: build, save, and load reference-map sets.

NOTE: This is a port of tests/unit/atlas/test_store.py from branch
010-nt-mapping with the global renames (atlas -> refmaps, VoxelAtlas ->
ReferenceMapSet, build_nt_atlas -> build_reference_set, save_atlas/load_atlas
-> save_set/load_set) PLUS a deliberate deviation: the port source persisted
sets via the `lacuna.assets.envelope` AssetEnvelope subsystem, which exists
only on branch 010-nt-mapping and was never merged to main, so it is absent
here. Per coordinator decision, save_set/load_set instead write/read a
refmaps-scoped `provenance.json` sidecar (schema_version, name, domain,
space, resolution, targets, zscore, source, lacuna_version). The envelope-
specific assertions below are retargeted to that schema; the behaviors under
test (round-trip fidelity, target order, zscore flag, missing-file error)
are preserved.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from lacuna import __version__
from lacuna.data.ntatlas import all_map_ids, load_collection
from lacuna.refmaps.errors import RefmapError
from lacuna.refmaps.store import (
    PROVENANCE_FILENAME,
    SCHEMA_VERSION,
    _zscore_excluding_zeros,
    build_reference_set,
    load_set,
    save_set,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_map(
    src: Path,
    map_id: str,
    shape: tuple[int, int, int] = (10, 12, 10),
    add_zeros: bool = False,
) -> Path:
    """Write a synthetic PET NIfTI matching the expected fetch_ntatlas filename."""
    affine = np.eye(4) * 2
    affine[3, 3] = 1
    rng = np.random.default_rng(hash(map_id) % 2**32)
    data = rng.random(shape).astype(np.float32) + 0.1
    if add_zeros:
        data[:, :, : shape[2] // 4] = 0.0
    out = src / f"{map_id}_space-MNI152NLin6Asym_desc-proc.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), str(out))
    return out


def _populate_full_collection(src: Path) -> list[str]:
    """Write a synthetic NIfTI for every map in the bundled collection."""
    src.mkdir(parents=True, exist_ok=True)
    ids = all_map_ids()
    for mid in ids:
        _write_map(src, mid)
    return ids


# ---------------------------------------------------------------------------
# _zscore_excluding_zeros
# ---------------------------------------------------------------------------


class TestZscoreExcludingZeros:
    def test_zero_voxels_stay_zero(self):
        data = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        result = _zscore_excluding_zeros(data)
        assert result[0] == 0.0

    def test_nonzero_voxels_are_zscored(self):
        data = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        result = _zscore_excluding_zeros(data)
        nonzero = data[data != 0]
        expected = (nonzero - nonzero.mean()) / nonzero.std()
        np.testing.assert_allclose(result[1:], expected, rtol=1e-5)

    def test_constant_nonzero_returns_zeros(self):
        data = np.array([0.0, 3.0, 3.0, 3.0])
        result = _zscore_excluding_zeros(data)
        np.testing.assert_array_equal(result, np.zeros(4))

    def test_all_zeros_returns_zeros(self):
        data = np.zeros(5)
        result = _zscore_excluding_zeros(data)
        np.testing.assert_array_equal(result, np.zeros(5))


# ---------------------------------------------------------------------------
# build_reference_set
# ---------------------------------------------------------------------------


class TestBuildReferenceSet:
    def test_full_collection(self, tmp_path):
        ids = _populate_full_collection(tmp_path)
        refset = build_reference_set(tmp_path, name="nt", domain="neurotransmitter")
        assert len(refset.targets) == len(ids)
        # Every target appears exactly once
        assert len(set(refset.targets)) == len(refset.targets)

    def test_targets_match_collection(self, tmp_path):
        _populate_full_collection(tmp_path)
        refset = build_reference_set(tmp_path, name="nt", domain="neurotransmitter")
        # Must include some well-known representative targets
        for expected in ("D1", "DAT", "5HT1a", "MOR", "GABAa"):
            assert expected in refset.targets

    def test_output_is_zscored_by_default(self, tmp_path):
        _populate_full_collection(tmp_path)
        refset = build_reference_set(tmp_path, name="nt", domain="neurotransmitter")
        data = np.asarray(refset.get_map("D1").dataobj)
        nonzero = data[data != 0]
        np.testing.assert_allclose(nonzero.mean(), 0.0, atol=1e-4)
        np.testing.assert_allclose(nonzero.std(), 1.0, atol=1e-4)

    def test_zscore_false_preserves_raw_values(self, tmp_path):
        _populate_full_collection(tmp_path)
        refset = build_reference_set(tmp_path, name="nt", domain="neurotransmitter", zscore=False)
        data = np.asarray(refset.get_map("D1").dataobj)
        nonzero = data[data != 0]
        # raw synthetic data is rng.random() + 0.1, so not zero-mean/unit-std
        assert not np.isclose(nonzero.mean(), 0.0, atol=1e-4)

    def test_metadata_has_systems(self, tmp_path):
        _populate_full_collection(tmp_path)
        refset = build_reference_set(tmp_path, name="nt", domain="neurotransmitter")
        systems = refset.metadata["systems"]
        assert "Dopamine" in systems
        assert "D1" in systems["Dopamine"]
        assert "DAT" in systems["Dopamine"]

    def test_metadata_has_commit_pin(self, tmp_path):
        _populate_full_collection(tmp_path)
        refset = build_reference_set(tmp_path, name="nt", domain="neurotransmitter")
        coll = load_collection()
        assert refset.metadata["nispace_commit"] == coll["nispace_commit"]
        assert refset.metadata["collection"] == coll["collection_name"]

    def test_metadata_target_to_map_id(self, tmp_path):
        _populate_full_collection(tmp_path)
        refset = build_reference_set(tmp_path, name="nt", domain="neurotransmitter")
        mapping = refset.metadata["target_to_map_id"]
        assert mapping["D1"].startswith("target-D1_tracer-sch23390")

    def test_name_set(self, tmp_path):
        _populate_full_collection(tmp_path)
        refset = build_reference_set(tmp_path, name="nt", domain="neurotransmitter")
        assert refset.name == "nt"

    def test_correct_space_and_domain(self, tmp_path):
        _populate_full_collection(tmp_path)
        refset = build_reference_set(tmp_path, name="nt", domain="neurotransmitter")
        assert refset.space == "MNI152NLin6Asym"
        assert refset.domain == "neurotransmitter"

    def test_default_domain_is_custom(self, tmp_path):
        _populate_full_collection(tmp_path)
        refset = build_reference_set(tmp_path, name="nt")
        assert refset.domain == "custom"

    def test_partial_dir_skips_missing(self, tmp_path):
        # Only write the Dopamine system maps
        coll = load_collection()
        for mid in coll["systems"]["Dopamine"]:
            _write_map(tmp_path, mid)
        refset = build_reference_set(tmp_path, name="nt", domain="neurotransmitter")
        # Should have all 4 dopamine targets, no others
        assert set(refset.targets) == {"FDOPA", "D1", "D23", "DAT"}
        # Systems metadata only contains loaded systems
        assert refset.metadata["systems"] == {"Dopamine": ["FDOPA", "D1", "D23", "DAT"]}

    def test_empty_dir_raises(self, tmp_path):
        with pytest.raises(RefmapError, match="No PET maps found"):
            build_reference_set(tmp_path, name="nt")


# ---------------------------------------------------------------------------
# save_set / load_set roundtrip
# ---------------------------------------------------------------------------


class TestSaveLoadSet:
    @pytest.fixture
    def small_set_dir(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        coll = load_collection()
        for mid in coll["systems"]["Dopamine"]:
            _write_map(src, mid)
        return src

    def test_roundtrip_targets_match(self, small_set_dir, tmp_path):
        refset = build_reference_set(small_set_dir, name="nt", domain="neurotransmitter")
        cache = tmp_path / "cache"
        save_set(refset, cache)
        loaded = load_set(cache)
        assert loaded.targets == refset.targets

    def test_roundtrip_values_match(self, small_set_dir, tmp_path):
        refset = build_reference_set(small_set_dir, name="nt", domain="neurotransmitter")
        cache = tmp_path / "cache"
        save_set(refset, cache)
        loaded = load_set(cache)
        for target in refset.targets:
            orig = np.asarray(refset.get_map(target).dataobj)
            reloaded = np.asarray(loaded.get_map(target).dataobj)
            np.testing.assert_allclose(orig, reloaded, rtol=1e-5)

    def test_roundtrip_identity(self, small_set_dir, tmp_path):
        """name/space/resolution/domain survive the round trip."""
        refset = build_reference_set(small_set_dir, name="nt", domain="neurotransmitter")
        cache = tmp_path / "cache"
        save_set(refset, cache)
        loaded = load_set(cache)
        assert loaded.name == refset.name
        assert loaded.space == refset.space
        assert loaded.resolution == refset.resolution
        assert loaded.domain == refset.domain

    def test_roundtrip_zscore_flag(self, small_set_dir, tmp_path):
        refset = build_reference_set(
            small_set_dir, name="nt", domain="neurotransmitter", zscore=False
        )
        cache = tmp_path / "cache"
        save_set(refset, cache)
        provenance = json.loads((cache / PROVENANCE_FILENAME).read_text())
        assert provenance["zscore"] is False

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(RefmapError):
            load_set(tmp_path / "nonexistent")


# ---------------------------------------------------------------------------
# save_set writes the provenance.json sidecar
# ---------------------------------------------------------------------------


def _toy_set():
    """A tiny in-memory set for provenance-write tests."""
    affine = np.eye(4)
    maps = {
        "A": nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), affine),
        "B": nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.float32), affine),
    }
    from lacuna.refmaps.types import ReferenceMapSet

    return ReferenceMapSet(
        name="toy",
        maps=maps,
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="neurotransmitter",
        metadata={"systems": {"toy": ["A", "B"]}},
    )


def test_save_set_writes_provenance(tmp_path):
    refset = _toy_set()
    save_set(refset, tmp_path)
    assert (tmp_path / PROVENANCE_FILENAME).exists()
    provenance = json.loads((tmp_path / PROVENANCE_FILENAME).read_text())
    assert provenance["schema_version"] == SCHEMA_VERSION
    assert provenance["name"] == "toy"
    assert provenance["targets"] == ["A", "B"]
    assert provenance["space"] == "MNI152NLin6Asym"
    assert provenance["lacuna_version"] == __version__


def test_load_set_reads_provenance(tmp_path):
    refset = _toy_set()
    save_set(refset, tmp_path)
    loaded = load_set(tmp_path)
    assert sorted(loaded.targets) == ["A", "B"]
    assert loaded.space == "MNI152NLin6Asym"
    assert loaded.name == "toy"


def test_load_set_missing_provenance_raises(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    with pytest.raises(RefmapError, match=str(tmp_path)):
        load_set(tmp_path)


def test_load_set_unsupported_schema_version_raises(tmp_path):
    refset = _toy_set()
    save_set(refset, tmp_path)
    provenance = json.loads((tmp_path / PROVENANCE_FILENAME).read_text())
    provenance["schema_version"] = 999
    (tmp_path / PROVENANCE_FILENAME).write_text(json.dumps(provenance))
    with pytest.raises(RefmapError, match="schema_version"):
        load_set(tmp_path)


def test_load_set_missing_map_file_raises(tmp_path):
    refset = _toy_set()
    save_set(refset, tmp_path)
    (tmp_path / "A.nii.gz").unlink()
    with pytest.raises(RefmapError, match="A"):
        load_set(tmp_path)


# ---------------------------------------------------------------------------
# save_set filename-sanitization safety (Task 0 review follow-ups)
# ---------------------------------------------------------------------------


def test_sanitization_collision_raises(tmp_path):
    """Two targets sanitizing to the same filename must raise, naming both."""
    affine = np.eye(4)
    maps = {
        "A/B": nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), affine),
        "A_B": nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.float32), affine),
    }
    from lacuna.refmaps.types import ReferenceMapSet

    refset = ReferenceMapSet(
        name="collide",
        maps=maps,
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="custom",
    )
    with pytest.raises(RefmapError, match="A/B") as excinfo:
        save_set(refset, tmp_path)
    assert "A_B" in str(excinfo.value)


def test_files_map_roundtrip_restores_original_name(tmp_path):
    """A target name containing '/' round-trips to its ORIGINAL name."""
    affine = np.eye(4)
    maps = {
        "weird/name": nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), affine),
    }
    from lacuna.refmaps.types import ReferenceMapSet

    refset = ReferenceMapSet(
        name="weird",
        maps=maps,
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="custom",
    )
    save_set(refset, tmp_path)
    provenance = json.loads((tmp_path / PROVENANCE_FILENAME).read_text())
    assert "files" in provenance
    assert provenance["files"]["weird/name"] == "weird_name.nii.gz"

    loaded = load_set(tmp_path)
    assert loaded.targets == ["weird/name"]
    orig = np.asarray(refset.get_map("weird/name").dataobj)
    reloaded = np.asarray(loaded.get_map("weird/name").dataobj)
    np.testing.assert_allclose(orig, reloaded)
