"""Tests for lacuna.reference.store: build, save, and load reference-map sets.

NOTE: This is a port of tests/unit/atlas/test_store.py from branch
010-nt-mapping with the global renames (atlas -> reference, VoxelAtlas ->
ReferenceMapSet, build_nt_atlas -> build_reference_set, save_atlas/load_atlas
-> save_set/load_set) PLUS a deliberate deviation: the port source persisted
sets via the `lacuna.assets.envelope` AssetEnvelope subsystem, which exists
only on branch 010-nt-mapping and was never merged to main, so it is absent
here. Per coordinator decision, save_set/load_set instead write/read a
reference-set-scoped `provenance.json` sidecar (schema_version, name, domain,
space, resolution, targets, normalize, source, lacuna_version). The
envelope-specific assertions below are retargeted to that schema; the
behaviors under test (round-trip fidelity, target order, normalization
domain, missing-file error) are preserved.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from lacuna import __version__
from lacuna.data.ntatlas import all_map_ids, load_collection
from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.normalization import _zscore_excluding_zeros
from lacuna.reference.store import (
    LEGACY_NORMALIZE,
    PROVENANCE_FILENAME,
    SCHEMA_VERSION,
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
        result, _mean, _sd = _zscore_excluding_zeros(data)
        assert result[0] == 0.0

    def test_nonzero_voxels_are_zscored(self):
        data = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        result, _mean, _sd = _zscore_excluding_zeros(data)
        nonzero = data[data != 0]
        expected = (nonzero - nonzero.mean()) / nonzero.std()
        np.testing.assert_allclose(result[1:], expected, rtol=1e-5)

    def test_constant_nonzero_returns_zeros(self):
        data = np.array([0.0, 3.0, 3.0, 3.0])
        result, _mean, _sd = _zscore_excluding_zeros(data)
        np.testing.assert_array_equal(result, np.zeros(4))

    def test_all_zeros_returns_zeros(self):
        data = np.zeros(5)
        result, _mean, _sd = _zscore_excluding_zeros(data)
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

    def test_normalize_none_preserves_raw_values(self, tmp_path):
        _populate_full_collection(tmp_path)
        refset = build_reference_set(
            tmp_path, name="nt", domain="neurotransmitter", normalize="none"
        )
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
        with pytest.raises(ReferenceSetError, match="No PET maps found"):
            build_reference_set(tmp_path, name="nt")


# ---------------------------------------------------------------------------
# build_reference_set: generic "directory of NIfTIs" ingestion
# (design spec source #2 -- filename -> target name, not just the bundled
# NT collection's map_id convention).
# ---------------------------------------------------------------------------


def _write_plain_map(
    src: Path,
    filename: str,
    shape: tuple[int, int, int] = (6, 6, 6),
    affine: np.ndarray | None = None,
) -> Path:
    """Write a synthetic NIfTI with an arbitrary filename (no NT convention)."""
    if affine is None:
        affine = np.eye(4) * 2
        affine[3, 3] = 1
    rng = np.random.default_rng(hash(filename) % 2**32)
    data = rng.random(shape).astype(np.float32) + 0.1
    out = src / filename
    nib.save(nib.Nifti1Image(data, affine), str(out))
    return out


class TestGenericDirectoryIngestion:
    def test_plain_filenames_become_targets_with_explicit_space(self, tmp_path):
        _write_plain_map(tmp_path, "dopamine.nii.gz")
        _write_plain_map(tmp_path, "serotonin.nii.gz")

        refset = build_reference_set(tmp_path, name="custom", space="MNI152NLin6Asym")

        assert set(refset.targets) == {"dopamine", "serotonin"}
        assert refset.space == "MNI152NLin6Asym"

    def test_plain_filenames_without_space_raises_mentioning_flag(self, tmp_path):
        _write_plain_map(tmp_path, "dopamine.nii.gz")
        _write_plain_map(tmp_path, "serotonin.nii.gz")

        with pytest.raises(ReferenceSetError, match="--space"):
            build_reference_set(tmp_path, name="custom")

    def test_space_entity_in_filenames_detected_automatically(self, tmp_path):
        _write_plain_map(tmp_path, "dopamine_space-MNI152NLin2009cAsym.nii.gz")
        _write_plain_map(tmp_path, "serotonin_space-MNI152NLin2009cAsym.nii.gz")

        refset = build_reference_set(tmp_path, name="custom")

        assert refset.space == "MNI152NLin2009cAsym"
        assert set(refset.targets) == {
            "dopamine_space-MNI152NLin2009cAsym",
            "serotonin_space-MNI152NLin2009cAsym",
        }

    def test_word_containing_space_substring_is_not_a_false_positive_entity(self, tmp_path):
        """'aerospace-2.nii.gz' must NOT be treated as carrying a 'space-2' entity.

        The 'space-<X>' entity match requires a preceding '_' or start of
        string; a bare substring match inside an unrelated word (here,
        'aero' + 'space-2') must not bypass the --space requirement.
        """
        _write_plain_map(tmp_path, "aerospace-2.nii.gz")
        _write_plain_map(tmp_path, "serotonin.nii.gz")

        with pytest.raises(ReferenceSetError, match="--space"):
            build_reference_set(tmp_path, name="custom")

        refset = build_reference_set(tmp_path, name="custom", space="MNI152NLin6Asym")
        assert set(refset.targets) == {"aerospace-2", "serotonin"}

    def test_inconsistent_space_entities_raise(self, tmp_path):
        _write_plain_map(tmp_path, "dopamine_space-MNI152NLin6Asym.nii.gz")
        _write_plain_map(tmp_path, "serotonin_space-MNI152NLin2009cAsym.nii.gz")

        with pytest.raises(ReferenceSetError, match="Inconsistent"):
            build_reference_set(tmp_path, name="custom")

    def test_space_override_must_match_detected_space(self, tmp_path):
        _write_plain_map(tmp_path, "dopamine_space-MNI152NLin6Asym.nii.gz")

        with pytest.raises(ReferenceSetError, match="does not match"):
            build_reference_set(tmp_path, name="custom", space="MNI152NLin2009cAsym")

    def test_partial_space_entities_still_require_override(self, tmp_path):
        """Only SOME filenames carrying a space entity is not enough."""
        _write_plain_map(tmp_path, "dopamine_space-MNI152NLin6Asym.nii.gz")
        _write_plain_map(tmp_path, "serotonin.nii.gz")

        with pytest.raises(ReferenceSetError, match="--space"):
            build_reference_set(tmp_path, name="custom")

        # But an explicit override resolves it.
        refset = build_reference_set(tmp_path, name="custom", space="MNI152NLin6Asym")
        assert refset.space == "MNI152NLin6Asym"

    def test_mixed_grid_raises(self, tmp_path):
        _write_plain_map(tmp_path, "dopamine.nii.gz", shape=(6, 6, 6))
        _write_plain_map(tmp_path, "serotonin.nii.gz", shape=(8, 8, 8))

        with pytest.raises(ReferenceSetError, match="common grid"):
            build_reference_set(tmp_path, name="custom", space="MNI152NLin6Asym")

    def test_mixed_affine_raises(self, tmp_path):
        affine_a = np.eye(4) * 2
        affine_a[3, 3] = 1
        affine_b = np.eye(4) * 3
        affine_b[3, 3] = 1
        _write_plain_map(tmp_path, "dopamine.nii.gz", affine=affine_a)
        _write_plain_map(tmp_path, "serotonin.nii.gz", affine=affine_b)

        with pytest.raises(ReferenceSetError, match="common grid"):
            build_reference_set(tmp_path, name="custom", space="MNI152NLin6Asym")

    def test_duplicate_target_from_nii_and_nii_gz_raises(self, tmp_path):
        _write_plain_map(tmp_path, "dopamine.nii.gz")
        _write_plain_map(tmp_path, "dopamine.nii")

        with pytest.raises(ReferenceSetError, match="Duplicate target"):
            build_reference_set(tmp_path, name="custom", space="MNI152NLin6Asym")

    def test_mixed_nt_convention_and_generic_files_in_one_dir(self, tmp_path):
        """NT-convention files keep map_id-based naming; others use filenames.

        'custom_marker.nii.gz' carries no 'space-<X>' entity, so -- per the
        all-filenames-must-agree auto-detection rule -- this mixed directory
        still needs an explicit --space (the NT-convention file's own
        embedded 'space-MNI152NLin6Asym' is not treated specially here).
        """
        coll = load_collection()
        d1_map_id = next(mid for mid in coll["systems"]["Dopamine"] if mid.startswith("target-D1_"))
        _write_map(tmp_path, d1_map_id)
        _write_plain_map(tmp_path, "custom_marker.nii.gz", shape=(10, 12, 10))

        refset = build_reference_set(tmp_path, name="mixed", space="MNI152NLin6Asym")

        assert set(refset.targets) == {"D1", "custom_marker"}
        assert refset.metadata["target_to_map_id"] == {"D1": d1_map_id}
        assert refset.space == "MNI152NLin6Asym"

    def test_normalize_none_generic_dir(self, tmp_path):
        _write_plain_map(tmp_path, "dopamine.nii.gz")
        refset = build_reference_set(
            tmp_path, name="custom", space="MNI152NLin6Asym", normalize="none"
        )
        data = np.asarray(refset.get_map("dopamine").dataobj)
        nonzero = data[data != 0]
        assert not np.isclose(nonzero.mean(), 0.0, atol=1e-4)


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

    def test_roundtrip_normalize_domain(self, small_set_dir, tmp_path):
        refset = build_reference_set(
            small_set_dir, name="nt", domain="neurotransmitter", normalize="none"
        )
        cache = tmp_path / "cache"
        save_set(refset, cache)
        provenance = json.loads((cache / PROVENANCE_FILENAME).read_text())
        assert provenance["normalize"] == "none"
        assert load_set(cache).metadata["normalize"] == "none"

    def test_provenance_records_default_domain(self, small_set_dir, tmp_path):
        refset = build_reference_set(small_set_dir, name="nt", domain="neurotransmitter")
        cache = tmp_path / "cache"
        save_set(refset, cache)
        provenance = json.loads((cache / PROVENANCE_FILENAME).read_text())
        assert provenance["normalize"] == "common-support"

    def test_load_set_without_normalize_key_assumes_own_support(
        self, small_set_dir, tmp_path, caplog
    ):
        """A sidecar predating the explicit domain reads as own-support, loudly."""
        refset = build_reference_set(small_set_dir, name="nt", domain="neurotransmitter")
        cache = tmp_path / "cache"
        save_set(refset, cache)
        prov_path = cache / PROVENANCE_FILENAME
        provenance = json.loads(prov_path.read_text())
        del provenance["normalize"]
        prov_path.write_text(json.dumps(provenance))

        with caplog.at_level("WARNING"):
            loaded = load_set(cache)
        assert loaded.metadata["normalize"] == LEGACY_NORMALIZE == "own-support"
        assert "normalize" in caplog.text

    def test_roundtrip_preserves_normalization_parameters(self, small_set_dir, tmp_path):
        """The per-target mean/SD the domain applied are set identity: without
        them a prepared set (loaded, never rebuilt, at analysis time) cannot
        say what its maps looked like before normalization, and the structural
        product stores exactly those raw values."""
        refset = build_reference_set(small_set_dir, name="nt", domain="neurotransmitter")
        cache = tmp_path / "cache"
        save_set(refset, cache)

        provenance = json.loads((cache / PROVENANCE_FILENAME).read_text())
        assert set(provenance["normalize_params"]) == set(refset.targets)

        loaded = load_set(cache)
        for target in refset.targets:
            stored = loaded.metadata["normalize_params"][target]
            built = refset.metadata["normalize_params"][target]
            assert stored["mean"] == pytest.approx(built["mean"])
            assert stored["sd"] == pytest.approx(built["sd"])
            assert stored["sd"] > 0

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(ReferenceSetError):
            load_set(tmp_path / "nonexistent")

    def test_roundtrip_preserves_collection_provenance(self, tmp_path):
        """A bundled-style set's commit pin / systems / map-id map survive save+load.

        Not the same thing as ``test_metadata_has_commit_pin``, which only
        checks the builder: this asserts the pin is still answerable from a
        set read back off disk, which is where it actually matters (a
        prepared set is loaded, never rebuilt, at analysis time).
        """
        src = tmp_path / "src"
        src.mkdir()
        _populate_full_collection(src)
        refset = build_reference_set(src, name="nt", domain="neurotransmitter")
        coll = load_collection()

        cache = tmp_path / "cache"
        save_set(refset, cache)
        loaded = load_set(cache)

        assert loaded.metadata["nispace_commit"] == coll["nispace_commit"]
        assert loaded.metadata["collection"] == coll["collection_name"]
        assert loaded.metadata["systems"] == refset.metadata["systems"]
        assert loaded.metadata["target_to_map_id"] == refset.metadata["target_to_map_id"]
        assert loaded.metadata["source"] == {
            "type": "dir",
            "path": str(src),
            "parcellation": None,
        }

    def test_roundtrip_preserves_roi_parcellation_identity(self, tmp_path):
        """An ROI-painted set still knows its parcellation after save+load."""
        import pandas as pd

        from lacuna.reference.roi import build_set_from_roi_table

        affine = np.eye(4) * 2
        affine[3, 3] = 1
        parc_data = np.zeros((4, 4, 4), dtype="int16")
        parc_data[0, :, :] = 1
        parc_data[1, :, :] = 2
        parc_path = tmp_path / "parc.nii.gz"
        nib.save(nib.Nifti1Image(parc_data, affine), str(parc_path))
        labels_path = tmp_path / "labels.txt"
        labels_path.write_text("1 regionA\n2 regionB\n")
        table_path = tmp_path / "table.tsv"
        pd.DataFrame({"region": ["regionA", "regionB"], "X": [1.0, 2.0], "Y": [3.0, 5.0]}).to_csv(
            table_path, sep="\t", index=False
        )

        refset = build_set_from_roi_table(
            table_path,
            parcellation_img=parc_path,
            parcellation_labels=labels_path,
            name="roi",
            space="MNI152NLin6Asym",
            resolution=2.0,
            normalize="none",
        )
        assert refset.metadata["source"] == {
            "type": "roi_table",
            "path": str(table_path),
            "parcellation": str(parc_path),
        }

        cache = tmp_path / "cache"
        save_set(refset, cache)
        provenance = json.loads((cache / PROVENANCE_FILENAME).read_text())
        assert provenance["source"]["parcellation"] == str(parc_path)

        loaded = load_set(cache)
        assert loaded.metadata["source"] == refset.metadata["source"]

    def test_roundtrip_omits_absent_collection_keys(self, tmp_path):
        """A plain (non-collection) set gains no empty provenance keys."""
        src = tmp_path / "plain"
        src.mkdir()
        _write_plain_map(src, "alpha.nii.gz")
        _write_plain_map(src, "beta.nii.gz")
        refset = build_reference_set(src, name="plain", space="MNI152NLin6Asym")

        cache = tmp_path / "cache"
        save_set(refset, cache)
        provenance = json.loads((cache / PROVENANCE_FILENAME).read_text())
        for key in ("nispace_commit", "collection", "systems", "target_to_map_id"):
            assert key not in provenance
            assert key not in load_set(cache).metadata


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
    from lacuna.reference.types import ReferenceMapSet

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
    with pytest.raises(ReferenceSetError, match=str(tmp_path)):
        load_set(tmp_path)


def test_load_set_unsupported_schema_version_raises(tmp_path):
    refset = _toy_set()
    save_set(refset, tmp_path)
    provenance = json.loads((tmp_path / PROVENANCE_FILENAME).read_text())
    provenance["schema_version"] = 999
    (tmp_path / PROVENANCE_FILENAME).write_text(json.dumps(provenance))
    with pytest.raises(ReferenceSetError, match="schema_version"):
        load_set(tmp_path)


def test_load_set_missing_map_file_raises(tmp_path):
    refset = _toy_set()
    save_set(refset, tmp_path)
    (tmp_path / "A.nii.gz").unlink()
    with pytest.raises(ReferenceSetError, match="A"):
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
    from lacuna.reference.types import ReferenceMapSet

    refset = ReferenceMapSet(
        name="collide",
        maps=maps,
        space="MNI152NLin6Asym",
        resolution=2.0,
        domain="custom",
    )
    with pytest.raises(ReferenceSetError, match="A/B") as excinfo:
        save_set(refset, tmp_path)
    assert "A_B" in str(excinfo.value)


def test_files_map_roundtrip_restores_original_name(tmp_path):
    """A target name containing '/' round-trips to its ORIGINAL name."""
    affine = np.eye(4)
    maps = {
        "weird/name": nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), affine),
    }
    from lacuna.reference.types import ReferenceMapSet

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


class TestPatternDensityFilenameCollision:
    """Patterns and densities share one directory, so one namespace.

    Patterns write "<target>.nii.gz" and densities "density_<target>.nii.gz",
    so a target named "density_X" collides with the DENSITY of target "X".
    Densities are written second, so before the fix that clobbered the pattern
    and the set read back the wrong map with nothing said.
    """

    @staticmethod
    def _img(value):
        import nibabel as nib
        import numpy as np

        return nib.Nifti1Image(np.full((2, 2, 2), value, dtype=np.float32), np.eye(4))

    def _colliding_set(self):
        from lacuna.reference.types import ReferenceMapSet

        refset = ReferenceMapSet(
            name="c",
            maps={"X": self._img(1.0), "density_X": self._img(2.0)},
            space="MNI152NLin6Asym",
            resolution=2.0,
            domain="custom",
            metadata={"normalize": "none"},
        )
        refset.density_maps = {"X": self._img(99.0)}
        return refset

    def test_collision_is_refused(self, tmp_path):
        import pytest

        from lacuna.reference.errors import ReferenceSetError
        from lacuna.reference.store import save_set

        with pytest.raises(ReferenceSetError, match="both write"):
            save_set(self._colliding_set(), tmp_path / "s")

    def test_nothing_is_written_when_a_collision_is_found(self, tmp_path):
        """A refused save must not leave a half-written set behind."""
        import contextlib

        from lacuna.reference.errors import ReferenceSetError
        from lacuna.reference.store import save_set

        out = tmp_path / "s"
        with contextlib.suppress(ReferenceSetError):
            save_set(self._colliding_set(), out)
        assert not out.exists() or not list(out.glob("*.nii.gz"))

    def test_non_colliding_densities_still_round_trip(self, tmp_path):
        import numpy as np

        from lacuna.reference.store import load_set, save_set
        from lacuna.reference.types import ReferenceMapSet

        refset = ReferenceMapSet(
            name="ok",
            maps={"A": self._img(1.0), "B": self._img(2.0)},
            space="MNI152NLin6Asym",
            resolution=2.0,
            domain="custom",
            metadata={"normalize": "none"},
        )
        refset.density_maps = {"A": self._img(7.0), "B": self._img(8.0)}
        save_set(refset, tmp_path / "s")
        back = load_set(tmp_path / "s")
        assert float(np.asarray(back.get_map("A").dataobj).flat[0]) == 1.0
        assert float(np.asarray(back.density_maps["A"].dataobj).flat[0]) == 7.0
        assert float(np.asarray(back.density_maps["B"].dataobj).flat[0]) == 8.0
