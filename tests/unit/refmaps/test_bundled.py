"""Tests for lacuna.refmaps.bundled: downloading the bundled NT PET collection.

Mirrors the download/verify/skip/force/hash-mismatch behaviors of the
010-nt-mapping branch's ``fetch_ntatlas`` (``git show
010-nt-mapping:tests/unit/io/test_downloaders.py``, ``TestFetchNtatlas``),
adapted to this branch's minimal, envelope-free download helper: a plain
directory of ``<map_id>_space-MNI152NLin6Asym_desc-proc.nii.gz`` files ready
for :func:`lacuna.refmaps.store.build_reference_set`.
"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest

from lacuna.data.ntatlas import all_map_ids, load_collection, map_rel_path
from lacuna.refmaps.bundled import (
    BUNDLED_SET_NAMES,
    default_bundled_cache_dir,
    ensure_nt_collection,
)
from lacuna.refmaps.errors import RefmapError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _synthetic_nifti_bytes() -> bytes:
    """Bytes of a tiny valid .nii.gz file."""
    affine = np.eye(4) * 2
    affine[3, 3] = 1
    rng = np.random.default_rng(42)
    data = rng.random((4, 4, 4)).astype(np.float32) + 0.1
    img = nib.Nifti1Image(data, affine)
    bio = io.BytesIO()
    file_holder = nib.FileHolder(fileobj=bio)
    img.to_file_map({"image": file_holder, "header": file_holder})
    bio.seek(0)
    compressed = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb") as gz:
        gz.write(bio.read())
    return compressed.getvalue()


class _FakeResp:
    def __init__(self, data: bytes):
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self):
        return self._data


def _hash_payload(content: bytes, map_ids: list[str]) -> tuple[bytes, str]:
    import hashlib

    digest = hashlib.sha256(content).hexdigest()
    hashes = {map_rel_path(mid): digest for mid in map_ids}
    return json.dumps(hashes).encode("utf-8"), digest


# ---------------------------------------------------------------------------
# ensure_nt_collection
# ---------------------------------------------------------------------------


class TestEnsureNtCollection:
    def test_downloads_all_maps_and_verifies_hash(self, tmp_path):
        content = _synthetic_nifti_bytes()
        map_ids = all_map_ids()
        hashes_payload, _ = _hash_payload(content, map_ids)

        def fake_urlretrieve(url, out_path):
            Path(out_path).write_bytes(content)

        with (
            patch("urllib.request.urlopen", return_value=_FakeResp(hashes_payload)),
            patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve),
        ):
            result = ensure_nt_collection(tmp_path)

        assert result == tmp_path
        produced = sorted(tmp_path.glob("*.nii.gz"))
        assert len(produced) == len(map_ids)

    def test_single_map_id_subset(self, tmp_path):
        """map_ids lets callers (and the real-network test) fetch just one map."""
        content = _synthetic_nifti_bytes()
        one_id = all_map_ids()[0]
        hashes_payload, _ = _hash_payload(content, [one_id])

        def fake_urlretrieve(url, out_path):
            Path(out_path).write_bytes(content)

        with (
            patch("urllib.request.urlopen", return_value=_FakeResp(hashes_payload)),
            patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve),
        ):
            ensure_nt_collection(tmp_path, map_ids=[one_id])

        produced = list(tmp_path.glob("*.nii.gz"))
        assert len(produced) == 1

    def test_skips_download_when_already_cached(self, tmp_path):
        map_ids = all_map_ids()
        content = _synthetic_nifti_bytes()
        for mid in map_ids:
            (tmp_path / f"{mid}_space-MNI152NLin6Asym_desc-proc.nii.gz").write_bytes(content)

        def fail_if_called(*_a, **_kw):
            raise AssertionError("network should not be touched when fully cached")

        with (
            patch("urllib.request.urlopen", side_effect=fail_if_called),
            patch("urllib.request.urlretrieve", side_effect=fail_if_called),
        ):
            result = ensure_nt_collection(tmp_path)

        assert result == tmp_path

    def test_force_redownloads_even_if_cached(self, tmp_path):
        map_ids = all_map_ids()
        stale = b"stale content"
        for mid in map_ids:
            (tmp_path / f"{mid}_space-MNI152NLin6Asym_desc-proc.nii.gz").write_bytes(stale)

        content = _synthetic_nifti_bytes()
        hashes_payload, _ = _hash_payload(content, map_ids)
        download_count = {"n": 0}

        def fake_urlretrieve(url, out_path):
            download_count["n"] += 1
            Path(out_path).write_bytes(content)

        with (
            patch("urllib.request.urlopen", return_value=_FakeResp(hashes_payload)),
            patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve),
        ):
            ensure_nt_collection(tmp_path, force=True)

        assert download_count["n"] == len(map_ids)
        for mid in map_ids:
            path = tmp_path / f"{mid}_space-MNI152NLin6Asym_desc-proc.nii.gz"
            assert path.read_bytes() == content

    def test_hash_mismatch_raises_refmap_error(self, tmp_path):
        map_ids = all_map_ids()
        hashes = {map_rel_path(mid): "0" * 64 for mid in map_ids}
        hashes_payload = json.dumps(hashes).encode("utf-8")

        def fake_urlretrieve(url, out_path):
            Path(out_path).write_bytes(b"wrong content")

        with (
            patch("urllib.request.urlopen", return_value=_FakeResp(hashes_payload)),
            patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve),
            pytest.raises(RefmapError, match="SHA-256 mismatch"),
        ):
            ensure_nt_collection(tmp_path)

    def test_url_error_wrapped_as_refmap_error(self, tmp_path):
        import urllib.error

        with (
            patch("urllib.request.urlopen", side_effect=urllib.error.URLError("boom")),
            pytest.raises(RefmapError, match="file hash manifest"),
        ):
            ensure_nt_collection(tmp_path)

    def test_partial_cache_only_downloads_missing(self, tmp_path):
        map_ids = all_map_ids()
        content = _synthetic_nifti_bytes()
        # Pre-populate everything except the last map.
        for mid in map_ids[:-1]:
            (tmp_path / f"{mid}_space-MNI152NLin6Asym_desc-proc.nii.gz").write_bytes(content)

        hashes_payload, _ = _hash_payload(content, map_ids)
        download_count = {"n": 0}

        def fake_urlretrieve(url, out_path):
            download_count["n"] += 1
            Path(out_path).write_bytes(content)

        with (
            patch("urllib.request.urlopen", return_value=_FakeResp(hashes_payload)),
            patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve),
        ):
            ensure_nt_collection(tmp_path)

        assert download_count["n"] == 1


class TestDefaultBundledCacheDir:
    def test_uses_get_data_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LACUNA_DATA_DIR", str(tmp_path))
        result = default_bundled_cache_dir("nt")
        assert result == tmp_path / "refmaps" / "nt"

    def test_nt_is_a_bundled_set_name(self):
        assert "nt" in BUNDLED_SET_NAMES


# ---------------------------------------------------------------------------
# Real-network smoke test: fetch exactly one (small) map for real.
# ---------------------------------------------------------------------------


@pytest.mark.requires_network
def test_ensure_nt_collection_real_download_single_map(tmp_path):
    coll = load_collection()
    # Histamine has a single, small representative map -- fetch just that one
    # rather than the whole ~24-map collection.
    map_id = coll["systems"]["Histamine"][0]

    ensure_nt_collection(tmp_path, map_ids=[map_id])

    out_path = tmp_path / f"{map_id}_space-MNI152NLin6Asym_desc-proc.nii.gz"
    assert out_path.exists()
    img = nib.load(str(out_path))
    assert img.shape[0] > 0
