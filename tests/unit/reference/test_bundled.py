"""Tests for lacuna.reference.bundled: downloading the bundled NT PET collection.

Mirrors the download/verify/skip/force/hash-mismatch behaviors of the
010-nt-mapping branch's ``fetch_ntatlas`` (``git show
010-nt-mapping:tests/unit/io/test_downloaders.py``, ``TestFetchNtatlas``),
adapted to this branch's minimal, envelope-free download helper: a plain
directory of ``<map_id>_space-MNI152NLin6Asym_desc-proc.nii.gz`` files ready
for :func:`lacuna.reference.store.build_reference_set`.

Downloads (both the file-hash manifest and each per-map file) go through
``urllib.request.urlopen`` (see :func:`lacuna.reference.bundled._download_to`),
so fakes here are ``io.BytesIO`` objects returned from a ``urlopen``
``side_effect`` that dispatches on the requested URL -- the real hashes URL
vs. any other (a map download).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import urllib.error
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest

from lacuna.data.ntatlas import all_map_ids, hashes_url, load_collection, map_rel_path, map_url
from lacuna.reference.bundled import (
    BUNDLED_SET_NAMES,
    default_bundled_cache_dir,
    ensure_nt_collection,
)
from lacuna.reference.errors import ReferenceSetError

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


def _hash_payload(content: bytes, map_ids: list[str]) -> tuple[bytes, str]:
    digest = hashlib.sha256(content).hexdigest()
    hashes = {map_rel_path(mid): digest for mid in map_ids}
    return json.dumps(hashes).encode("utf-8"), digest


def _urlopen_stub(hashes_payload: bytes, map_content: bytes, *, fail_map_urls: bool = False):
    """A ``urllib.request.urlopen`` side_effect dispatching by URL.

    The real ``hashes_url()`` gets *hashes_payload*; every other URL (a map
    download) gets *map_content*, or raises ``URLError`` if
    *fail_map_urls*. Records every requested (url, timeout) on
    ``.calls`` for assertions.
    """
    real_hashes_url = hashes_url()
    calls: list[tuple[str, object]] = []

    def _urlopen(url, timeout=None, **_kw):
        calls.append((url, timeout))
        if url == real_hashes_url:
            return io.BytesIO(hashes_payload)
        if fail_map_urls:
            raise urllib.error.URLError("boom")
        return io.BytesIO(map_content)

    _urlopen.calls = calls
    return _urlopen


# ---------------------------------------------------------------------------
# ensure_nt_collection
# ---------------------------------------------------------------------------


class TestEnsureNtCollection:
    def test_downloads_all_maps_and_verifies_hash(self, tmp_path):
        content = _synthetic_nifti_bytes()
        map_ids = all_map_ids()
        hashes_payload, _ = _hash_payload(content, map_ids)

        with patch("urllib.request.urlopen", side_effect=_urlopen_stub(hashes_payload, content)):
            result = ensure_nt_collection(tmp_path)

        assert result == tmp_path
        produced = sorted(tmp_path.glob("*.nii.gz"))
        assert len(produced) == len(map_ids)

    def test_single_map_id_subset(self, tmp_path):
        """map_ids lets callers (and the real-network test) fetch just one map."""
        content = _synthetic_nifti_bytes()
        one_id = all_map_ids()[0]
        hashes_payload, _ = _hash_payload(content, [one_id])

        with patch("urllib.request.urlopen", side_effect=_urlopen_stub(hashes_payload, content)):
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

        with patch("urllib.request.urlopen", side_effect=fail_if_called):
            result = ensure_nt_collection(tmp_path)

        assert result == tmp_path

    def test_force_redownloads_even_if_cached(self, tmp_path):
        map_ids = all_map_ids()
        stale = b"stale content"
        for mid in map_ids:
            (tmp_path / f"{mid}_space-MNI152NLin6Asym_desc-proc.nii.gz").write_bytes(stale)

        content = _synthetic_nifti_bytes()
        hashes_payload, _ = _hash_payload(content, map_ids)
        stub = _urlopen_stub(hashes_payload, content)

        with patch("urllib.request.urlopen", side_effect=stub):
            ensure_nt_collection(tmp_path, force=True)

        map_download_calls = [u for u, _t in stub.calls if u != hashes_url()]
        assert len(map_download_calls) == len(map_ids)
        for mid in map_ids:
            path = tmp_path / f"{mid}_space-MNI152NLin6Asym_desc-proc.nii.gz"
            assert path.read_bytes() == content

    def test_hash_mismatch_raises_refmap_error(self, tmp_path):
        map_ids = all_map_ids()
        hashes = {map_rel_path(mid): "0" * 64 for mid in map_ids}
        hashes_payload = json.dumps(hashes).encode("utf-8")

        stub = _urlopen_stub(hashes_payload, b"wrong content")
        with (
            patch("urllib.request.urlopen", side_effect=stub),
            pytest.raises(ReferenceSetError, match="SHA-256 mismatch"),
        ):
            ensure_nt_collection(tmp_path)

    def test_url_error_wrapped_as_refmap_error(self, tmp_path):
        with (
            patch("urllib.request.urlopen", side_effect=urllib.error.URLError("boom")),
            pytest.raises(ReferenceSetError, match="file hash manifest"),
        ):
            ensure_nt_collection(tmp_path)

    def test_partial_cache_only_downloads_missing(self, tmp_path):
        map_ids = all_map_ids()
        content = _synthetic_nifti_bytes()
        # Pre-populate everything except the last map.
        for mid in map_ids[:-1]:
            (tmp_path / f"{mid}_space-MNI152NLin6Asym_desc-proc.nii.gz").write_bytes(content)

        hashes_payload, _ = _hash_payload(content, map_ids)
        stub = _urlopen_stub(hashes_payload, content)

        with patch("urllib.request.urlopen", side_effect=stub):
            ensure_nt_collection(tmp_path)

        map_download_calls = [u for u, _t in stub.calls if u != hashes_url()]
        assert len(map_download_calls) == 1

    def test_download_calls_are_timeout_bounded(self, tmp_path):
        """Every urlopen call (hashes AND each map) passes an explicit timeout.

        urlretrieve has no per-call timeout knob, which is why downloads go
        through urlopen instead -- a stalled connection must not hang
        forever. This asserts the bound is actually threaded through.
        """
        map_ids = all_map_ids()[:2]
        content = _synthetic_nifti_bytes()
        hashes_payload, _ = _hash_payload(content, map_ids)
        stub = _urlopen_stub(hashes_payload, content)

        with patch("urllib.request.urlopen", side_effect=stub):
            ensure_nt_collection(tmp_path, map_ids=map_ids)

        assert stub.calls  # sanity: requests were actually made
        for _url, timeout in stub.calls:
            assert timeout is not None and timeout > 0

    def test_url_error_during_map_download_unlinks_partial_tmp(self, tmp_path):
        """A failure mid-download must not leave a stray '.tmp' file behind."""
        map_ids = all_map_ids()[:1]
        content = _synthetic_nifti_bytes()
        hashes_payload, _ = _hash_payload(content, map_ids)
        stub = _urlopen_stub(hashes_payload, content, fail_map_urls=True)

        with (
            patch("urllib.request.urlopen", side_effect=stub),
            pytest.raises(ReferenceSetError, match="Failed to download"),
        ):
            ensure_nt_collection(tmp_path, map_ids=map_ids)

        assert list(tmp_path.glob("*.tmp")) == []
        assert list(tmp_path.glob("*.nii.gz")) == []


class TestDefaultBundledCacheDir:
    def test_uses_get_data_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LACUNA_DATA_DIR", str(tmp_path))
        result = default_bundled_cache_dir("nt")
        assert result == tmp_path / "reference" / "nt"

    def test_nt_is_a_bundled_set_name(self):
        assert "nt" in BUNDLED_SET_NAMES


# ---------------------------------------------------------------------------
# Real-network smoke test: fetch exactly one (small) map for real.
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.requires_network
def test_ensure_nt_collection_real_download_single_map(tmp_path):
    """Upstream-drift canary: the remote map still exists and still hashes right.

    This is the *only* thing here that mocking cannot cover -- every download,
    verify, atomic-write and error path above is already exercised against a
    stubbed ``urlopen``, so a mocked twin of this test would just be a slower
    copy of ``test_single_map_id_subset``. What it uniquely catches is the
    remote side changing under us: a moved/deleted file, or content whose
    SHA-256 no longer matches the checked-in manifest.

    Because that makes it depend on raw.githubusercontent.com being up and not
    rate-limiting us (it returned HTTP 429 in CI), it is opt-in: run with
    ``--run-network`` / ``LACUNA_TEST_NETWORK=1`` (``make test-network``).
    """
    coll = load_collection()
    # Histamine has a single, small representative map -- fetch just that one
    # rather than the whole ~24-map collection.
    map_id = coll["systems"]["Histamine"][0]

    ensure_nt_collection(tmp_path, map_ids=[map_id])

    out_path = tmp_path / f"{map_id}_space-MNI152NLin6Asym_desc-proc.nii.gz"
    assert out_path.exists()
    img = nib.load(str(out_path))
    assert img.shape[0] > 0


def test_map_url_is_reachable_via_stub_dispatch():
    """Sanity check that _urlopen_stub's URL dispatch actually distinguishes
    the hashes URL from a real map URL (guards against both resolving equal
    and silently making every test above vacuous)."""
    one_id = all_map_ids()[0]
    assert map_url(one_id) != hashes_url()
