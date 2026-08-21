"""Downloading the NiSpace mRNA inputs, with the network stubbed."""

from __future__ import annotations

import hashlib
import io
import json
from unittest.mock import patch

import pytest

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.mrna.fetch import ensure_mrna_inputs


class _Response:
    """A minimal stand-in for ``http.client.HTTPResponse``.

    ``read(n)`` returns at most *n* bytes and ``b""`` once exhausted, which
    is the contract ``shutil.copyfileobj`` relies on. A stub that always
    returns the whole payload would make any correct streaming reader loop
    forever -- an earlier version of this file did exactly that.
    """

    def __init__(self, payload: bytes):
        self._buffer = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._buffer.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _stub(payloads: dict[str, bytes]):
    """A urlopen stub choosing its payload by URL suffix."""

    def opener(url, timeout=None):
        for suffix, payload in payloads.items():
            if url.endswith(suffix):
                return _Response(payload)
        raise AssertionError(f"unexpected URL: {url}")

    return opener


@pytest.fixture
def payloads():
    files = {
        "dset-mrna_parc-Schaefer400Parcels7Networks.csv.gz": b"cortical-table",
        "dset-mrna_parc-TianS2.csv.gz": b"subcortical-table",
        "parc-Schaefer400Parcels7Networks_space-MNI152NLin6Asym.label.nii.gz": b"ctx-image",
        "parc-Schaefer400Parcels7Networks_space-MNI152NLin6Asym.label.txt": b"ctx-labels",
        "parc-TianS2_space-MNI152NLin6Asym.label.nii.gz": b"sub-image",
        "parc-TianS2_space-MNI152NLin6Asym.label.txt": b"sub-labels",
        "collection-SynGO.collect": b"{}",
    }
    from lacuna.data.mrna import (
        collection_path,
        parcellation_paths,
        table_path,
    )

    paths = {
        table_path("Schaefer400Parcels7Networks"): files[
            "dset-mrna_parc-Schaefer400Parcels7Networks.csv.gz"
        ],
        table_path("TianS2"): files["dset-mrna_parc-TianS2.csv.gz"],
        collection_path("SynGO"): files["collection-SynGO.collect"],
    }
    for parc, image_key, labels_key in (
        (
            "Schaefer400Parcels7Networks",
            "parc-Schaefer400Parcels7Networks_space-MNI152NLin6Asym.label.nii.gz",
            "parc-Schaefer400Parcels7Networks_space-MNI152NLin6Asym.label.txt",
        ),
        (
            "TianS2",
            "parc-TianS2_space-MNI152NLin6Asym.label.nii.gz",
            "parc-TianS2_space-MNI152NLin6Asym.label.txt",
        ),
    ):
        image_path, labels_path = parcellation_paths(parc)
        paths[image_path] = files[image_key]
        paths[labels_path] = files[labels_key]

    hashes = {path: hashlib.sha256(data).hexdigest() for path, data in paths.items()}
    return {**files, "file_hashes.json": json.dumps(hashes).encode()}


class TestEnsureMrnaInputs:
    def test_downloads_every_input(self, tmp_path, payloads):
        with patch("urllib.request.urlopen", _stub(payloads)):
            paths = ensure_mrna_inputs(tmp_path, collection="SynGO")
        for key in (
            "cortical_table",
            "subcortical_table",
            "cortical_image",
            "cortical_labels",
            "subcortical_image",
            "subcortical_labels",
            "collection",
        ):
            assert paths[key].is_file(), key

    def test_second_call_does_not_redownload(self, tmp_path, payloads):
        with patch("urllib.request.urlopen", _stub(payloads)):
            ensure_mrna_inputs(tmp_path, collection="SynGO")
        calls = []

        def counting(url, timeout=None):
            calls.append(url)
            return _stub(payloads)(url, timeout)

        with patch("urllib.request.urlopen", counting):
            ensure_mrna_inputs(tmp_path, collection="SynGO")
        assert calls == []

    def test_force_redownloads(self, tmp_path, payloads):
        with patch("urllib.request.urlopen", _stub(payloads)):
            ensure_mrna_inputs(tmp_path, collection="SynGO")
        calls = []

        def counting(url, timeout=None):
            calls.append(url)
            return _stub(payloads)(url, timeout)

        with patch("urllib.request.urlopen", counting):
            ensure_mrna_inputs(tmp_path, collection="SynGO", force=True)
        assert calls

    def test_hash_mismatch_raises(self, tmp_path, payloads):
        corrupted = {**payloads, "collection-SynGO.collect": b"tampered"}
        with patch("urllib.request.urlopen", _stub(corrupted)):
            with pytest.raises(ReferenceSetError, match="SHA-256"):
                ensure_mrna_inputs(tmp_path, collection="SynGO")

    def test_collection_none_skips_the_collection_download(self, tmp_path, payloads):
        with patch("urllib.request.urlopen", _stub(payloads)):
            paths = ensure_mrna_inputs(tmp_path, collection=None)
        assert "collection" not in paths
        for key in (
            "cortical_table",
            "subcortical_table",
            "cortical_image",
            "cortical_labels",
            "subcortical_image",
            "subcortical_labels",
        ):
            assert paths[key].is_file(), key

    def test_a_partial_cache_downloads_only_what_is_missing(self, tmp_path, payloads):
        with patch("urllib.request.urlopen", _stub(payloads)):
            paths = ensure_mrna_inputs(tmp_path, collection="SynGO")
        paths["collection"].unlink()
        calls = []

        def counting(url, timeout=None):
            calls.append(url)
            return _stub(payloads)(url, timeout)

        with patch("urllib.request.urlopen", counting):
            ensure_mrna_inputs(tmp_path, collection="SynGO")
        assert any("collection-SynGO" in url for url in calls)
        assert not any("dset-mrna" in url for url in calls)
