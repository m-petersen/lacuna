"""Download and verify the NiSpace mRNA inputs: two expression tables, two
parcellation images, two label files, and one gene-set collection.

Mirrors :func:`~lacuna.reference.bundled.ensure_nt_collection`'s shape:
fetch the pinned commit's ``file_hashes.json``, download each file from
raw.githubusercontent.com, verify its SHA-256 against the manifest, and land
it under a local cache directory named after its remote basename.

The cache is idempotent and offline-after-first-use: if every expected file
is already present, :func:`ensure_mrna_inputs` does no network I/O.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from pathlib import Path

from lacuna.data.mrna import (
    collection_path,
    collection_url,
    hashes_url,
    parcellation_paths,
    parcellation_urls,
    table_path,
    table_url,
)
from lacuna.reference.bundled import _sha256
from lacuna.reference.errors import ReferenceSetError

logger = logging.getLogger(__name__)

_CORTICAL_PARCELLATION = "Schaefer400Parcels7Networks"
_SUBCORTICAL_PARCELLATION = "TianS2"


def _download_to(url: str, dest: Path, *, timeout: int = 60) -> None:
    """Fetch *url* in one shot and write it to *dest*, bounded by *timeout* seconds.

    Deliberately not :func:`lacuna.reference.bundled._download_to`: that helper
    streams via ``shutil.copyfileobj``, which relies on the response's
    ``read(n)`` returning progressively less and finally an empty ``b""`` at
    EOF -- true of a real ``http.client.HTTPResponse``, but not guaranteed by
    every ``urlopen`` stand-in a test may supply. Reading the body in a
    single ``.read()`` call (mirroring how ``bundled.ensure_nt_collection``
    itself already reads ``file_hashes.json``) needs only that one call to
    return the full payload, which every file here -- even the ~18 MB
    Schaefer table -- is small enough to hold in memory for.

    Raises
    ------
    ReferenceSetError
        On a network failure (including a timeout).
    """
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
            data = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ReferenceSetError(f"Failed to download {url}: {e}") from e
    dest.write_bytes(data)


def _plan(cache_dir: Path, *, collection: str) -> dict[str, tuple[str, str, Path]]:
    """Map each output key to ``(repo_relative_path, download_url, local_path)``."""
    ctx_image_path, ctx_labels_path = parcellation_paths(_CORTICAL_PARCELLATION)
    ctx_image_url, ctx_labels_url = parcellation_urls(_CORTICAL_PARCELLATION)
    sub_image_path, sub_labels_path = parcellation_paths(_SUBCORTICAL_PARCELLATION)
    sub_image_url, sub_labels_url = parcellation_urls(_SUBCORTICAL_PARCELLATION)

    entries = {
        "cortical_table": (table_path(_CORTICAL_PARCELLATION), table_url(_CORTICAL_PARCELLATION)),
        "subcortical_table": (
            table_path(_SUBCORTICAL_PARCELLATION),
            table_url(_SUBCORTICAL_PARCELLATION),
        ),
        "cortical_image": (ctx_image_path, ctx_image_url),
        "cortical_labels": (ctx_labels_path, ctx_labels_url),
        "subcortical_image": (sub_image_path, sub_image_url),
        "subcortical_labels": (sub_labels_path, sub_labels_url),
        "collection": (collection_path(collection), collection_url(collection)),
    }
    return {
        key: (rel_path, url, cache_dir / rel_path.rsplit("/", 1)[-1])
        for key, (rel_path, url) in entries.items()
    }


def ensure_mrna_inputs(
    cache_dir: str | Path,
    *,
    collection: str,
    force: bool = False,
) -> dict[str, Path]:
    """Download the seven NiSpace mRNA inputs into *cache_dir* if not already present.

    Parameters
    ----------
    cache_dir : str or Path
        Destination directory. Created if missing.
    collection : str
        Which gene-set collection to fetch (e.g. ``"SynGO"``).
    force : bool
        Re-download and re-verify even if the expected files already exist.

    Returns
    -------
    dict[str, Path]
        Local paths keyed by ``cortical_table``, ``subcortical_table``,
        ``cortical_image``, ``cortical_labels``, ``subcortical_image``,
        ``subcortical_labels``, and ``collection``.

    Raises
    ------
    ReferenceSetError
        On a network failure, a missing hash entry, or a SHA-256 mismatch.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    plan = _plan(cache_dir, collection=collection)

    if not force and all(local_path.exists() for _, _, local_path in plan.values()):
        logger.info("mRNA inputs already cached at %s; skipping download.", cache_dir)
        return {key: local_path for key, (_, _, local_path) in plan.items()}

    pending = {
        key: (rel_path, url, local_path)
        for key, (rel_path, url, local_path) in plan.items()
        if force or not local_path.exists()
    }

    url = hashes_url()
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310
            file_hashes = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as e:
        raise ReferenceSetError(f"Failed to fetch file hash manifest from {url}: {e}") from e

    for rel_path, download_url, local_path in pending.values():
        if rel_path not in file_hashes:
            raise ReferenceSetError(
                f"No hash entry for '{rel_path}' in the fetched file_hashes.json "
                f"({url}); the pinned commit's collection may have changed."
            )
        expected_hash = file_hashes[rel_path]

        tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
        _download_to(download_url, tmp_path, timeout=60)

        actual_hash = _sha256(tmp_path)
        if actual_hash != expected_hash:
            tmp_path.unlink(missing_ok=True)
            raise ReferenceSetError(
                f"SHA-256 mismatch for {local_path.name}: expected {expected_hash}, "
                f"got {actual_hash}. The download may be corrupted; retry with force=True."
            )
        tmp_path.rename(local_path)

    return {key: local_path for key, (_, _, local_path) in plan.items()}
