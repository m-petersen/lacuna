"""Download the bundled NiSpace neurotransmitter PET collection.

Ported (minimally) from the ``010-nt-mapping`` branch's ``fetch_ntatlas``
(``git show 010-nt-mapping:src/lacuna/io/fetch.py``, lines ~1259-1350): fetch
the pinned commit's ``file_hashes.json``, download each representative PET
map from raw.githubusercontent.com, verify its SHA-256, and land it under a
local cache directory shaped exactly as
:func:`~lacuna.reference.store.build_reference_set` expects --
``<map_id>_space-MNI152NLin6Asym_desc-proc.nii.gz`` files directly under the
directory.

Deliberate scope reduction vs. the port source: that branch downloaded into
a scratch temp dir and immediately folded the result into an
``AssetEnvelope``-backed atlas cache (``build_nt_atlas`` + ``save_atlas``).
That envelope subsystem is unavailable on this branch (see
``lacuna.reference.store``'s module docstring), so here the *download* cache
and the *built-set* cache are two different things: this module only owns
downloading raw maps to a persistent directory
(``~/.cache/lacuna/reference/<name>/``, honoring ``LACUNA_DATA_DIR``/
``XDG_CACHE_HOME`` via :func:`~lacuna.io.fetch.get_data_dir`). Building the
:class:`~lacuna.reference.types.ReferenceMapSet` from that directory is a
separate call to :func:`~lacuna.reference.store.build_reference_set`, and
saving the built set (``<output>/sets/<name>/``) is a separate call to
:func:`~lacuna.reference.store.save_set` -- both done by the ``lacuna prepare
ntf`` handler (:mod:`lacuna.prepare.fingerprint`).

The cache is idempotent and offline-after-first-use: if every expected map
file is already present, :func:`ensure_nt_collection` does no network I/O.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import urllib.error
import urllib.request
from pathlib import Path

from lacuna.data.ntatlas import all_map_ids, hashes_url, map_rel_path, map_url
from lacuna.reference.errors import ReferenceSetError

logger = logging.getLogger(__name__)

#: Reference-map source names resolved by downloading a bundled collection
#: (as opposed to a user-supplied directory or ROI table).
BUNDLED_SET_NAMES = {"nt"}


def default_bundled_cache_dir(name: str) -> Path:
    """Default persistent download cache for bundled set *name*.

    ``~/.cache/lacuna/reference/<name>/`` by default (honors
    ``LACUNA_DATA_DIR``/``XDG_CACHE_HOME`` -- see
    :func:`lacuna.io.fetch.get_data_dir`).
    """
    from lacuna.io.fetch import get_data_dir

    return get_data_dir() / "reference" / name


def _sha256(path: Path) -> str:
    """SHA-256 hex digest of a file's contents."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _map_filename(map_id: str) -> str:
    """Filename ``build_reference_set`` globs for a given map id."""
    return f"{map_id}_space-MNI152NLin6Asym_desc-proc.nii.gz"


def _download_to(url: str, dest: Path, *, timeout: int = 60) -> None:
    """Stream *url* to *dest*, bounded by *timeout* seconds.

    Uses ``urlopen`` + ``shutil.copyfileobj`` rather than
    ``urllib.request.urlretrieve``, which does not accept a per-call
    timeout (a stalled connection would otherwise hang forever). On any
    failure, *dest* is removed if partially written.

    Raises
    ------
    ReferenceSetError
        On a network failure (including a timeout).
    """
    try:
        with (
            urllib.request.urlopen(url, timeout=timeout) as response,  # noqa: S310
            open(dest, "wb") as f,
        ):
            shutil.copyfileobj(response, f)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        dest.unlink(missing_ok=True)
        raise ReferenceSetError(f"Failed to download {url}: {e}") from e


def ensure_nt_collection(
    cache_dir: str | Path,
    *,
    map_ids: list[str] | None = None,
    force: bool = False,
) -> Path:
    """Download the bundled NT PET maps into *cache_dir* if not already present.

    Parameters
    ----------
    cache_dir : str or Path
        Destination directory. Created if missing.
    map_ids : list[str], optional
        Which representative maps to fetch. Defaults to every map in the
        bundled collection (:func:`~lacuna.data.ntatlas.all_map_ids`). Tests
        (including the real-network smoke test) pass a smaller subset so a
        single map can be exercised without downloading the whole
        collection.
    force : bool
        Re-download and re-verify even if the expected files already exist.

    Returns
    -------
    Path
        *cache_dir*, ready to pass to
        :func:`~lacuna.reference.store.build_reference_set`.

    Raises
    ------
    ReferenceSetError
        On a network failure, a missing hash entry, or a SHA-256 mismatch.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ids = list(map_ids) if map_ids is not None else all_map_ids()
    expected = {mid: cache_dir / _map_filename(mid) for mid in ids}

    if not force and all(p.exists() for p in expected.values()):
        logger.info("Bundled reference maps already cached at %s; skipping download.", cache_dir)
        return cache_dir

    url = hashes_url()
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            file_hashes = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as e:
        raise ReferenceSetError(f"Failed to fetch file hash manifest from {url}: {e}") from e

    for map_id, out_path in expected.items():
        if not force and out_path.exists():
            continue

        map_download_url = map_url(map_id)
        rel_path = map_rel_path(map_id)
        if rel_path not in file_hashes:
            raise ReferenceSetError(
                f"No hash entry for '{rel_path}' in the fetched file_hashes.json "
                f"({url}); the pinned commit's collection may have changed."
            )
        expected_hash = file_hashes[rel_path]

        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        _download_to(map_download_url, tmp_path, timeout=60)

        actual_hash = _sha256(tmp_path)
        if actual_hash != expected_hash:
            tmp_path.unlink(missing_ok=True)
            raise ReferenceSetError(
                f"SHA-256 mismatch for {out_path.name}: expected {expected_hash}, "
                f"got {actual_hash}. The download may be corrupted; retry with force=True."
            )
        tmp_path.rename(out_path)

    return cache_dir
