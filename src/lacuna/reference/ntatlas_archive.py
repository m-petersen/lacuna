"""The prepared neurotransmitter atlas as downloadable archives.

``lacuna fetch ntatlas`` downloads one zip per reference-map source (``pet``,
``mrna``) from the lacuna-data OSF project (https://osf.io/yz9mb/) and
unpacks each into ``<output_dir>/<source>``. Every archive holds a complete,
functional-lens-ready reference set: the normalized target maps, the
per-target functional network maps, the diversity maps, and the stage-1
functional product. Building those needs the full GSP1000 connectome
(about 23 minutes and 11 GB of RAM per source), which is why the atlas is
shipped prepared.

The structural products are not shipped: they are tied to the exact
tractogram they were built from and take seconds on the dTOR985 subsets,
so ``lacuna prepare ntp --struct-connectome-path`` adds them locally.

The archives are built by ``tools/package_ntatlas.py`` with
:func:`write_archive`; :func:`archive_members` decides what goes in.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.products import FUNCTIONAL_PRODUCT_FILENAME, diversity_map_path
from lacuna.reference.store import PROVENANCE_FILENAME, load_set

#: Every source the bundled atlas ships, in the order they are fetched.
BUNDLED_NT_SOURCES = ("pet", "mrna")

#: Optional members: shipped when present, never required.
_OPTIONAL_FILENAMES = ("report.html",)


@dataclass(frozen=True)
class NtatlasArchive:
    """One source's archive on OSF."""

    source: str
    url: str
    sha256: str
    size_bytes: int

    @property
    def filename(self) -> str:
        return f"ntatlas-{self.source}.zip"


#: The published archives, pinned by SHA-256. Filled from the manifest
#: ``tools/package_ntatlas.py`` writes, once the files are on OSF.
NTATLAS_ARCHIVES: dict[str, NtatlasArchive] = {}


def _functional_networkmap_name(target: str) -> str:
    return f"target-{target}_lens-functional_networkmap.nii.gz"


def archive_members(set_dir: str | Path) -> list[Path]:
    """The files of a prepared source that go into its archive.

    An explicit allowlist rather than the whole directory: a source
    directory also collects things that must not ship (the mRNA build's
    AHBA download tables, structural products tied to one tractogram).

    Raises
    ------
    ReferenceSetError
        When the set is not functional-lens ready: no provenance, a
        missing target map, network map, diversity map or functional
        product, or a structural product that would ship by mistake.
    """
    set_dir = Path(set_dir)
    provenance_path = set_dir / PROVENANCE_FILENAME
    if not provenance_path.exists():
        raise ReferenceSetError(f"{set_dir} is not a reference set (no {PROVENANCE_FILENAME}).")
    refset = load_set(set_dir)
    if refset.domain != "neurotransmitter":
        raise ReferenceSetError(
            f"{set_dir} has domain '{refset.domain}'; the ntatlas archives hold "
            "neurotransmitter sets only."
        )
    provenance = json.loads(provenance_path.read_text())
    pattern_files = provenance.get("files") or {t: f"{t}.nii.gz" for t in refset.targets}
    density_files = provenance.get("density_files") or {}

    required = [PROVENANCE_FILENAME]
    required += [pattern_files[t] for t in refset.targets]
    required += list(density_files.values())
    required += [_functional_networkmap_name(t) for t in refset.targets]
    required += [
        diversity_map_path(set_dir, "focal").name,
        diversity_map_path(set_dir, "functional").name,
        FUNCTIONAL_PRODUCT_FILENAME,
    ]
    missing = [name for name in required if not (set_dir / name).is_file()]
    if missing:
        raise ReferenceSetError(
            f"{set_dir} is not ready to package; missing {len(missing)} file(s), "
            f"e.g. {', '.join(missing[:3])}. Run 'lacuna prepare ntp --ntatlas-dir "
            f"{set_dir} --func-connectome-path <gsp1000>' first."
        )
    members = [set_dir / name for name in required]
    members += [set_dir / name for name in _OPTIONAL_FILENAMES if (set_dir / name).is_file()]
    return members


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_archive(set_dir: str | Path, archive_path: str | Path) -> Path:
    """Zip a prepared source's :func:`archive_members`, flat, into ``archive_path``.

    NIfTI and HDF5 files are already compressed, so members are stored
    rather than deflated (except the JSON/HTML text).
    """
    archive_path = Path(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    members = archive_members(set_dir)
    tmp = archive_path.with_suffix(archive_path.suffix + ".part")
    with zipfile.ZipFile(tmp, "w") as zf:
        for member in sorted(members, key=lambda p: p.name):
            compress = (
                zipfile.ZIP_DEFLATED if member.suffix in (".json", ".html") else zipfile.ZIP_STORED
            )
            zf.write(member, arcname=member.name, compress_type=compress)
    tmp.replace(archive_path)
    return archive_path


def _safe_extract(archive_path: Path, dest: Path) -> list[Path]:
    """Extract a flat archive into ``dest``, refusing any member with a path."""
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(archive_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or "/" in name or "\\" in name or name in ("", ".", ".."):
                raise ReferenceSetError(
                    f"{archive_path.name} holds an unexpected member {name!r}; "
                    "the ntatlas archives are flat. Re-download with --force."
                )
            target = dest / name
            tmp = target.with_name(target.name + ".part")
            with zf.open(info) as src, open(tmp, "wb") as out:
                while block := src.read(1 << 20):
                    out.write(block)
            tmp.replace(target)
            written.append(target)
    return written


def fetch_ntatlas(
    output_dir: str | Path,
    *,
    sources: Sequence[str] = BUNDLED_NT_SOURCES,
    force: bool = False,
) -> Path:
    """Download and unpack the prepared atlas, one directory per source.

    A source whose directory already holds a ``provenance.json`` is kept
    unless ``force``. The zip is verified against its pinned SHA-256 and
    removed after unpacking.
    """
    import pooch

    output_dir = Path(output_dir)
    unknown = sorted(set(sources) - set(BUNDLED_NT_SOURCES))
    if unknown:
        raise ValueError(
            f"Unknown source(s) {', '.join(unknown)}; the bundled atlas offers "
            f"{', '.join(BUNDLED_NT_SOURCES)}."
        )
    for source in sources:
        set_dir = output_dir / source
        if (set_dir / PROVENANCE_FILENAME).exists() and not force:
            print(
                f"[fetch ntatlas] {source} maps already exist at {set_dir}; "
                "skipping (use --force to re-download)."
            )
            continue
        archive = NTATLAS_ARCHIVES.get(source)
        if archive is None:
            raise ReferenceSetError(
                f"No published archive for the {source} source in this lacuna version."
            )
        size_mb = archive.size_bytes / 1e6
        print(f"[fetch ntatlas] downloading {source} ({size_mb:.0f} MB) ...")
        try:
            path = pooch.retrieve(
                url=archive.url,
                known_hash=f"sha256:{archive.sha256}",
                fname=archive.filename,
                path=output_dir,
                progressbar=True,
            )
        except Exception as e:
            raise ReferenceSetError(f"Downloading {archive.url} failed: {e}") from e
        zip_path = Path(path)
        try:
            _safe_extract(zip_path, set_dir)
        finally:
            zip_path.unlink(missing_ok=True)
        refset = load_set(set_dir)
        print(f"[fetch ntatlas] {source}: {len(refset.targets)} targets -> {set_dir}")
    return output_dir
