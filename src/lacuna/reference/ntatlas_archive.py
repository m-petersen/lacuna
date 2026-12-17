"""The functional network maps of the neurotransmitter atlas as archives.

``lacuna fetch ntatlas`` assembles the atlas in two parts, one directory per
reference-map source (``pet``, ``mrna``):

1. The maps themselves are built locally from their original sources, as
   :func:`~lacuna.prepare.profiling.build_bundled_ntatlas` does: the PET
   tracer maps from NiSpace-data at a pinned commit (SHA-256 checked), the
   mRNA maps painted from AHBA expression tables of the same commit.
2. The per-target functional network maps and the functional diversity map
   are downloaded from the lacuna-data OSF project (https://osf.io/yz9mb/).
   Computing them needs the full GSP1000 connectome (about 23 minutes and
   11 GB of RAM per source), which is why they are shipped.

The archives hold only those connectome-derived maps, never the input maps.
Each carries :data:`INPUTS_FILENAME`, a fingerprint of the input maps the
network maps were computed from; fetching refuses to combine network maps
with locally built maps that do not match it.

The structural products are not shipped: they are tied to the exact
tractogram they were built from and take seconds on the dTOR985 subsets,
so ``lacuna prepare ntp --struct-connectome-path`` adds them locally.

The archives are built by ``tools/package_ntatlas.py`` with
:func:`write_archive`; :func:`archive_members` decides what goes in.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.products import diversity_map_path, write_diversity_map
from lacuna.reference.store import PROVENANCE_FILENAME, load_set
from lacuna.reference.types import ReferenceMapSet

#: Every source the bundled atlas ships, in the order they are fetched.
BUNDLED_NT_SOURCES = ("pet", "mrna")

#: The archive member recording which input maps the network maps came from.
INPUTS_FILENAME = "ntatlas_inputs.json"

#: Relative tolerance when comparing input-map fingerprints: the local build
#: may run on another numpy, so bitwise equality is not expected.
_FINGERPRINT_RTOL = 1e-5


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


#: The published archives (https://osf.io/yz9mb/), pinned by SHA-256 and
#: size from the manifest ``tools/package_ntatlas.py`` wrote.
NTATLAS_ARCHIVES: dict[str, NtatlasArchive] = {
    "pet": NtatlasArchive(
        source="pet",
        url="https://osf.io/download/vm54b/",
        sha256="0cdf9eb78ea816ca84397e4f60e62aca9ee1823b3ba9fab3b513473f2854623c",
        size_bytes=20332607,
    ),
    "mrna": NtatlasArchive(
        source="mrna",
        url="https://osf.io/download/smf8e/",
        sha256="3dcecaf6a9401752aa6ff59f5ecd72973a1b1de217762859d5d08560f143db32",
        size_bytes=15143896,
    ),
}


def _functional_networkmap_name(target: str) -> str:
    return f"target-{target}_lens-functional_networkmap.nii.gz"


def _has_networkmaps(set_dir: Path) -> bool:
    if not (set_dir / PROVENANCE_FILENAME).exists():
        return False
    refset = load_set(set_dir)
    return all((set_dir / _functional_networkmap_name(t)).is_file() for t in refset.targets)


def input_fingerprint(refset: ReferenceMapSet) -> dict:
    """What identifies the input maps a set's network maps were computed from.

    Per target the grid and the count, sum and sum of squares of the
    finite voxels -- enough to tell a different map, normalization or
    grid apart without shipping the map.
    """
    targets = {}
    for target in refset.targets:
        img = refset.maps[target]
        data = np.asarray(img.get_fdata(dtype=np.float64))
        finite = data[np.isfinite(data)]
        targets[target] = {
            "shape": list(data.shape),
            "n_finite": int(finite.size),
            "sum": float(finite.sum()),
            "sum_sq": float(np.square(finite).sum()),
        }
    return {
        "name": refset.name,
        "normalize": refset.metadata.get("normalize"),
        "nispace_commit": refset.metadata.get("nispace_commit"),
        "targets": targets,
    }


def check_inputs(refset: ReferenceMapSet, recorded: dict) -> None:
    """Raise unless ``refset``'s maps match the recorded input fingerprint."""
    local = input_fingerprint(refset)
    problems = []
    if list(local["targets"]) != list(recorded["targets"]):
        problems.append(
            f"targets differ ({', '.join(local['targets'])} locally, "
            f"{', '.join(recorded['targets'])} in the archive)"
        )
    else:
        for target, want in recorded["targets"].items():
            got = local["targets"][target]
            if got["shape"] != want["shape"] or got["n_finite"] != want["n_finite"]:
                problems.append(f"{target}: different grid or coverage")
            elif not all(
                np.isclose(got[k], want[k], rtol=_FINGERPRINT_RTOL, atol=1e-6)
                for k in ("sum", "sum_sq")
            ):
                problems.append(f"{target}: different values")
    for key in ("normalize", "nispace_commit"):
        if local[key] != recorded.get(key):
            problems.append(
                f"{key} is {local[key]!r} locally, {recorded.get(key)!r} in the archive"
            )
    if problems:
        raise ReferenceSetError(
            f"The locally built {refset.name} maps are not the ones the downloaded "
            f"network maps were computed from: {'; '.join(problems[:3])}. "
            "Rebuild with --force, or prepare the functional lens yourself with "
            "'lacuna prepare ntp --func-connectome-path <gsp1000>'."
        )


def archive_members(set_dir: str | Path) -> list[Path]:
    """The files of a prepared source that go into its archive.

    Only what the connectome produces and the run-time functional lens
    reads: one network map per target and the functional diversity map.
    The input maps, the stage-1 functional product (prepare-only), the
    atlas report and anything tractogram-bound stay out.

    Raises
    ------
    ReferenceSetError
        When the set is not a neurotransmitter set or a network map or the
        functional diversity map is missing.
    """
    set_dir = Path(set_dir)
    if not (set_dir / PROVENANCE_FILENAME).exists():
        raise ReferenceSetError(f"{set_dir} is not a reference set (no {PROVENANCE_FILENAME}).")
    refset = load_set(set_dir)
    if refset.domain != "neurotransmitter":
        raise ReferenceSetError(
            f"{set_dir} has domain '{refset.domain}'; the ntatlas archives hold "
            "neurotransmitter sets only."
        )
    required = [_functional_networkmap_name(t) for t in refset.targets]
    required.append(diversity_map_path(set_dir, "functional").name)
    missing = [name for name in required if not (set_dir / name).is_file()]
    if missing:
        raise ReferenceSetError(
            f"{set_dir} is not ready to package; missing {len(missing)} file(s), "
            f"e.g. {', '.join(missing[:3])}. Run 'lacuna prepare ntp --ntatlas-dir "
            f"{set_dir} --func-connectome-path <gsp1000>' first."
        )
    return [set_dir / name for name in required]


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_archive(set_dir: str | Path, archive_path: str | Path) -> Path:
    """Zip a prepared source's :func:`archive_members`, flat, into ``archive_path``,
    together with the input fingerprint (:data:`INPUTS_FILENAME`).

    NIfTI files are already compressed, so they are stored, not deflated.
    """
    archive_path = Path(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    members = archive_members(set_dir)
    fingerprint = input_fingerprint(load_set(set_dir))
    tmp = archive_path.with_suffix(archive_path.suffix + ".part")
    with zipfile.ZipFile(tmp, "w") as zf:
        zf.writestr(
            INPUTS_FILENAME,
            json.dumps(fingerprint, indent=2) + "\n",
            compress_type=zipfile.ZIP_DEFLATED,
        )
        for member in sorted(members, key=lambda p: p.name):
            zf.write(member, arcname=member.name, compress_type=zipfile.ZIP_STORED)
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
    """Build the atlas maps locally and add the downloaded network maps.

    Per source: build the maps from their original sources
    (:func:`~lacuna.prepare.profiling.build_bundled_ntatlas`) and their
    focal diversity map, download the network-map archive (verified
    against its pinned SHA-256), check that its input fingerprint matches
    the local maps, and unpack it into ``<output_dir>/<source>``. A source
    that already has its network maps is kept unless ``force``.
    """
    import pooch

    from lacuna.prepare.profiling import build_bundled_ntatlas

    output_dir = Path(output_dir)
    unknown = sorted(set(sources) - set(BUNDLED_NT_SOURCES))
    if unknown:
        raise ValueError(
            f"Unknown source(s) {', '.join(unknown)}; the bundled atlas offers "
            f"{', '.join(BUNDLED_NT_SOURCES)}."
        )
    for source in sources:
        set_dir = output_dir / source
        if not force and _has_networkmaps(set_dir):
            print(
                f"[fetch ntatlas] {source} atlas already exists at {set_dir}; "
                "skipping (use --force to re-download)."
            )
            continue
        archive = NTATLAS_ARCHIVES.get(source)
        if archive is None:
            raise ReferenceSetError(
                f"No published archive for the {source} source in this lacuna version."
            )

        build_bundled_ntatlas(output_dir, sources=(source,), overwrite=force)
        refset = load_set(set_dir)
        focal = diversity_map_path(set_dir, "focal")
        if force or not focal.exists():
            write_diversity_map(refset.maps, "focal", set_dir)

        size_mb = archive.size_bytes / 1e6
        print(f"[fetch ntatlas] downloading the {source} network maps ({size_mb:.0f} MB) ...")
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
        staging = output_dir / f".{source}-networkmaps"
        try:
            shutil.rmtree(staging, ignore_errors=True)
            written = _safe_extract(zip_path, staging)
            inputs = staging / INPUTS_FILENAME
            if not inputs.is_file():
                raise ReferenceSetError(
                    f"{archive.filename} has no {INPUTS_FILENAME}; re-download with --force."
                )
            check_inputs(refset, json.loads(inputs.read_text()))
            for member in written:
                if member.name != INPUTS_FILENAME:
                    member.replace(set_dir / member.name)
        finally:
            zip_path.unlink(missing_ok=True)
            shutil.rmtree(staging, ignore_errors=True)
        print(f"[fetch ntatlas] {source}: {len(refset.targets)} targets -> {set_dir}")
    return output_dir
