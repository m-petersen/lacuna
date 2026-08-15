"""Reference-map set lifecycle: build, save, and load.

Builds a neurotransmitter ReferenceMapSet from the curated representative
PET maps downloaded via `lacuna prepare fp --reference-maps nt`
(:func:`lacuna.refmaps.bundled.ensure_nt_collection`). One map per target
(no averaging across publications); maps are z-scored by default and
grouped by neurotransmitter system in metadata.

Persistence deviates from the ``010-nt-mapping`` port source: that branch
persisted sets via a shared ``lacuna.assets.envelope`` (AssetEnvelope)
subsystem that was never merged to ``main`` and is therefore unavailable
here. Instead, ``save_set``/``load_set`` write/read a refmaps-scoped
``provenance.json`` sidecar alongside the per-target NIfTI files. This is
a deliberate scope reduction, not an oversight — see the Task 0 report.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

from lacuna import __version__
from lacuna.data.ntatlas import load_collection, parse_target
from lacuna.refmaps.errors import RefmapError
from lacuna.refmaps.types import ReferenceMapSet

logger = logging.getLogger(__name__)

PROVENANCE_FILENAME = "provenance.json"
SCHEMA_VERSION = 1

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9_.+-]")


def build_reference_set(
    source_dir: Path,
    *,
    name: str,
    domain: str = "custom",
    zscore: bool = True,
) -> ReferenceMapSet:
    """Build a reference-map set from the bundled representative PET maps.

    Loads the bundled NiSpace-data collection (one recommended map per
    target) and, by default, z-scores each map (excluding zero voxels).
    System grouping (Dopamine: [D1, D23, ...]) and target -> map_id
    traceability are preserved in the set's metadata.

    Parameters
    ----------
    source_dir : Path
        Directory containing the NIfTI files downloaded by
        ``lacuna prepare fp --reference-maps nt``
        (:func:`lacuna.refmaps.bundled.ensure_nt_collection`).
    name : str
        Set identity, e.g. ``"nt"``.
    domain : str
        Domain label recorded on the set. Defaults to ``"custom"``; pass
        ``"neurotransmitter"`` when building the bundled NT collection.
    zscore : bool
        Whether to z-score each map (excluding zero voxels). Defaults to
        ``True`` per the reference-map normalization spec.

    Returns
    -------
    ReferenceMapSet
        Set keyed by target (e.g. "D1", "5HT1a").

    Raises
    ------
    RefmapError
        If no PET maps are found in *source_dir*.
    """
    source_dir = Path(source_dir)
    coll = load_collection()

    maps: dict[str, nib.Nifti1Image] = {}
    target_to_map_id: dict[str, str] = {}
    reference_affine: np.ndarray | None = None

    for map_id in (mid for ids in coll["systems"].values() for mid in ids):
        path = source_dir / f"{map_id}_space-MNI152NLin6Asym_desc-proc.nii.gz"
        if not path.exists():
            logger.warning("Missing PET map, skipping: %s", path.name)
            continue

        img = nib.load(str(path))
        if reference_affine is None:
            reference_affine = img.affine

        raw = img.get_fdata()
        processed = _zscore_excluding_zeros(raw) if zscore else raw
        target = parse_target(map_id)
        maps[target] = nib.Nifti1Image(processed.astype(np.float32), reference_affine)
        target_to_map_id[target] = map_id

    if not maps:
        raise RefmapError(
            f"No PET maps found in {source_dir}.\n"
            "Run 'lacuna prepare fp --reference-maps nt --output <dir>' to download "
            "and build the bundled collection first."
        )

    voxel_sizes = np.sqrt(np.sum(reference_affine[:3, :3] ** 2, axis=0))
    resolution = float(np.mean(voxel_sizes))

    loaded = set(maps)
    systems_by_target = {
        system: [t for t in (parse_target(mid) for mid in mids) if t in loaded]
        for system, mids in coll["systems"].items()
    }
    systems_by_target = {s: ts for s, ts in systems_by_target.items() if ts}

    return ReferenceMapSet(
        name=name,
        maps=maps,
        space="MNI152NLin6Asym",
        resolution=resolution,
        domain=domain,
        metadata={
            "nispace_commit": coll["nispace_commit"],
            "collection": coll["collection_name"],
            "systems": systems_by_target,
            "target_to_map_id": target_to_map_id,
            "zscored": zscore,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": {"type": "dir", "path": str(source_dir), "parcellation": None},
        },
    )


def _zscore_excluding_zeros(data: np.ndarray) -> np.ndarray:
    """Z-score an array, computing stats only on nonzero voxels.

    Zero voxels remain zero after z-scoring.
    """
    result = np.zeros_like(data)
    nonzero_mask = data != 0
    values = data[nonzero_mask]
    if len(values) == 0:
        return result
    mean = values.mean()
    std = values.std()
    if std == 0:
        return result
    result[nonzero_mask] = (values - mean) / std
    return result


def _sanitize_filename(target: str) -> str:
    """Sanitize a target name for safe use as a filename stem."""
    return _UNSAFE_FILENAME_CHARS.sub("_", target)


def save_set(refset: ReferenceMapSet, cache_dir: Path) -> None:
    """Save a ReferenceMapSet to disk under *cache_dir*.

    Writes one NIfTI per target directly under *cache_dir*, plus a
    ``provenance.json`` sidecar describing the set's identity, targets,
    and build provenance. Callers building the per-set cache layout
    (``<cache>/sets/<name>/``) pass that resolved directory as
    *cache_dir*.
    """
    cache_dir = Path(cache_dir)

    files: dict[str, str] = {}
    needs_files_map = False
    filename_to_target: dict[str, str] = {}
    for target in refset.targets:
        filename = f"{_sanitize_filename(target)}.nii.gz"
        if filename in filename_to_target:
            raise RefmapError(
                f"Sanitized filename collision: targets {filename_to_target[filename]!r} "
                f"and {target!r} both sanitize to {filename!r}."
            )
        filename_to_target[filename] = target
        if filename != f"{target}.nii.gz":
            needs_files_map = True
        files[target] = filename

    cache_dir.mkdir(parents=True, exist_ok=True)
    for target, filename in files.items():
        nib.save(refset.get_map(target), str(cache_dir / filename))

    default_source = {"type": "dir", "path": None, "parcellation": None}
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "name": refset.name,
        "domain": refset.domain,
        "space": refset.space,
        "resolution": refset.resolution,
        "targets": list(refset.targets),
        "zscore": bool(refset.metadata.get("zscored", False)),
        "source": refset.metadata.get("source", default_source),
        "lacuna_version": __version__,
    }
    if needs_files_map:
        provenance["files"] = files

    (cache_dir / PROVENANCE_FILENAME).write_text(json.dumps(provenance, indent=2))


def load_set(cache_dir: Path) -> ReferenceMapSet:
    """Load a ReferenceMapSet from *cache_dir* (a per-set directory).

    Validates the ``provenance.json`` sidecar and reconstructs an
    in-memory ReferenceMapSet with the exact target order recorded at
    save time.

    Raises
    ------
    RefmapError
        If *cache_dir* has no ``provenance.json``, the schema version is
        unsupported, or a listed map file is missing.
    """
    cache_dir = Path(cache_dir)
    prov_path = cache_dir / PROVENANCE_FILENAME

    if not prov_path.exists():
        raise RefmapError(
            f"No reference-map set found at {cache_dir} " f"(missing {PROVENANCE_FILENAME})."
        )

    provenance = json.loads(prov_path.read_text())
    schema_version = provenance.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise RefmapError(
            f"Unsupported provenance schema_version {schema_version!r} at "
            f"{prov_path} (expected {SCHEMA_VERSION})."
        )

    targets = provenance["targets"]
    files = provenance.get("files", {t: f"{t}.nii.gz" for t in targets})

    maps: dict[str, nib.Nifti1Image] = {}
    for target in targets:
        map_path = cache_dir / files[target]
        if not map_path.exists():
            raise RefmapError(f"Map file missing for target '{target}': {map_path}")
        maps[target] = nib.load(str(map_path))

    return ReferenceMapSet(
        name=provenance["name"],
        maps=maps,
        space=provenance["space"],
        resolution=provenance["resolution"],
        domain=provenance["domain"],
        metadata={
            "zscored": provenance.get("zscore", False),
            "source": provenance.get("source"),
            "lacuna_version": provenance.get("lacuna_version"),
        },
    )
