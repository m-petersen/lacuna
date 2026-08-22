"""Reference-map set lifecycle: build, save, and load.

``build_reference_set`` builds a :class:`~lacuna.reference.types.ReferenceMapSet`
from a directory of NIfTI maps -- the design spec's "directory of NIfTIs"
source: every ``*.nii``/``*.nii.gz`` file becomes one target, named from its
filename. Files matching the bundled NiSpace-data NT PET collection's naming
convention (downloaded via `lacuna fetch ntatlas`,
:func:`lacuna.reference.bundled.ensure_nt_collection`) additionally get their
map_id-based target name (e.g. "D1") plus system-grouping metadata -- the
bundled ``nt`` set is this generic path applied to that one directory shape,
not a separate code path. Maps are z-scored over the set's common support by
default; see :mod:`lacuna.reference.normalization` for the domain choices and
why they matter.

Persistence deviates from the ``010-nt-mapping`` port source: that branch
persisted sets via a shared ``lacuna.assets.envelope`` (AssetEnvelope)
subsystem that was never merged to ``main`` and is therefore unavailable
here. Instead, ``save_set``/``load_set`` write/read a reference-set-scoped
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
from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.normalization import (
    DEFAULT_NORMALIZE,
    apply_normalization,
    validate_normalize,
)
from lacuna.reference.types import ReferenceMapSet

logger = logging.getLogger(__name__)

PROVENANCE_FILENAME = "provenance.json"
SCHEMA_VERSION = 1

#: Normalization domain assumed for a set whose provenance predates the
#: explicit ``normalize`` key (lacuna's only behaviour at that time).
LEGACY_NORMALIZE = "own-support"

#: Build-provenance keys carried verbatim through ``save_set``/``load_set``
#: alongside the fixed schema fields. These are set *identity*, not cosmetics:
#: without them a saved bundled set cannot say which NiSpace commit it was
#: pinned to, an ROI-painted set cannot say which parcellation gave its
#: regions their voxels, and ``normalize_params`` (the per-target mean/SD the
#: normalization domain applied) is what lets a consumer invert the transform
#: and recover raw map values -- the structural product needs exactly that.
#: Absent keys are simply not written.
PROVENANCE_EXTRA_KEYS = (
    "nispace_commit",
    "collection",
    "systems",
    "target_to_map_id",
    "normalize_params",
)

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9_.+-]")
_SPACE_ENTITY_RE = re.compile(r"(?:^|_)space-([A-Za-z0-9]+)")
_NT_MAP_FILENAME_TEMPLATE = "{map_id}_space-MNI152NLin6Asym_desc-proc.nii.gz"


def _nt_convention_lookup() -> dict[str, str]:
    """filename -> map_id for every map in the bundled NT collection."""
    coll = load_collection()
    return {
        _NT_MAP_FILENAME_TEMPLATE.format(map_id=map_id): map_id
        for ids in coll["systems"].values()
        for map_id in ids
    }


def _strip_nifti_suffix(filename: str) -> str:
    """Filename stem with a trailing '.nii.gz' or '.nii' removed."""
    if filename.endswith(".nii.gz"):
        return filename[: -len(".nii.gz")]
    if filename.endswith(".nii"):
        return filename[: -len(".nii")]
    return filename


def _resolve_space(nifti_paths: list[Path], source_dir: Path, space_override: str | None) -> str:
    """Detect (or validate) the coordinate space for a directory of maps.

    If every filename carries a parseable BIDS ``space-<X>`` entity and
    they all agree, that space is used (and must match *space_override* if
    one was also given). Otherwise *space_override* is required.

    Raises
    ------
    ReferenceSetError
        On inconsistent ``space-<X>`` entities, a mismatch against
        *space_override*, or an undetectable space with no override.
    """
    detected: dict[str, str] = {}
    for path in nifti_paths:
        match = _SPACE_ENTITY_RE.search(path.name)
        if match:
            detected[path.name] = match.group(1)

    if len(detected) == len(nifti_paths):
        values = set(detected.values())
        if len(values) > 1:
            raise ReferenceSetError(
                f"Inconsistent 'space-<X>' entities across reference maps in "
                f"{source_dir}: {detected}."
            )
        space_from_names = next(iter(values))
        if space_override and space_override != space_from_names:
            raise ReferenceSetError(
                f"--space {space_override!r} does not match the space entity "
                f"'{space_from_names}' detected from filenames in {source_dir}."
            )
        return space_from_names

    if space_override:
        return space_override

    undetected = sorted(p.name for p in nifti_paths if p.name not in detected)
    raise ReferenceSetError(
        f"Cannot determine coordinate space for reference map(s) in {source_dir}: "
        f"no 'space-<X>' entity in {', '.join(undetected)}. Pass --space explicitly."
    )


def build_reference_set(
    source_dir: Path,
    *,
    name: str,
    domain: str = "custom",
    normalize: str = DEFAULT_NORMALIZE,
    space: str | None = None,
) -> ReferenceMapSet:
    """Build a reference-map set from a directory of NIfTI maps.

    Generic ingestion (design spec source #2, "directory of NIfTIs"): every
    ``*.nii``/``*.nii.gz`` file directly under *source_dir* becomes one
    target map, named from its filename (extension stripped). Files that
    additionally match the bundled NiSpace-data NT PET collection's naming
    convention (``<map_id>_space-MNI152NLin6Asym_desc-proc.nii.gz``) get the
    collection's map_id-based target name (e.g. "D1") plus system-grouping
    and target -> map_id traceability metadata; this is how the bundled
    ``nt`` set (downloaded via ``lacuna fetch ntatlas``,
    :func:`lacuna.reference.bundled.ensure_nt_collection`) is built, and it
    composes with arbitrary other files in the same directory.

    All maps must share one grid (shape + affine); a mismatched grid raises.
    They are normalized as a set over the domain given by *normalize*.

    Parameters
    ----------
    source_dir : Path
        Directory of NIfTI maps.
    name : str
        Set identity, e.g. ``"nt"``.
    domain : str
        Domain label recorded on the set. Defaults to ``"custom"``; pass
        ``"neurotransmitter"`` when building the bundled NT collection.
    normalize : {"common-support", "own-support", "none"}
        Normalization domain, recorded in the set's provenance. The default
        ``"common-support"`` z-scores every map over the intersection of all
        maps' nonzero supports -- the domain stage-1 actually regresses over
        -- so the reference level is a property of the set rather than of
        each map's field of view. See :mod:`lacuna.reference.normalization`.
    space : str, optional
        Coordinate space to record on the set. If every map's filename
        carries a parseable, mutually-consistent ``space-<X>`` BIDS entity,
        that value is used automatically and validated against *space* if
        both are present; otherwise *space* is required.

    Returns
    -------
    ReferenceMapSet
        Set keyed by target (e.g. "D1", "5HT1a", or a plain filename stem).

    Raises
    ------
    ReferenceSetError
        If no NIfTI maps are found in *source_dir*, maps do not share a
        common grid, two files resolve to the same target name, the
        coordinate space cannot be determined (see *space*), *normalize* is
        not a supported domain, or ``"common-support"`` was requested and
        the maps' supports do not intersect.
    """
    validate_normalize(normalize)
    source_dir = Path(source_dir)
    nifti_paths = sorted(
        set(source_dir.glob("*.nii.gz")) | set(source_dir.glob("*.nii")),
        key=lambda p: p.name,
    )
    if not nifti_paths:
        raise ReferenceSetError(
            f"No PET maps found in {source_dir} (directory contains no "
            "*.nii/*.nii.gz files).\n"
            "Run 'lacuna fetch ntatlas --output-dir <dir>' to download and "
            "build the bundled NT atlas, or point build_reference_set at a "
            "directory of NIfTI maps."
        )

    resolved_space = _resolve_space(nifti_paths, source_dir, space)
    nt_lookup = _nt_convention_lookup()

    raw_arrays: dict[str, np.ndarray] = {}
    target_to_map_id: dict[str, str] = {}
    reference_affine: np.ndarray | None = None
    reference_shape: tuple[int, ...] | None = None

    for path in nifti_paths:
        img = nib.load(str(path))
        if reference_affine is None:
            reference_affine = img.affine
            reference_shape = img.shape
        elif img.shape != reference_shape or not np.allclose(
            img.affine, reference_affine, atol=1e-3
        ):
            raise ReferenceSetError(
                f"Reference maps in {source_dir} do not share a common grid: "
                f"'{path.name}' has shape {img.shape} but expected "
                f"{reference_shape} (the first map's grid, from "
                f"'{nifti_paths[0].name}'). All maps in a set must share "
                "shape and affine."
            )

        map_id = nt_lookup.get(path.name)
        if map_id is not None:
            target = parse_target(map_id)
            target_to_map_id[target] = map_id
        else:
            target = _strip_nifti_suffix(path.name)

        if target in raw_arrays:
            raise ReferenceSetError(
                f"Duplicate target '{target}' in {source_dir} (from "
                f"'{path.name}'); target names are derived from filenames "
                "and must be unique."
            )
        # float32, not the get_fdata() default float64: normalizing over the
        # set's common support needs every map in memory at once, and the
        # maps are stored as float32 anyway. The domain statistics are still
        # accumulated in float64 (see _zscore_excluding_zeros).
        raw_arrays[target] = img.get_fdata(dtype=np.float32)

    processed, normalize_params = apply_normalization(
        raw_arrays, normalize, context=str(source_dir)
    )
    maps: dict[str, nib.Nifti1Image] = {
        target: nib.Nifti1Image(data.astype(np.float32), reference_affine)
        for target, data in processed.items()
    }

    voxel_sizes = np.sqrt(np.sum(reference_affine[:3, :3] ** 2, axis=0))
    resolution = float(np.mean(voxel_sizes))

    metadata: dict = {
        "normalize": normalize,
        "normalize_params": normalize_params,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {"type": "dir", "path": str(source_dir), "parcellation": None},
    }
    if target_to_map_id:
        coll = load_collection()
        loaded = set(target_to_map_id)
        systems_by_target = {
            system: [t for t in (parse_target(mid) for mid in mids) if t in loaded]
            for system, mids in coll["systems"].items()
        }
        systems_by_target = {s: ts for s, ts in systems_by_target.items() if ts}

        metadata["nispace_commit"] = coll["nispace_commit"]
        metadata["collection"] = coll["collection_name"]
        metadata["systems"] = systems_by_target
        metadata["target_to_map_id"] = target_to_map_id

    return ReferenceMapSet(
        name=name,
        maps=maps,
        space=resolved_space,
        resolution=resolution,
        domain=domain,
        metadata=metadata,
    )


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

    Build provenance is persisted in full, not summarized: the whole
    ``source`` descriptor (including an ROI-painted set's ``parcellation``)
    plus every :data:`PROVENANCE_EXTRA_KEYS` entry the set carries (the
    bundled NT collection's ``nispace_commit`` pin, ``collection`` name,
    ``systems`` grouping and ``target_to_map_id`` traceability).
    :func:`load_set` restores all of them, so a round-tripped set answers
    "where did these maps come from?" exactly as the freshly built one does.
    """
    cache_dir = Path(cache_dir)

    files: dict[str, str] = {}
    needs_files_map = False
    # ONE namespace for everything written into the directory. Patterns are
    # "<target>.nii.gz" and densities "density_<target>.nii.gz", so a target
    # literally named "density_X" collides with the DENSITY of target "X" --
    # and since densities are written second they would clobber that pattern
    # silently, making the set read back the wrong map. Checking patterns
    # only against each other cannot see that.
    filename_to_owner: dict[str, str] = {}

    def _claim(filename: str, owner: str) -> None:
        if filename in filename_to_owner:
            raise ReferenceSetError(
                f"Filename collision in {cache_dir}: {filename_to_owner[filename]} "
                f"and {owner} both write {filename!r}. Rename the target."
            )
        filename_to_owner[filename] = owner

    for target in refset.targets:
        filename = f"{_sanitize_filename(target)}.nii.gz"
        _claim(filename, f"the pattern map of {target!r}")
        if filename != f"{target}.nii.gz":
            needs_files_map = True
        files[target] = filename

    density_files: dict[str, str] = {}
    for target in refset.targets:
        if refset.density_maps.get(target) is None:
            continue
        filename = f"density_{_sanitize_filename(target)}.nii.gz"
        _claim(filename, f"the density map of {target!r}")
        density_files[target] = filename

    # Nothing is written until every name is known to be unique, so a
    # collision cannot leave a half-written directory behind.
    cache_dir.mkdir(parents=True, exist_ok=True)
    for target, filename in files.items():
        nib.save(refset.get_map(target), str(cache_dir / filename))
    for target, filename in density_files.items():
        nib.save(refset.density_maps[target], str(cache_dir / filename))

    default_source = {"type": "unknown", "path": None, "parcellation": None}
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "name": refset.name,
        "domain": refset.domain,
        "space": refset.space,
        "resolution": refset.resolution,
        "targets": list(refset.targets),
        "normalize": str(refset.metadata.get("normalize", LEGACY_NORMALIZE)),
        # The source descriptor is persisted whole, not rebuilt from a fixed
        # key list: it is what records *where the maps came from*, including
        # the parcellation identity for an ROI-painted set.
        "source": refset.metadata.get("source") or default_source,
        "lacuna_version": __version__,
    }
    for key in PROVENANCE_EXTRA_KEYS:
        if key in refset.metadata:
            provenance[key] = refset.metadata[key]
    if needs_files_map:
        provenance["files"] = files
    if density_files:
        provenance["density_files"] = density_files

    (cache_dir / PROVENANCE_FILENAME).write_text(json.dumps(provenance, indent=2))


def load_set(cache_dir: Path) -> ReferenceMapSet:
    """Load a ReferenceMapSet from *cache_dir* (a per-set directory).

    Validates the ``provenance.json`` sidecar and reconstructs an
    in-memory ReferenceMapSet with the exact target order recorded at
    save time.

    A sidecar written before the normalization domain became explicit has
    no ``normalize`` key; such a set is read as ``"own-support"`` (the only
    behaviour that existed then) and a warning is logged, because the
    reference level of its maps was set per-map by each map's field of view.

    Raises
    ------
    ReferenceSetError
        If *cache_dir* has no ``provenance.json``, the schema version is
        unsupported, or a listed map file is missing.
    """
    cache_dir = Path(cache_dir)
    prov_path = cache_dir / PROVENANCE_FILENAME

    if not prov_path.exists():
        raise ReferenceSetError(
            f"No reference-map set found at {cache_dir} " f"(missing {PROVENANCE_FILENAME})."
        )

    provenance = json.loads(prov_path.read_text())
    schema_version = provenance.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ReferenceSetError(
            f"Unsupported provenance schema_version {schema_version!r} at "
            f"{prov_path} (expected {SCHEMA_VERSION})."
        )

    targets = provenance["targets"]
    files = provenance.get("files", {t: f"{t}.nii.gz" for t in targets})

    normalize = provenance.get("normalize")
    if normalize is None:
        normalize = LEGACY_NORMALIZE
        logger.warning(
            "Reference-map set at %s has no 'normalize' key in its provenance; "
            "treating it as %r (each map standardized over its own nonzero "
            "support). Rebuild the set with 'lacuna prepare ntf --overwrite' to "
            "record its normalization domain explicitly.",
            cache_dir,
            LEGACY_NORMALIZE,
        )

    maps: dict[str, nib.Nifti1Image] = {}
    for target in targets:
        map_path = cache_dir / files[target]
        if not map_path.exists():
            raise ReferenceSetError(f"Map file missing for target '{target}': {map_path}")
        maps[target] = nib.load(str(map_path))

    density_maps = {
        target: nib.load(str(cache_dir / filename))
        for target, filename in provenance.get("density_files", {}).items()
    }

    metadata: dict = {
        "normalize": normalize,
        "source": provenance.get("source"),
        "lacuna_version": provenance.get("lacuna_version"),
    }
    for key in PROVENANCE_EXTRA_KEYS:
        if key in provenance:
            metadata[key] = provenance[key]

    return ReferenceMapSet(
        name=provenance["name"],
        maps=maps,
        space=provenance["space"],
        resolution=provenance["resolution"],
        domain=provenance["domain"],
        metadata=metadata,
        density_maps=density_maps,
    )
