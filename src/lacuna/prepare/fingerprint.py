"""Build reference-map sets and per-lens products for lesion fingerprinting.

Exposed via the ``lacuna prepare ntf`` CLI target. For each ``--reference-maps``
source, resolves a :class:`~lacuna.refmaps.types.ReferenceMapSet` (downloading
the bundled NiSpace-data neurotransmitter collection on first use, building
from a directory of NIfTI maps, or painting a ROI table onto a parcellation),
saves it under ``<output>/sets/<name>/``, then optionally builds the
functional (``--connectome-path``) and/or structural (``--tractogram-path``)
per-lens products consumed by ``lacuna run ntf``.

Normalization: ``--normalize`` sets the domain every set built by one call
is standardized over (``common-support`` by default, see
:mod:`lacuna.refmaps.normalization`) and it is recorded in each set's
``provenance.json``. Pass ``--normalize none`` for an ROI table whose values
were already summarized from normalized maps -- re-standardizing them over
the parcellation footprint re-references every target and measurably
reorders the focal and structural fingerprints.

Overwrite semantics: without ``--overwrite``, a set or product that already
exists on disk is left untouched and reported with a note rather than
failing the whole build (sets are still loaded from disk so later steps --
e.g. products -- see the complete requested set list). ``--overwrite``
rebuilds everything requested. A reused set keeps the ``--normalize`` domain
it was built with; when that differs from the domain this run asked for, a
warning says so rather than letting the mismatch pass silently.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from lacuna.assets.parcellations.loader import load_parcellation
from lacuna.refmaps.bundled import (
    BUNDLED_SET_NAMES,
    default_bundled_cache_dir,
    ensure_nt_collection,
)
from lacuna.refmaps.errors import RefmapError
from lacuna.refmaps.normalization import DEFAULT_NORMALIZE
from lacuna.refmaps.products import (
    FUNCTIONAL_PRODUCT_FILENAME,
    STRUCTURAL_PRODUCT_FILENAME,
    build_functional_product,
    build_structural_product,
)
from lacuna.refmaps.roi import build_set_from_roi_table
from lacuna.refmaps.store import PROVENANCE_FILENAME, build_reference_set, load_set, save_set
from lacuna.refmaps.types import ReferenceMapSet
from lacuna.utils.progress import format_duration, progress_bar

_CAUGHT_ERRORS = (FileExistsError, RefmapError, FileNotFoundError, ValueError, KeyError)


# ----------------------------------------------------------------------
# Source classification / naming
# ----------------------------------------------------------------------


def _classify_source(source: str) -> str:
    """Classify a ``--reference-maps`` value as ``"table"``, ``"dir"``, or ``"bundled"``."""
    if source.endswith(".tsv"):
        return "table"
    if Path(source).is_dir():
        return "dir"
    if source in BUNDLED_SET_NAMES:
        return "bundled"
    raise RefmapError(
        f"Cannot resolve reference-map source '{source}': not an existing "
        "directory, not a *.tsv table, and not a bundled set name "
        f"({', '.join(sorted(BUNDLED_SET_NAMES))})."
    )


def _default_name(source: str, kind: str) -> str:
    """Set-name default for a source: bundled -> itself; dir -> basename; table -> stem."""
    if kind == "table":
        return Path(source).stem
    if kind == "dir":
        return Path(source).name
    return source


_SLUG_RE = re.compile(r"^[A-Za-z0-9]+$")


def _validate_set_name(name: str, source: str) -> None:
    """Reject a set name that would not survive round-tripping as the BIDS
    ``refmap-<name>`` entity in ``lacuna run ntf`` output filenames.

    Only plain alphanumeric slugs are accepted: BIDS entity values cannot
    contain ``_`` (the key-value separator) or other punctuation, and a name
    like ``my_pet_maps`` would be silently truncated by filename parsing to
    ``my`` -- worse, two differently-named sets could collide into the same
    parsed entity and get silently merged downstream (e.g. in statistics
    discovery).
    """
    if not _SLUG_RE.match(name):
        raise RefmapError(
            f"Reference-map set name {name!r} (resolved from source {source!r}) "
            "is not a valid BIDS entity value: only letters and digits are "
            "allowed (no '_', '-', '.', or other punctuation), because it "
            "becomes the 'refmap-<name>' entity in 'lacuna run ntf' output "
            "filenames. Pass an explicit --set-name <NAME> (one per "
            "--reference-maps source, matched by position) to override the "
            "name derived from the source, or rename the source directory/"
            "table so its default name is already a plain slug."
        )


def _check_name_collisions(names: list[str]) -> None:
    seen: set[str] = set()
    dupes: set[str] = set()
    for name in names:
        if name in seen:
            dupes.add(name)
        seen.add(name)
    if dupes:
        raise RefmapError(
            f"Duplicate reference-map set names: {sorted(dupes)}. Sources default "
            "to a name derived from the source (bundled name, directory basename, "
            "or table stem); rename or rearrange sources to disambiguate."
        )


# ----------------------------------------------------------------------
# Parcellation resolution (for ROI-table sources)
# ----------------------------------------------------------------------


def _resolve_parcellation(spec: list[str], *, work_dir: Path) -> tuple[Path, Path, str, float]:
    """Resolve ``--parcellation`` to (image_path, labels_path, space, resolution).

    Accepts either a single bundled atlas name (resolved via the same
    registry ``load_parcellation`` uses -- its image/labels are written to
    *work_dir* so :func:`~lacuna.refmaps.roi.build_set_from_roi_table` can
    consume plain file paths, and so the ``"<id> <name>"`` label format it
    requires is guaranteed regardless of the registry's on-disk label
    format), or three explicit values ``NIFTI LABELS SPACE`` for a custom
    parcellation (resolution derived from the NIfTI's affine, mirroring
    :func:`lacuna.refmaps.store.build_reference_set`'s voxel-size calc).
    """
    if len(spec) == 1:
        name = spec[0]
        try:
            parc = load_parcellation(name)
        except KeyError as e:
            raise RefmapError(str(e)) from e
        img_path = work_dir / "parcellation.nii.gz"
        nib.save(parc.image, str(img_path))
        labels_path = work_dir / "parcellation_labels.txt"
        labels_path.write_text(
            "\n".join(f"{idx} {label}" for idx, label in sorted(parc.labels.items())) + "\n"
        )
        return img_path, labels_path, parc.metadata.space, float(parc.metadata.resolution)

    if len(spec) == 3:
        nifti, labels, space = spec
        nifti_path = Path(nifti)
        if not nifti_path.exists():
            raise RefmapError(f"--parcellation NIFTI not found: {nifti_path}")
        labels_path = Path(labels)
        if not labels_path.exists():
            raise RefmapError(f"--parcellation LABELS not found: {labels_path}")
        img = nib.load(str(nifti_path))
        voxel_sizes = np.sqrt(np.sum(np.asarray(img.affine)[:3, :3] ** 2, axis=0))
        resolution = float(np.mean(voxel_sizes))
        return nifti_path, labels_path, space, resolution

    raise RefmapError(
        "--parcellation expects either a single bundled atlas name, or three "
        f"values NIFTI LABELS SPACE (got {len(spec)} values: {spec!r})."
    )


# ----------------------------------------------------------------------
# Set building
# ----------------------------------------------------------------------


def _build_set(
    source: str,
    kind: str,
    *,
    name: str,
    normalize: str,
    parcellation: tuple[Path, Path, str, float] | None,
    space_override: str | None,
    verbose: bool,
) -> ReferenceMapSet:
    if kind == "table":
        if parcellation is None:
            raise RefmapError(
                "--parcellation is required when a --reference-maps source is a "
                f"ROI table (*.tsv): '{source}'."
            )
        parc_img, parc_labels, space, resolution = parcellation
        return build_set_from_roi_table(
            source,
            parcellation_img=parc_img,
            parcellation_labels=parc_labels,
            name=name,
            space=space,
            resolution=resolution,
            domain="custom",
            normalize=normalize,
        )

    if kind == "dir":
        # Space is detected from a 'space-<X>' filename entity when every
        # map carries a consistent one; otherwise build_reference_set
        # requires (and validates against) space_override itself, raising
        # a RefmapError naming --space when neither is available.
        return build_reference_set(
            source, name=name, domain="custom", normalize=normalize, space=space_override
        )

    # bundled
    cache_dir = default_bundled_cache_dir(name)
    if verbose:
        print(f"[prepare ntf] ensuring bundled set '{name}' is downloaded to {cache_dir} ...")
    ensure_nt_collection(cache_dir)
    # NT filenames always carry a 'space-MNI152NLin6Asym' entity, so a
    # mismatching --space errors for free via build_reference_set's own
    # space_override validation -- no separate check needed here.
    return build_reference_set(
        cache_dir,
        name=name,
        domain="neurotransmitter",
        normalize=normalize,
        space=space_override,
    )


def _warn_on_normalize_mismatch(
    name: str, set_dir: Path, existing: ReferenceMapSet, requested: str
) -> None:
    """Warn when a reused on-disk set was normalized over a different domain.

    Reusing an existing set (no ``--overwrite``) silently ignores
    ``--normalize``: the maps on disk keep whatever domain they were built
    with. That is not cosmetic -- switching between ``own-support`` and
    ``common-support`` moves the focal fingerprint by Spearman 0.855 and
    changes the top target 39% of the time (see
    ``docs/explanation/04-fingerprint-validation.md`` §4) -- so a user who
    asked for one domain and got another must be told, loudly, rather than
    silently receiving a differently-referenced fingerprint.
    """
    stored = existing.metadata.get("normalize")
    if stored is None or str(stored) == requested:
        return
    print(
        f"[prepare ntf] WARNING: set '{name}' at {set_dir} was built with "
        f"--normalize {stored!s}, but this run requested --normalize {requested}. "
        "The existing set is being REUSED AS-IS, so its maps keep the "
        f"{stored!s} domain and --normalize {requested} has no effect. "
        "Normalization domain changes which targets a fingerprint ranks "
        "highest; pass --overwrite to rebuild the set with "
        f"--normalize {requested}.",
        file=sys.stderr,
    )


# ----------------------------------------------------------------------
# Product building (overwrite-aware filtering)
# ----------------------------------------------------------------------


def _build_product_filtered(
    sets: list[ReferenceMapSet],
    output_dir: Path,
    overwrite: bool,
    *,
    product_filename: str,
    build_fn,
    label: str,
) -> None:
    """Build a product for *sets*, skipping (with a note) any already built.

    Per the all-or-nothing note in the design: rather than failing the whole
    build because ONE set's product already exists, the set list actually
    passed to *build_fn* is filtered down to only the sets missing that
    product (unless *overwrite*, which rebuilds everything).

    Emits one line per product actually built, with the elapsed time of the
    pass that produced it: these are the multi-minute-to-multi-hour steps of
    ``lacuna prepare ntf``, and a user who came back to the terminal needs to
    see what was built and what it cost without re-deriving it from
    timestamps.
    """
    if overwrite:
        to_build = sets
        skipped: list[ReferenceMapSet] = []
    else:
        to_build = []
        skipped = []
        for s in sets:
            path = output_dir / "sets" / s.name / product_filename
            (skipped if path.exists() else to_build).append(s)

    for s in skipped:
        print(
            f"[prepare ntf] {label} product for set '{s.name}' already exists; "
            "skipping (use --overwrite to rebuild)."
        )

    if not to_build:
        if skipped:
            print(f"[prepare ntf] all {label} products already exist; nothing to build.")
        return

    names = ", ".join(f"'{s.name}'" for s in to_build)
    print(f"[prepare ntf] building {label} product(s) for set(s) {names} ...")
    started = time.perf_counter()
    build_fn(to_build)
    elapsed = format_duration(time.perf_counter() - started)
    for s in to_build:
        path = output_dir / "sets" / s.name / product_filename
        print(f"[prepare ntf] built {label} product for set '{s.name}' -> {path}")
    # One shared pass produces every set's product (the connectome/tractogram
    # is read once), so the elapsed time is reported for the pass, not split
    # across sets it cannot be attributed to.
    print(f"[prepare ntf] {label} product(s) built in {elapsed}.")


# ----------------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------------


def run_prepare_fingerprint_cli(args: argparse.Namespace) -> int:
    """Entry point for ``lacuna prepare ntf``."""
    verbose = getattr(args, "verbose_count", 0) > 0
    try:
        sources = list(getattr(args, "reference_maps", None) or [])
        if not sources:
            raise RefmapError("--reference-maps is required (at least one source).")

        classified = [(src, _classify_source(src)) for src in sources]

        set_name_overrides = getattr(args, "set_name", None)
        if set_name_overrides:
            if len(set_name_overrides) != len(sources):
                raise RefmapError(
                    f"--set-name given {len(set_name_overrides)} time(s) but "
                    f"--reference-maps has {len(sources)} source(s); pass exactly "
                    "one --set-name per --reference-maps source, in the same order."
                )
            names = list(set_name_overrides)
        else:
            names = [_default_name(src, kind) for src, kind in classified]

        for name, (source, _kind) in zip(names, classified, strict=True):
            _validate_set_name(name, source)
        _check_name_collisions(names)

        normalize = getattr(args, "normalize", None) or DEFAULT_NORMALIZE
        overwrite = getattr(args, "overwrite", False)
        space_override = getattr(args, "space", None)
        output_dir = Path(args.output)

        parcellation_spec = getattr(args, "parcellation", None)
        table_present = any(kind == "table" for _, kind in classified)
        if table_present and not parcellation_spec:
            raise RefmapError(
                "--parcellation is required when a --reference-maps source is a "
                "ROI table (*.tsv)."
            )
        if space_override and all(kind == "table" for _, kind in classified):
            raise RefmapError(
                "--space is unused for table sources (their space comes from "
                "--parcellation); remove --space, or add a directory/bundled "
                "--reference-maps source."
            )

        sets: list[ReferenceMapSet] = []
        with tempfile.TemporaryDirectory(prefix="lacuna_ntf_parcellation_") as tmp:
            parcellation = None
            if parcellation_spec:
                parcellation = _resolve_parcellation(parcellation_spec, work_dir=Path(tmp))

            source_iter = progress_bar(
                list(zip(classified, names, strict=True)),
                desc="Reference-map sets",
                unit="set",
                total=len(names),
                enabled=len(names) > 1,
            )
            for (source, kind), name in source_iter:
                set_dir = output_dir / "sets" / name
                if (set_dir / PROVENANCE_FILENAME).exists() and not overwrite:
                    print(
                        f"[prepare ntf] set '{name}' already exists at {set_dir}; "
                        "skipping build (use --overwrite to rebuild)."
                    )
                    existing = load_set(set_dir)
                    _warn_on_normalize_mismatch(name, set_dir, existing, normalize)
                    sets.append(existing)
                    continue

                print(f"[prepare ntf] building base product: set '{name}' from {source} ...")
                started = time.perf_counter()
                refset = _build_set(
                    source,
                    kind,
                    name=name,
                    normalize=normalize,
                    parcellation=parcellation,
                    space_override=space_override,
                    verbose=verbose,
                )
                save_set(refset, set_dir)
                elapsed = format_duration(time.perf_counter() - started)
                print(
                    f"[prepare ntf] built base product for set '{name}' "
                    f"({len(refset.targets)} targets) in {elapsed} -> {set_dir}"
                )
                sets.append(refset)

        connectome_path = getattr(args, "connectome_path", None)
        if connectome_path:
            _build_product_filtered(
                sets,
                output_dir,
                overwrite,
                product_filename=FUNCTIONAL_PRODUCT_FILENAME,
                build_fn=lambda subset: build_functional_product(
                    subset,
                    connectome_path=connectome_path,
                    output_dir=output_dir,
                    overwrite=overwrite,
                    verbose=verbose,
                ),
                label="functional",
            )

        tractogram_path = getattr(args, "tractogram_path", None)
        if tractogram_path:
            _build_product_filtered(
                sets,
                output_dir,
                overwrite,
                product_filename=STRUCTURAL_PRODUCT_FILENAME,
                build_fn=lambda subset: build_structural_product(
                    subset,
                    tractogram_path=tractogram_path,
                    output_dir=output_dir,
                    overwrite=overwrite,
                ),
                label="structural",
            )
    except _CAUGHT_ERRORS as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0
