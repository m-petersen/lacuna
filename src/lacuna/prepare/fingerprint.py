"""Build reference-map sets and per-lens products for lesion fingerprinting.

Exposed via the ``lacuna prepare ntf`` CLI target. Resolves the
``--reference-maps`` source into a
:class:`~lacuna.refmaps.types.ReferenceMapSet` (downloading the bundled
NiSpace-data neurotransmitter collection on first use, building from a
directory of NIfTI maps, or painting a ROI table onto a parcellation), saves
it flat into ``--ntatlas-dir`` (the same atlas directory ``lacuna run ntf``
consumes), then optionally builds the functional
(``--func-connectome-path``) and/or structural (``--struct-connectome-path``)
per-lens products alongside it.

Normalization: ``--normalize`` sets the domain the atlas
is standardized over (``common-support`` by default, see
:mod:`lacuna.refmaps.normalization`) and it is recorded in the atlas's
``provenance.json``. Pass ``--normalize none`` for an ROI table whose values
were already summarized from normalized maps -- re-standardizing them over
the parcellation footprint re-references every target and measurably
reorders the focal and structural fingerprints.

Overwrite semantics: without ``--overwrite``, an atlas or product that
already exists on disk is left untouched and reported with a note rather
than failing the whole build (the atlas is still loaded from disk so later
steps -- e.g. products -- can use it). ``--overwrite`` rebuilds everything
requested. A reused atlas keeps the ``--normalize`` domain it was built
with; when that differs from the domain this run asked for, a warning says
so rather than letting the mismatch pass silently.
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
from lacuna.utils.progress import format_duration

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
            "filenames. Pass an explicit --atlas-name <NAME> to override the "
            "name derived from the source, or rename the source directory/"
            "table so its default name is already a plain slug."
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


def _build_product_if_missing(
    refset: ReferenceMapSet,
    output_dir: Path,
    overwrite: bool,
    *,
    product_filename: str,
    build_fn,
    label: str,
) -> None:
    """Build a product unless it already exists (then note the skip).

    Emits a line with the elapsed time of the build: these are the
    multi-minute-to-multi-hour steps of ``lacuna prepare ntf``, and a user
    who came back to the terminal needs to see what was built and what it
    cost without re-deriving it from timestamps.
    """
    path = output_dir / product_filename
    if path.exists() and not overwrite:
        print(
            f"[prepare ntf] {label} product already exists at {path}; "
            "skipping (use --overwrite to rebuild)."
        )
        return

    print(f"[prepare ntf] building {label} product for atlas '{refset.name}' ...")
    started = time.perf_counter()
    build_fn(refset)
    elapsed = format_duration(time.perf_counter() - started)
    print(f"[prepare ntf] built {label} product -> {path} in {elapsed}.")


def build_bundled_ntatlas(
    output_dir: str | Path,
    *,
    normalize: str = DEFAULT_NORMALIZE,
    overwrite: bool = False,
    verbose: bool = False,
) -> Path:
    """Download the bundled NT collection and build the maps-only atlas.

    The one-step path behind ``lacuna fetch ntatlas``: after it, the focal
    lens works immediately (``lacuna run ntf ... --ntatlas-dir <output>``),
    and ``lacuna prepare ntf --ntatlas-dir <output>`` adds the expensive
    connectome/tractogram products later. Fetch = network, prepare =
    compute.
    """
    output_dir = Path(output_dir)
    if (output_dir / PROVENANCE_FILENAME).exists() and not overwrite:
        print(
            f"[fetch ntatlas] atlas already exists at {output_dir}; "
            "skipping build (use --force to rebuild)."
        )
        return output_dir

    refset = _build_set(
        "nt",
        "bundled",
        name="nt",
        normalize=normalize,
        parcellation=None,
        space_override=None,
        verbose=verbose,
    )
    save_set(refset, output_dir)
    print(f"[fetch ntatlas] built atlas 'nt' ({len(refset.targets)} targets) -> {output_dir}")
    return output_dir


# ----------------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------------


def run_prepare_fingerprint_cli(args: argparse.Namespace) -> int:
    """Entry point for ``lacuna prepare ntf``.

    One atlas per invocation: ``--ntatlas-dir`` IS the atlas directory
    (provenance.json, one normalized NIfTI per target, and the optional
    per-lens products, all at the top level).
    """
    verbose = getattr(args, "verbose_count", 0) > 0
    try:
        source = getattr(args, "reference_maps", None)
        normalize = getattr(args, "normalize", None) or DEFAULT_NORMALIZE
        overwrite = getattr(args, "overwrite", False)
        space_override = getattr(args, "space", None)
        output_dir = Path(args.ntatlas_dir)

        if not source:
            # Products-only mode: --ntatlas-dir must already be a prepared atlas
            # (e.g. from `lacuna fetch ntatlas`); this invocation just adds
            # the expensive per-lens products to it. Build-mode flags are
            # rejected rather than silently ignored.
            ignored = [
                flag
                for flag, value in (
                    ("--atlas-name", getattr(args, "atlas_name", None)),
                    ("--parcellation", getattr(args, "parcellation", None)),
                    ("--space", getattr(args, "space", None)),
                )
                if value
            ]
            if ignored:
                raise RefmapError(
                    f"{', '.join(ignored)} only apply when building an atlas "
                    "from --reference-maps; without a source, --ntatlas-dir "
                    "must point at an existing atlas and these flags have "
                    "nothing to act on."
                )
            if not (output_dir / PROVENANCE_FILENAME).exists():
                raise RefmapError(
                    f"{output_dir} is not a prepared atlas (no provenance.json) "
                    "and no --reference-maps source was given. Either fetch the "
                    "bundled atlas first ('lacuna fetch ntatlas --output-dir "
                    f"{output_dir}') or pass --reference-maps <name|dir|table> "
                    "to build one here."
                )
            refset = load_set(output_dir)
            print(f"[prepare ntf] using existing atlas '{refset.name}' at {output_dir}.")
            _warn_on_normalize_mismatch(refset.name, output_dir, refset, normalize)
        else:
            kind = _classify_source(source)
            name = getattr(args, "atlas_name", None) or _default_name(source, kind)
            _validate_set_name(name, source)

            parcellation_spec = getattr(args, "parcellation", None)
            if kind == "table" and not parcellation_spec:
                raise RefmapError(
                    "--parcellation is required when the --reference-maps source is "
                    "a ROI table (*.tsv)."
                )
            if space_override and kind == "table":
                raise RefmapError(
                    "--space is unused for a table source (its space comes from "
                    "--parcellation); remove --space."
                )

            with tempfile.TemporaryDirectory(prefix="lacuna_ntf_parcellation_") as tmp:
                parcellation = None
                if parcellation_spec:
                    parcellation = _resolve_parcellation(parcellation_spec, work_dir=Path(tmp))

                if (output_dir / PROVENANCE_FILENAME).exists() and not overwrite:
                    print(
                        f"[prepare ntf] atlas '{name}' already exists at {output_dir}; "
                        "skipping build (use --overwrite to rebuild)."
                    )
                    refset = load_set(output_dir)
                    _warn_on_normalize_mismatch(refset.name, output_dir, refset, normalize)
                else:
                    print(f"[prepare ntf] building atlas '{name}' from {source} ...")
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
                    save_set(refset, output_dir)
                    elapsed = format_duration(time.perf_counter() - started)
                    print(
                        f"[prepare ntf] built atlas '{name}' "
                        f"({len(refset.targets)} targets) in {elapsed} -> {output_dir}"
                    )

        connectome_path = getattr(args, "func_connectome_path", None)
        if connectome_path:
            _build_product_if_missing(
                refset,
                output_dir,
                overwrite,
                product_filename=FUNCTIONAL_PRODUCT_FILENAME,
                build_fn=lambda rs: build_functional_product(
                    rs,
                    connectome_path=connectome_path,
                    output_dir=output_dir,
                    overwrite=overwrite,
                    verbose=verbose,
                ),
                label="functional",
            )

        tractogram_path = getattr(args, "struct_connectome_path", None)
        if tractogram_path:
            _build_product_if_missing(
                refset,
                output_dir,
                overwrite,
                product_filename=STRUCTURAL_PRODUCT_FILENAME,
                build_fn=lambda rs: build_structural_product(
                    rs,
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
