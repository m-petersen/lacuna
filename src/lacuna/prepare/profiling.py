"""Add per-lens products to a prepared neurotransmitter atlas.

Exposed via the ``lacuna prepare ntp`` CLI target -- the COMPUTE step of the
ntp pipeline. The atlas itself comes from ``lacuna fetch ntatlas`` (the
NETWORK step); this module then builds the expensive per-lens products into
the same directory: the functional stage-1 reference-timeseries product
(``--func-connectome-path``) and the structural per-streamline
endpoint-value product (``--struct-connectome-path``).

``lacuna prepare ntp`` is deliberately NT-specific and takes only
``--ntatlas-dir``: there is no atlas-building mode on this CLI. Custom
reference-map atlases (a directory of your own NIfTI maps, an ROI table
painted onto a parcellation) are built through the Python API instead
(:func:`lacuna.reference.store.build_reference_set`,
:func:`lacuna.reference.roi.build_set_from_roi_table`, then
:func:`lacuna.reference.store.save_set` into a directory ``run ntp`` can
consume).

Overwrite semantics: without ``--overwrite``, a product that already exists
on disk is left untouched and reported with a note; ``--overwrite`` rebuilds
the requested products.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from lacuna.reference.bundled import (
    default_bundled_cache_dir,
    ensure_nt_collection,
)
from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.normalization import DEFAULT_NORMALIZE
from lacuna.reference.ntatlas_archive import BUNDLED_NT_SOURCES
from lacuna.reference.products import (
    FUNCTIONAL_PRODUCT_FILENAME,
    STRUCTURAL_PRODUCT_FILENAME,
    build_functional_product,
    build_structural_product,
    diversity_map_path,
    write_diversity_map,
)
from lacuna.reference.store import PROVENANCE_FILENAME, build_reference_set, load_set, save_set
from lacuna.reference.types import ReferenceMapSet
from lacuna.utils.progress import format_duration
from lacuna.viz.ntatlas import NTATLAS_REPORT_FILENAME

_CAUGHT_ERRORS = (FileExistsError, ReferenceSetError, FileNotFoundError, ValueError, KeyError)


# ----------------------------------------------------------------------
# Product building (overwrite-aware filtering)
# ----------------------------------------------------------------------


#: What each lens's prepare step actually writes. "product" alone understated
#: it: the .h5 is what `run` consumes, but the network maps written beside it
#: are what the report and the diversity map are built from.
_PRODUCT_CONTENTS = {
    "functional": "stage-1 reference timeseries + per-target network maps",
    "structural": "per-streamline endpoint values + per-target network maps",
}


def _build_product_if_missing(
    refset: ReferenceMapSet,
    output_dir: Path,
    overwrite: bool,
    *,
    product_filename: str,
    build_fn,
    label: str,
    cli_label: str = "prepare ntp",
) -> bool:
    """Build a product unless it already exists (then note the skip).

    Returns True when the product was actually (re)built -- the caller uses
    this to decide whether the atlas report needs refreshing.

    Emits a line with the elapsed time of the build: these are the
    multi-minute-to-multi-hour steps of ``lacuna prepare ntp``/``lacuna
    prepare tf``, and a user who came back to the terminal needs to see
    what was built and what it cost without re-deriving it from
    timestamps. *cli_label* names the actual invocation (``"prepare ntp"``
    or ``"prepare tf"``) so the log line matches the command the user ran.
    """
    path = output_dir / product_filename
    if path.exists() and not overwrite:
        print(
            f"[{cli_label}] {label} product already exists at {path}; "
            "skipping (use --overwrite to rebuild)."
        )
        return False

    print(
        f"[{cli_label}] building {label} products for atlas '{refset.name}': "
        f"{_PRODUCT_CONTENTS[label]} ..."
    )
    started = time.perf_counter()
    build_fn(refset)
    elapsed = format_duration(time.perf_counter() - started)
    print(f"[{cli_label}] built {label} products -> {path.parent} in {elapsed}.")
    return True


#: The bundled gene collection that maps each PET target to its genes, so
#: the mRNA source has the same 22 targets as the PET one.
NT_GENES_COLLECTION = "nt-genes"


def _build_pet_source(output_dir: Path, *, normalize: str, verbose: bool) -> ReferenceMapSet:
    """Download the bundled PET collection and save it as the ``pet`` set."""
    cache_dir = default_bundled_cache_dir("nt")
    if verbose:
        print(f"[build ntatlas] ensuring the PET collection is downloaded to {cache_dir} ...")
    ensure_nt_collection(cache_dir)
    # NT filenames carry a 'space-MNI152NLin6Asym' entity, so the space is
    # detected (and validated) by build_reference_set itself.
    refset = build_reference_set(
        cache_dir, name="pet", domain="neurotransmitter", normalize=normalize
    )
    save_set(refset, output_dir)
    return refset


def _build_mrna_source(output_dir: Path, *, overwrite: bool) -> ReferenceMapSet:
    """Paint the NT genes from AHBA expression and save them as the ``mrna`` set."""
    from lacuna.reference.mrna import build as mrna_build
    from lacuna.reference.mrna import fetch as mrna_fetch

    inputs = mrna_fetch.ensure_mrna_inputs(output_dir, collection=None, force=overwrite)
    return mrna_build.build_mrna_set(
        inputs,
        name="mrna",
        output_dir=output_dir,
        bundled_collection=NT_GENES_COLLECTION,
        domain="neurotransmitter",
    )


def build_bundled_ntatlas(
    output_dir: str | Path,
    *,
    sources: tuple[str, ...] = BUNDLED_NT_SOURCES,
    normalize: str = DEFAULT_NORMALIZE,
    overwrite: bool = False,
    verbose: bool = False,
) -> Path:
    """Build the maps-only neurotransmitter atlas from the raw maps.

    ``<output_dir>/pet`` holds the 22 PET tracer maps (common-support
    z-scored), ``<output_dir>/mrna`` the same 22 targets painted from AHBA
    gene expression (the bundled ``nt-genes`` collection; targets without
    stable AHBA data are kept as empty, all-NaN maps so both sources share
    one axis set). Each is a complete reference set. After this the focal
    lens works immediately; ``lacuna prepare ntp --ntatlas-dir <output_dir>``
    adds the connectome products to every source.

    ``lacuna fetch ntatlas`` downloads the result of this plus the
    functional products, prepared; this is the route for rebuilding it
    (``tools/package_ntatlas.py``) or for changing how it is built.
    """
    output_dir = Path(output_dir)
    unknown = sorted(set(sources) - set(BUNDLED_NT_SOURCES))
    if unknown:
        raise ValueError(
            f"Unknown source(s) {', '.join(unknown)}; the bundled atlas offers "
            f"{', '.join(BUNDLED_NT_SOURCES)}."
        )
    for source in sources:
        set_dir = output_dir / source
        if (set_dir / PROVENANCE_FILENAME).exists() and not overwrite:
            print(
                f"[build ntatlas] {source} maps already exist at {set_dir}; "
                "skipping (pass overwrite=True to rebuild)."
            )
            continue
        if source == "pet":
            refset = _build_pet_source(set_dir, normalize=normalize, verbose=verbose)
        else:
            refset = _build_mrna_source(set_dir, overwrite=overwrite)
        print(f"[build ntatlas] built {source} maps ({len(refset.targets)} targets) -> {set_dir}")
    return output_dir


# ----------------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------------


def _structural_networkmaps(refset, output_dir: Path) -> dict:
    """The structural network maps that exist, keyed by target.

    Empty when MRtrix was unavailable at build time: the structural product
    is still usable, there is simply no voxel-space family to summarize.
    """
    import nibabel as nib

    from lacuna.reference.products import _structural_networkmap_path

    found = {}
    for target in refset.targets:
        path = _structural_networkmap_path(output_dir, target)
        if path.exists():
            found[target] = nib.load(path)
    return found


def run_prepare_profiling_cli(args: argparse.Namespace) -> int:
    """Entry point for ``lacuna prepare ntp`` / ``lacuna prepare tf``: add
    per-lens products to a prepared reference-map set.

    The reference-set directory (from ``lacuna fetch ntatlas`` / ``lacuna
    fetch mrna``, or a custom one saved via the Python API) must already
    exist; this invocation only builds the requested per-lens products
    into it. The product builders themselves
    (:func:`~lacuna.reference.products.build_functional_product`,
    :func:`~lacuna.reference.products.build_structural_product`) are
    domain-agnostic and shared unchanged between pipelines -- only the
    directory flag, the expected domain and the CLI vocabulary in error
    messages differ, and those come from the pipeline registry.

    Which pipeline is being prepared is read from ``args.prepare_target``,
    defaulting to ``"ntp"`` when absent (a bare ``Namespace`` built without
    it, as in direct/unit-level calls, prepares the original NT target).
    """
    from lacuna.reference.pipelines import (
        expand_source_choice,
        get_pipeline,
        resolve_set_dirs,
    )

    pipeline = get_pipeline(getattr(args, "prepare_target", None) or "ntp")
    dir_attr = pipeline.dir_flag.lstrip("-").replace("-", "_")
    cli_label = f"prepare {pipeline.method}"

    verbose = getattr(args, "verbose_count", 0) > 0
    try:
        overwrite = getattr(args, "overwrite", False)
        atlas_dir = Path(getattr(args, dir_attr))
        sources = expand_source_choice(pipeline, getattr(args, "source", None))
        set_dirs = resolve_set_dirs(atlas_dir, pipeline, sources)

        connectome_path = getattr(args, "func_connectome_path", None)
        tractogram_path = getattr(args, "struct_connectome_path", None)
        if not connectome_path and not tractogram_path:
            raise ReferenceSetError(
                "Nothing to prepare: pass --func-connectome-path (functional "
                "product) and/or --struct-connectome-path (structural product)."
            )

        for source, set_dir in set_dirs.items():
            label = cli_label if source is None else f"{cli_label}: {source}"
            _prepare_set(
                set_dir,
                pipeline,
                connectome_path=connectome_path,
                tractogram_path=tractogram_path,
                overwrite=overwrite,
                verbose=verbose,
                cli_label=label,
            )
    except _CAUGHT_ERRORS as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


def _prepare_set(
    output_dir: Path,
    pipeline,
    *,
    connectome_path,
    tractogram_path,
    overwrite: bool,
    verbose: bool,
    cli_label: str,
) -> None:
    """Build the requested per-lens products (and the atlas report) into one
    reference-set directory."""
    refset = load_set(output_dir)
    if refset.domain != pipeline.domain:
        raise ReferenceSetError(
            f"The atlas at {output_dir} has domain '{refset.domain}'; "
            f"'{pipeline.prepare_command}' only works with {pipeline.domain} "
            f"atlas data (from '{pipeline.fetch_command}')."
        )

    built_any = False
    # The focal diversity map needs no connectome -- its family is the
    # atlas's own target maps -- so any prepare run can write it. Cached
    # like every other product: a rerun with nothing to do does nothing.
    focal_path = diversity_map_path(output_dir, "focal")
    if overwrite or not focal_path.exists():
        written = write_diversity_map(refset.maps, "focal", output_dir)
        if written is not None:
            built_any = True
            print(f"[{cli_label}] wrote {written.name}")
    if connectome_path:
        built_any |= _build_product_if_missing(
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
            cli_label=cli_label,
        )

    if tractogram_path:
        built_any |= _build_product_if_missing(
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
            cli_label=cli_label,
        )
        # Its family exists only once the network maps do, and those need
        # MRtrix -- absent it, the structural product is still built and
        # this simply has nothing to summarize.
        structural_path = diversity_map_path(output_dir, "structural")
        if overwrite or not structural_path.exists():
            structural_maps = _structural_networkmaps(refset, output_dir)
            if structural_maps:
                written = write_diversity_map(structural_maps, "structural", output_dir)
                if written is not None:
                    print(f"[{cli_label}] wrote {written.name}")

    # Atlas report: NT map | functional network map | structural network
    # map per target, grouped by NT system. NT-specific (not yet
    # generalized to other profile pipelines); regenerated whenever
    # a product changed (or the report is missing), a fully-cached
    # rerun skips it like everything else.
    if pipeline.method == "ntp":
        report_path = output_dir / NTATLAS_REPORT_FILENAME
        if built_any or overwrite or not report_path.exists():
            from lacuna.viz.ntatlas import build_ntatlas_report

            print(f"[{cli_label}] building atlas report ...")
            started = time.perf_counter()
            build_ntatlas_report(output_dir)
            elapsed = format_duration(time.perf_counter() - started)
            print(f"[{cli_label}] built atlas report -> {report_path} in {elapsed}.")
            print(f"[{cli_label}] view it with: lacuna view {output_dir}")
        else:
            print(
                f"[{cli_label}] atlas report already exists at {report_path}; "
                "skipping (use --overwrite to rebuild)."
            )
