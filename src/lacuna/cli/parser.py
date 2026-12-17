"""
Lacuna CLI argument parser module.

This module provides the argument parser for the Lacuna CLI with a clean
subcommand-based structure:

- lacuna fetch: Download and setup connectomes
- lacuna run <analysis>: Run analyses (fd, fnm, snm, afnm)
- lacuna bidsify: Convert NIfTI files to BIDS format
- lacuna prepare: Precompute connectome-derived data products (e.g. AFNM matrices)
- lacuna collect: Aggregate results across subjects
- lacuna info: Display available resources (atlases, connectomes)

Functions:
    build_parser: Build and return the main argument parser.
"""

from __future__ import annotations

import os
from argparse import SUPPRESS, ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

#: Fetch targets shown in help. 'mrna' still parses: the gene-set workflow
#: (fetch mrna, prepare tf, run tf) is hidden until lesion transcriptome
#: profiling replaces it.
_VISIBLE_FETCH_TARGETS = (
    "gsp1000",
    "dtor985",
    "dtor985_10pct",
    "dtor985_25pct",
    "hcp1065",
    "ntatlas",
)


def _hide_subcommand(subparsers, name: str) -> None:
    """Drop *name* from a subcommand listing in help; it still parses."""
    subparsers._choices_actions = [a for a in subparsers._choices_actions if a.dest != name]


def _drop_sub(value: str) -> str:
    """Remove 'sub-' prefix from subject ID if present."""
    return value.removeprefix("sub-")


def build_parser(prog: str | None = None) -> ArgumentParser:
    """
    Build the main CLI parser with subcommands.

    Creates a parser that supports:
    - lacuna fetch: Download connectomes
    - lacuna run <analysis>: Run analyses
    - lacuna collect: Aggregate results
    - lacuna info: Show available resources

    Parameters
    ----------
    prog : str, optional
        Program name for help text. Defaults to 'lacuna'.

    Returns
    -------
    ArgumentParser
        Configured argument parser with subcommands.
    """
    from lacuna import __version__

    # Create main parser
    parser = ArgumentParser(
        prog=prog or "lacuna",
        description=f"Lacuna v{__version__}",
        formatter_class=RawDescriptionHelpFormatter,
        epilog=(
            "Commands:\n"
            "  bidsify    Convert a directory of NIfTI masks into BIDS layout\n"
            "  prepare    Precompute connectome-derived data products (e.g. AFNM matrices)\n"
            "  fetch     Download and setup connectomes for analysis\n"
            "  run       Run lesion analyses\n"
            "  collect   Aggregate results across subjects\n"
            "  info      Display available resources (atlases, connectomes)\n"
            "  tutorial  Setup tutorial data for learning Lacuna\n"
            "  check     Validate inputs and check output completeness\n"
            "  statistics  Group-level permutation statistics on outputs (MRtrix3)\n"
            "  report     Build HTML reports from outputs\n"
            "  view       Serve lacuna outputs locally and open the report in a browser\n\n"
            "Examples:\n"
            "  lacuna tutorial ./my_tutorial\n"
            "  lacuna bidsify /raw /bids --space MNI152NLin6Asym\n"
            "  lacuna fetch gsp1000 --api-key $DATAVERSE_API_KEY\n"
            "  lacuna run fd /bids /output --parcel-atlases schaefer2018parcels100networks7\n"
            "  lacuna run fnm /bids /output --connectome-path /path/to/gsp1000_batches\n"
            "  lacuna collect /output\n"
            "  lacuna info atlases\n"
            "  lacuna statistics /output fnm tmap /stats --design design.tsv --contrasts contrasts.txt\n"
            "  lacuna report /output\n"
            "  lacuna view /output\n"
        ),
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"lacuna {__version__}",
    )

    # Create subparsers
    subparsers = parser.add_subparsers(
        dest="command",
        title="commands",
        description="Use 'lacuna <command> --help' for more information.",
        metavar="<command>",
    )

    # Add subcommands
    _build_fetch_parser(subparsers)
    _build_run_parser(subparsers)
    _build_collect_parser(subparsers)
    _build_info_parser(subparsers)
    _build_bidsify_parser(subparsers)
    _build_prepare_parser(subparsers)
    _build_tutorial_parser(subparsers)
    _build_check_parser(subparsers)
    _build_statistics_parser(subparsers)
    _build_report_parser(subparsers)
    _build_view_parser(subparsers)

    return parser


def _build_fetch_parser(subparsers) -> None:
    """
    Add the fetch subcommand parser.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        Subparsers object to add fetch parser to.
    """
    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Download and setup connectomes",
        description=(
            "Download, process, and register connectomes for lesion network mapping.\n\n"
            "Available connectomes:\n"
            "  gsp1000        - GSP1000 functional connectome (~220GB download + ~100GB HDF5,\n"
            "                   ~320GB peak on disk; requires Dataverse API key)\n"
            "  dtor985        - dTOR985 structural tractogram, full (~11GB, requires Figshare API key)\n"
            "  dtor985_10pct  - dTOR985 10% subsample, ~1.2M streamlines (~1.3GB, no API key)\n"
            "  dtor985_25pct  - dTOR985 25% subsample, ~3M streamlines (~3.1GB, no API key)\n"
            "  hcp1065        - HCP1065 structural tractogram (~1.5GB, no API key required)\n"
            "  ntatlas        - Prepared neurotransmitter atlas: 22 PET and 22 mRNA maps\n"
            "                   with functional network maps (no API key; ready for\n"
            "                   'lacuna run ntp')\n\n"
            "For GSP1000, if <output-dir>/raw already contains the extracted\n"
            "sub-*/func/*finalmask files, the download is skipped and they are used\n"
            "directly (remove the raw dir to force a fresh download).\n\n"
            "Examples:\n"
            "  lacuna fetch gsp1000 --api-key $DATAVERSE_API_KEY --batches 50\n"
            "  lacuna fetch dtor985 --api-key $FIGSHARE_API_KEY --output-dir /data/connectomes\n"
            "  lacuna fetch dtor985_10pct          # smaller, no API key, ready-to-use .tck\n"
            "  lacuna fetch ntatlas --output-dir /data/ntatlas\n"
            "  lacuna fetch --list"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    # Positional argument for connectome name
    fetch_parser.add_argument(
        "connectome",
        nargs="?",
        choices=[
            "gsp1000",
            "dtor985",
            "dtor985_10pct",
            "dtor985_25pct",
            "hcp1065",
            "ntatlas",
            "mrna",
        ],
        # 'mrna' parses but is hidden until lesion transcriptome profiling
        # replaces the gene-set workflow.
        metavar="{" + ",".join(_VISIBLE_FETCH_TARGETS) + "}",
        help=(
            "Data to fetch: gsp1000 (functional connectome); dtor985 (structural "
            "tractogram, full) or its smaller subsamples dtor985_10pct / "
            "dtor985_25pct; hcp1065 (structural tractogram); ntatlas (the prepared "
            "neurotransmitter atlas, PET and mRNA, ready for "
            "'lacuna run ntp --ntatlas-dir')"
        ),
    )

    # List flag
    fetch_parser.add_argument(
        "--list",
        action="store_true",
        help="List available connectomes",
    )

    # Output options
    fetch_parser.add_argument(
        "--output-dir",
        type=Path,
        metavar="PATH",
        help="Output directory for processed files (default: ~/.cache/lacuna/connectomes/<name>)",
    )

    # Common options
    g_common = fetch_parser.add_argument_group("Common options")
    g_common.add_argument(
        "--api-key",
        type=str,
        metavar="KEY",
        help=(
            "API key for authenticated downloads.\n"
            "For GSP1000: Dataverse API key (or set DATAVERSE_API_KEY env var)\n"
            "For dTOR985: Figshare API key (or set FIGSHARE_API_KEY env var)\n"
            "Get Figshare key from: https://figshare.com/account/applications"
        ),
    )
    g_common.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files",
    )
    g_common.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive guided setup wizard",
    )
    g_common.add_argument(
        "--clean",
        action="store_true",
        help="Remove cached data for a specific connectome",
    )
    g_common.add_argument(
        "--clean-all",
        action="store_true",
        help="Remove all cached connectome data",
    )

    # GSP1000-specific options
    g_gsp = fetch_parser.add_argument_group("GSP1000 options")
    g_gsp.add_argument(
        "--batches",
        type=int,
        default=10,
        metavar="N",
        help=(
            "Number of HDF5 batch files to create. More batches = lower RAM usage.\n"
            "Recommendations: 16GB -> 100, 32GB+ -> 50. Ignored in test mode."
        ),
    )
    g_gsp.add_argument(
        "--test-mode",
        action="store_true",
        help=(
            "Download only 1 tarball (~10GB) to test the full pipeline.\n"
            "Verifies download, extraction, conversion, and registration work."
        ),
    )
    g_gsp.add_argument(
        "--skip-checksum",
        action="store_true",
        help=(
            "Skip checksum verification during download.\n"
            "Use if you get checksum mismatch errors (server metadata may be outdated)."
        ),
    )
    g_gsp.add_argument(
        "--no-keep-original",
        action="store_true",
        help="Remove original files after HDF5 conversion to save disk space",
    )

    # dTOR985-specific options (full version only)
    g_dtor = fetch_parser.add_argument_group(
        "dTOR985 (full) options",
        description="Only applies to the full 'dtor985'; the 10pct/25pct subsamples are already .tck.",
    )
    g_dtor.add_argument(
        "--no-keep-original-trk",
        action="store_true",
        help=(
            "Remove the original .trk file after conversion to .tck to save disk "
            "space. Full dtor985 only (subsamples download as .tck, nothing to remove)."
        ),
    )

    # HCP1065-specific options
    g_hcp = fetch_parser.add_argument_group("HCP1065 options")
    g_hcp.add_argument(
        "--no-keep-original-zip",
        action="store_true",
        help="Remove original .zip file and extracted tracts after merging to .tck",
    )

    # mRNA-specific options
    from lacuna.data.mrna import load_dataset

    g_mrna = fetch_parser.add_argument_group("mRNA options")
    g_mrna_target = g_mrna.add_mutually_exclusive_group()
    g_mrna_target.add_argument(
        "--collection",
        type=str,
        default=load_dataset()["default_collection"],
        metavar="NAME",
        help=SUPPRESS,  # mrna-only; hidden along with 'fetch mrna'
    )
    g_mrna_target.add_argument(
        "--collection-file",
        type=Path,
        metavar="PATH",
        help=SUPPRESS,  # mrna-only; hidden along with 'fetch mrna'
    )


def _build_run_parser(subparsers) -> None:
    """
    Add the run subcommand parser with analysis subcommands.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        Subparsers object to add run parser to.
    """
    run_parser = subparsers.add_parser(
        "run",
        help="Run lesion network mapping analyses",
        description=(
            "Run lesion network mapping analyses on BIDS datasets.\n\n"
            "Available analyses:\n"
            "  fd   (focaldamage)                          - Lesion overlap with parcellations\n"
            "  fnm  (functionalnetworkmapping)             - Functional lesion connectivity maps\n"
            "  snm  (structuralnetworkmapping)             - White matter disconnection\n"
            "  afnm (acceleratedfunctionalnetworkmapping)  - Accelerated functional LNM (M @ C)\n"
            "  ntp  (neurotransmitterprofiling)            - Neurotransmitter profiling\n\n"
            "Examples:\n"
            "  lacuna run fd /bids /output --parcel-atlases schaefer2018parcels100networks7\n"
            "  lacuna run fnm /bids /output --connectome-path /path/to/gsp1000_batches --method boes\n"
            "  lacuna run snm /bids /output --connectome-path /path/to/tractogram.tck --nprocs 4\n"
            "  lacuna run afnm /bids /output --matrix-path /path/to/gsp1000_schaefer400.tsv \\\n"
            "      --parcel-atlases schaefer2018parcels400networks17\n"
            "  lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    # Create analysis subparsers
    analysis_subparsers = run_parser.add_subparsers(
        dest="analysis",
        title="analyses",
        description="Use 'lacuna run <analysis> --help' for analysis-specific options.",
        metavar="<analysis>",
    )

    # Add analysis subcommands
    _build_rd_parser(analysis_subparsers)
    _build_fnm_parser(analysis_subparsers)
    _build_snm_parser(analysis_subparsers)
    _build_afnm_parser(analysis_subparsers)
    _build_ntp_parser(analysis_subparsers)
    _build_tf_parser(analysis_subparsers)
    _hide_subcommand(analysis_subparsers, "tf")


def _add_shared_run_arguments(parser: ArgumentParser) -> None:
    """Add arguments shared across all run subcommands."""
    # Positional arguments
    parser.add_argument(
        "bids_dir",
        type=Path,
        help=(
            "Root folder of BIDS dataset (sub-XXXXX folders at top level), "
            "OR path to a single NIfTI mask file for quick analysis"
        ),
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Output directory for derivatives",
    )

    # BIDS Filtering Options
    g_bids = parser.add_argument_group("BIDS filtering options")
    g_bids.add_argument(
        "--participant-label",
        "--participant_label",
        nargs="+",
        type=_drop_sub,
        metavar="LABEL",
        help="Subject IDs to process (without sub- prefix)",
    )
    g_bids.add_argument(
        "--session-id",
        "--session_id",
        nargs="+",
        metavar="SESSION",
        help="Session IDs to process (without ses- prefix)",
    )
    g_bids.add_argument(
        "--pattern",
        type=str,
        metavar="GLOB",
        help="Glob pattern to filter mask files (e.g., '*label-WMH*')",
    )

    # Mask Space Options
    g_space = parser.add_argument_group("Mask space options")
    g_space.add_argument(
        "--mask-space",
        type=str,
        choices=["MNI152NLin6Asym", "MNI152NLin2009cAsym"],
        metavar="SPACE",
        help=(
            "Coordinate space of input masks "
            "(MNI152NLin6Asym or MNI152NLin2009cAsym). "
            "Required if not detectable from filename or sidecar JSON."
        ),
    )

    # Other Options
    g_other = parser.add_argument_group("Other options")
    g_other.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files",
    )
    g_other.add_argument(
        "--on-empty",
        choices=["warn", "skip", "error"],
        default="warn",
        help=(
            "Behavior when a subject has an empty mask (no non-zero voxels) or "
            "no overlap with the analysis network/atlas: "
            "warn (default, process with zero-valued outputs), "
            "skip (exclude from processing), or "
            "error (raise error and halt processing)."
        ),
    )
    g_other.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Keep intermediate results in output",
    )
    g_other.add_argument(
        "--no-lesion-copy",
        action="store_true",
        help=(
            "Do not copy the input lesion mask into the derivatives "
            "(reports then need --bids-dir to show the lesion)"
        ),
    )
    g_other.add_argument(
        "-v",
        "--verbose",
        dest="verbose_count",
        action="count",
        default=0,
        help="Increase verbosity (-v=INFO, -vv=DEBUG)",
    )


def _build_rd_parser(subparsers) -> None:
    """Add the FocalDamage (rd) analysis parser."""
    rd_parser = subparsers.add_parser(
        "fd",
        aliases=["focaldamage"],
        help="Compute lesion overlap with brain parcellations",
        description=(
            "FocalDamage Analysis\n\n"
            "Computes lesion overlap with brain parcellations (atlases).\n"
            "For each parcel, calculates the percentage of voxels overlapping\n"
            "with the lesion mask.\n\n"
            "Use 'lacuna info atlases' to see available atlases.\n\n"
            "Examples:\n"
            "  lacuna run fd /bids /output\n"
            "  lacuna run fd /bids /output --parcel-atlases schaefer2018parcels100networks7\n"
            "  lacuna run fd /bids /output --parcel-atlases schaefer2018parcels400networks17 tian2020parcels32"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    # Add shared arguments
    _add_shared_run_arguments(rd_parser)

    # Performance Options
    g_perf = rd_parser.add_argument_group("Performance options")
    g_perf.add_argument(
        "--nprocs",
        type=int,
        default=-1,
        metavar="N",
        help="Number of parallel processes for subject processing (-1 for all CPUs)",
    )
    g_perf.add_argument(
        "--batch-size",
        type=int,
        default=-1,
        metavar="N",
        help=(
            "Number of subjects to process before writing outputs (-1 for all). "
            "Lower values produce incremental output and reduce peak memory."
        ),
    )

    # FocalDamage-specific options
    g_rd = rd_parser.add_argument_group("FocalDamage options")
    g_rd.add_argument(
        "--parcel-atlases",
        nargs="+",
        type=str,
        metavar="ATLAS",
        help="Atlas names to use. Use 'lacuna info atlases' to list available atlases.",
    )
    g_rd.add_argument(
        "--custom-parcellation",
        nargs=4,
        action="append",
        metavar=("NAME", "NIFTI", "LABELS", "SPACE"),
        help=(
            "Custom parcellation: a short name for output labelling, NIfTI file "
            "path, labels file path, and coordinate space (e.g., MNI152NLin6Asym). "
            "Can be specified multiple times."
        ),
    )


def _build_fnm_parser(subparsers) -> None:
    """Add the FunctionalNetworkMapping (fnm) analysis parser."""
    fnm_parser = subparsers.add_parser(
        "fnm",
        aliases=["functionalnetworkmapping"],
        help="Compute functional lesion connectivity maps",
        description=(
            "Functional Network Mapping Analysis\n\n"
            "Computes functional connectivity disruption using a normative\n"
            "functional connectome. Generates correlation, z-score, t-score,\n"
            "and p-value maps.\n\n"
            "Use 'lacuna info connectomes' to see available connectomes.\n\n"
            "Methods:\n"
            "  boes - Mean timeseries across all lesion voxels (default)\n"
            "  pini - PCA-based selection of representative voxels\n\n"
            "Examples:\n"
            "  lacuna run fnm /bids /output --connectome-path ~/.cache/lacuna/gsp1000/\n"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    # Add shared arguments
    _add_shared_run_arguments(fnm_parser)

    # Performance Options
    g_perf = fnm_parser.add_argument_group("Performance options")
    g_perf.add_argument(
        "--nprocs",
        type=int,
        default=-1,
        metavar="N",
        help="Number of parallel processes (-1 for all CPUs)",
    )
    g_perf.add_argument(
        "--batch-size",
        type=int,
        default=-1,
        metavar="N",
        help=(
            "Number of lesion masks to vectorize together (-1 for all). "
            "Controls memory usage when processing many subjects."
        ),
    )

    # FNM-specific options
    g_fnm = fnm_parser.add_argument_group("FunctionalNetworkMapping options")
    g_fnm.add_argument(
        "--connectome-path",
        type=Path,
        required=True,
        metavar="PATH",
        help="Path to HDF5 connectome file or directory of batch files (from 'lacuna fetch gsp1000')",
    )
    g_fnm.add_argument(
        "--method",
        type=str,
        choices=["boes", "pini"],
        default="boes",
        help="Timeseries extraction method (default: boes)",
    )
    g_fnm.add_argument(
        "--pini-percentile",
        type=int,
        default=20,
        metavar="N",
        help="For PINI method: PC1 loading percentile threshold (default: 20)",
    )
    g_fnm.add_argument(
        "--no-p-map",
        action="store_true",
        dest="no_p_map",
        help="Disable p-value map computation (enabled by default)",
    )
    g_fnm.add_argument(
        "--fdr-alpha",
        type=float,
        default=0.05,
        metavar="ALPHA",
        help="FDR correction alpha (default: 0.05, use 0 to disable)",
    )
    g_fnm.add_argument(
        "--t-threshold",
        type=float,
        metavar="VALUE",
        help="Create binary mask for |t| > threshold",
    )
    g_fnm.add_argument(
        "--output-resolution",
        type=int,
        choices=[1, 2],
        metavar="MM",
        help="Output resolution in mm (default: match input)",
    )
    g_fnm.add_argument(
        "--no-return-input-space",
        action="store_true",
        help="Keep outputs in connectome space (default: transform to input space)",
    )

    # Parcel aggregation for FNM outputs
    g_parcels = fnm_parser.add_argument_group("Parcel aggregation options")
    g_parcels.add_argument(
        "--parcel-atlases",
        nargs="+",
        type=str,
        metavar="ATLAS",
        help="Aggregate FNM outputs to these atlases. Use 'lacuna info atlases' to list.",
    )
    g_parcels.add_argument(
        "--custom-parcellation",
        nargs=4,
        action="append",
        metavar=("NAME", "NIFTI", "LABELS", "SPACE"),
        help=(
            "Custom parcellation: a short name for output labelling, NIfTI file "
            "path, labels file path, and coordinate space (e.g., MNI152NLin6Asym). "
            "Can be specified multiple times."
        ),
    )


def _build_snm_parser(subparsers) -> None:
    """Add the StructuralNetworkMapping (snm) analysis parser."""
    snm_parser = subparsers.add_parser(
        "snm",
        aliases=["structuralnetworkmapping"],
        help="Compute structural disconnection maps",
        description=(
            "Structural Network Mapping Analysis\n\n"
            "Computes white matter disconnection using tractography.\n"
            "Generates disconnection maps showing regions affected by\n"
            "streamline interruption through lesioned tissue.\n\n"
            "Requires MRtrix3 to be installed and in PATH.\n\n"
            "Download a tractogram with 'lacuna fetch dtor985' first.\n\n"
            "Examples:\n"
            "  lacuna run snm /bids /output --connectome-path ~/.cache/lacuna/dtor985/tractogram.tck\n"
            "  lacuna run snm /bids /output --connectome-path /data/dtor985.tck --nprocs 4"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    # Add shared arguments
    _add_shared_run_arguments(snm_parser)

    # Performance Options
    g_perf = snm_parser.add_argument_group("Performance options")
    g_perf.add_argument(
        "--nprocs",
        type=int,
        default=-1,
        metavar="N",
        help="Number of threads for MRtrix3 processing (-1 for all CPUs)",
    )
    g_perf.add_argument(
        "--batch-size",
        type=int,
        default=-1,
        metavar="N",
        help=(
            "Number of subjects to process before writing outputs (-1 for all). "
            "Lower values produce incremental output and reduce peak memory."
        ),
    )
    g_perf.add_argument(
        "-w",
        "--tmp-dir",
        dest="tmp_dir",
        type=Path,
        default=Path(os.getenv("LACUNA_TMP_DIR", "tmp")),
        metavar="PATH",
        help="Temporary directory for MRtrix3 intermediate files",
    )

    # SNM-specific options
    g_snm = snm_parser.add_argument_group("StructuralNetworkMapping options")
    g_snm.add_argument(
        "--connectome-path",
        type=Path,
        required=True,
        metavar="PATH",
        help="Path to .tck tractogram file (from 'lacuna fetch dtor985')",
    )
    g_snm.add_argument(
        "--parcel-atlases",
        nargs="+",
        type=str,
        metavar="ATLAS",
        help="Atlas name(s) for parcellation-based analyses. Use 'lacuna info atlases' to list.",
    )
    g_snm.add_argument(
        "--compute-disconnectivity-matrix",
        action="store_true",
        help="Compute disconnectivity matrices (requires --parcel-atlases or --custom-parcellation)",
    )
    g_snm.add_argument(
        "--compute-roi-disconnection",
        action="store_true",
        help="Compute per-ROI disconnection values (requires --parcel-atlases or --custom-parcellation)",
    )
    g_snm.add_argument(
        "--output-resolution",
        type=int,
        choices=[1, 2],
        default=2,
        metavar="MM",
        help="Output resolution in mm (default: 2)",
    )
    g_snm.add_argument(
        "--no-cache-tdi",
        action="store_true",
        dest="no_cache_tdi",
        help="Disable TDI caching (enabled by default)",
    )
    g_snm.add_argument(
        "--no-return-input-space",
        action="store_true",
        help="Keep outputs in connectome space (default: transform to input space)",
    )
    g_snm.add_argument(
        "--show-mrtrix-output",
        action="store_true",
        help="Display MRtrix3 command output",
    )
    g_snm.add_argument(
        "--custom-parcellation",
        nargs=4,
        action="append",
        metavar=("NAME", "NIFTI", "LABELS", "SPACE"),
        help=(
            "Custom parcellation: a short name for output labelling, NIfTI file "
            "path, labels file path, and coordinate space (e.g., MNI152NLin6Asym). "
            "Can be specified multiple times."
        ),
    )


def _build_afnm_parser(subparsers) -> None:
    """Add the AcceleratedFunctionalNetworkMapping (afnm) analysis parser."""
    afnm_parser = subparsers.add_parser(
        "afnm",
        aliases=["acceleratedfunctionalnetworkmapping"],
        help="Compute accelerated functional network maps (M @ C)",
        description=(
            "Accelerated Functional Network Mapping Analysis\n\n"
            "Accelerated lesion network mapping via matrix multiplication:\n"
            "  AFNMAP = M \u00d7 C\n"
            "where M is the lesion-by-parcel weight matrix and C is a precomputed\n"
            "group-average parcel-level functional connectivity matrix (produced by\n"
            "'lacuna prepare afnm'). Contrast with voxel-level FNM (`lacuna run fnm`).\n\n"
            "Examples:\n"
            "  lacuna run afnm /bids /output \\\n"
            "      --matrix-path /data/parcellated/GSP1000_schaefer400.tsv \\\n"
            "      --parcel-atlases schaefer2018parcels400networks17"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    _add_shared_run_arguments(afnm_parser)

    g_perf = afnm_parser.add_argument_group("Performance options")
    g_perf.add_argument(
        "--nprocs",
        type=int,
        default=-1,
        metavar="N",
        help="Number of parallel processes (-1 for all CPUs)",
    )
    g_perf.add_argument(
        "--batch-size",
        type=int,
        default=-1,
        metavar="N",
        help="Number of lesion masks to vectorize together (-1 for all).",
    )

    g_afnm = afnm_parser.add_argument_group("AcceleratedFunctionalNetworkMapping options")
    g_afnm.add_argument(
        "--matrix-path",
        type=Path,
        required=True,
        metavar="PATH",
        help=("Path to the parcel-level group FC matrix TSV (from 'lacuna prepare afnm')."),
    )
    g_afnm.add_argument(
        "--lesion-weighting",
        type=str,
        choices=["fractional", "binary", "voxel_count"],
        default="fractional",
        help=(
            "How to weight the lesion\u2192parcel row vector m: "
            "'fractional' (default, 1/n_regions_touched), 'binary' (0/1), or "
            "'voxel_count' (fraction of parcel voxels covered by the lesion)."
        ),
    )

    g_parc = afnm_parser.add_argument_group("Parcellation selection")
    g_parc.add_argument(
        "--parcel-atlases",
        nargs="+",
        type=str,
        metavar="ATLAS",
        help="Atlas name matching the parcellation used to build --matrix-path.",
    )
    g_parc.add_argument(
        "--custom-parcellation",
        nargs=4,
        action="append",
        metavar=("NAME", "NIFTI", "LABELS", "SPACE"),
        help=(
            "Custom parcellation: a short name for output labelling, NIfTI file "
            "path, labels file path, and coordinate space. Must match the "
            "parcellation used to build --matrix-path."
        ),
    )


def _build_ntp_parser(subparsers) -> None:
    """Add the Profiling (ntp) analysis parser."""
    ntp_parser = subparsers.add_parser(
        "ntp",
        aliases=["neurotransmitterprofiling"],
        help="Relate lesions to reference-map sets (focal/structural/functional lenses)",
        description=(
            "Neurotransmitter Profiling Analysis\n\n"
            "Relates a lesion to the neurotransmitter reference-map set prepared\n"
            "under --ntatlas-dir through up to three lenses: focal overlap,\n"
            "structural streamline endpoint-product weights, and per-target\n"
            "the per-target functional network maps built at prepare time. Every target is\n"
            "scored independently at every stage (univariate; Lawn et al. 2026).\n\n"
            "The atlas holds the same targets from two sources: PET tracer maps\n"
            "(pet/) and AHBA gene expression (mrna/). --source picks which to\n"
            "score (default: pet); 'both' writes one profile per source, named\n"
            "by a source- entity. Per-lens products must be prepared first with\n"
            "'lacuna prepare ntp'.\n\n"
            "Note: the three lenses agree on profile SHAPE (which targets rank\n"
            "high/low for a given lesion) but their MAGNITUDES are not comparable --\n"
            "each lens's scale is set by a different mechanism. Standardize each\n"
            "lens's profile within lesion before combining lenses in downstream\n"
            "models.\n\n"
            "Examples:\n"
            "  lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas\n"
            "  lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas --source both\n"
            "  lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas --lenses focal\n"
            "  lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas \\\n"
            "      --normalize-targets zscore\n"
            "  lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas \\\n"
            "      --lenses structural --struct-connectome-path /path/to/tractogram.tck"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    _add_profiling_run_arguments(
        ntp_parser,
        dir_flag="--ntatlas-dir",
        dir_help=(
            "The neurotransmitter atlas from 'lacuna fetch ntatlas' (and "
            "'lacuna prepare ntp'): one subdirectory per source, each holding "
            "provenance.json, target maps and per-lens products. A custom atlas "
            "saved as a single set (provenance.json at the top) works too."
        ),
        products_source="--ntatlas-dir",
        sources=("pet", "mrna"),
    )


def _build_tf_parser(subparsers) -> None:
    """Add the Transcriptome (tf) analysis parser."""
    tf_parser = subparsers.add_parser(
        "tf",
        help="Relate lesions to gene-set expression (focal/structural/functional lenses)",
        description=(
            "Transcriptomic Profiling Analysis\n\n"
            "Relates a lesion to the gene-set reference-map set prepared under\n"
            "--mrna-dir through up to three lenses: focal overlap, structural\n"
            "streamline endpoint-product weights, and the per-target functional\n"
            "correlation against a normative connectome. Every target is scored\n"
            "independently at every stage (univariate; Lawn et al. 2026).\n\n"
            "The reference-map set and its per-lens products must be prepared first\n"
            "with 'lacuna prepare tf' (the set itself comes from 'lacuna fetch\n"
            "mrna'). This command scores whatever set is present under --mrna-dir\n"
            "(one gene-set collection per directory).\n\n"
            "Note: the three lenses agree on profile SHAPE (which targets rank\n"
            "high/low for a given lesion) but their MAGNITUDES are not comparable --\n"
            "each lens's scale is set by a different mechanism. Standardize each\n"
            "lens's profile within lesion before combining lenses in downstream\n"
            "models.\n\n"
            "Examples:\n"
            "  lacuna run tf /bids /output --mrna-dir /data/mrna_SynGO\n"
            "  lacuna run tf /bids /output --mrna-dir /data/mrna_SynGO --lenses focal\n"
            "  lacuna run tf /bids /output --mrna-dir /data/mrna_SynGO \\\n"
            "      --normalize-targets zscore\n"
            "  lacuna run tf /bids /output --mrna-dir /data/mrna_SynGO \\\n"
            "      --lenses structural --struct-connectome-path /path/to/tractogram.tck"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    _add_profiling_run_arguments(
        tf_parser,
        dir_flag="--mrna-dir",
        dir_help=(
            "A 'lacuna prepare tf' output directory: the prepared gene-set "
            "collection itself (provenance.json, target maps, per-lens "
            "products), built from 'lacuna fetch mrna'."
        ),
        products_source="--mrna-dir",
    )


def _add_profiling_run_arguments(
    parser: ArgumentParser,
    *,
    dir_flag: str,
    dir_help: str,
    products_source: str,
    sources: tuple[str, ...] = (),
) -> None:
    """Add the run-time options shared by every profile pipeline.

    ``ntp`` and ``tf`` differ only in the reference-set directory flag (and
    its help text); every other option -- lenses, per-lens scoring
    aggregates, target normalization, connectome/tractogram paths -- is
    identical, so it is built once here rather than copy-pasted per
    pipeline (a second copy would drift).

    Parameters
    ----------
    dir_flag : str
        The pipeline's reference-set directory flag, e.g. ``"--ntatlas-dir"``.
        argparse derives the destination attribute from it automatically
        (``--ntatlas-dir`` -> ``ntatlas_dir``, ``--mrna-dir`` -> ``mrna_dir``).
    dir_help : str
        Help text for *dir_flag*, naming the pipeline-specific ``prepare``
        and ``fetch`` commands.
    products_source : str
        The same flag, referenced from the generic per-lens option help
        text below (e.g. "the products available under --ntatlas-dir").
    sources : tuple of str
        The pipeline's alternative map sources (ntp: pet, mrna). When
        given, adds ``--source`` defaulting to the first one.
    """
    _add_shared_run_arguments(parser)

    g_perf = parser.add_argument_group("Performance options")
    g_perf.add_argument(
        "--nprocs",
        type=int,
        default=-1,
        metavar="N",
        help="Number of parallel processes (-1 for all CPUs)",
    )
    g_perf.add_argument(
        "--batch-size",
        type=int,
        default=-1,
        metavar="N",
        help=(
            "Number of subjects to process before writing outputs (-1 for all). "
            "Lower values produce incremental output and reduce peak memory."
        ),
    )

    g_fp = parser.add_argument_group("Profiling options")
    g_fp.add_argument(
        dir_flag,
        type=Path,
        required=True,
        metavar="PATH",
        help=dir_help,
    )
    if sources:
        g_fp.add_argument(
            "--source",
            choices=[*sources, "both"],
            default=sources[0],
            help=(
                f"Which maps to score: {', '.join(sources)}, or 'both' for one "
                f"profile per source. Default: %(default)s."
            ),
        )
    g_fp.add_argument(
        "--lenses",
        nargs="+",
        choices=["focal", "structural", "functional"],
        metavar="LENS",
        help=(
            f"Lenses to compute (default: auto-select per set from the products "
            f"available under {products_source})."
        ),
    )
    g_fp.add_argument(
        "--structural-score",
        choices=[
            "mean",
            "share",
            "shareleft",
            "shareright",
            "shareinter",
            "diversity",
            "all",
        ],
        default="mean",
        help=(
            "Which structural aggregate to write. Each is its own "
            "element/value file, named by a desc entity. 'mean' (default): "
            "the per-streamline mean weight over the interrupted streamlines "
            "-- size-independent, what KIND of streamlines were cut. 'share': "
            "the fraction of the tractogram's total weight for that target "
            "carried by them -- size-coupled, HOW MUCH of the target's "
            "connectivity was cut. 'diversity': a one-row table holding the "
            "mean effective number of co-present targets under the lesion, "
            "read from the structural diversity map. 'shareleft'/'shareright'/"
            "'shareinter': the share restricted to streamlines with both "
            "endpoints in one hemisphere, or one in each. Three categories, "
            "not two, because a streamline has two endpoints -- 16.8%% of the "
            "dTOR tractogram is interhemispheric, too many to drop and "
            "impossible to count on both sides without the shares summing "
            "past the whole. 'all' writes every aggregate."
        ),
    )
    g_fp.add_argument(
        "--functional-score",
        choices=["mean", "share", "shareleft", "shareright", "diversity", "all"],
        default="mean",
        help=(
            "Which functional aggregate to write. Each is its own "
            "element/value file, named by a desc entity. The lens reads the "
            "prepared per-target network maps, so no connectome is needed at "
            "run time. 'mean' (default): the in-lesion mean -- "
            "size-independent, the profile shape. 'share': the fraction "
            "of the target's whole-map positive mass inside the lesion -- "
            "size-coupled; its denominator is the target's positive-coupling "
            "footprint under the connectome used at PREPARE time, not a "
            "receptor pool. 'shareleft'/'shareright': the same fraction "
            "normalized WITHIN each hemisphere, so the two sides are "
            "comparable despite the maps not being symmetric. 'diversity': a "
            "one-row table holding the mean effective number of co-present "
            "networks under the lesion -- a placement statistic with no "
            "target axis, kept in its own file so it never joins the "
            "profile's tested vector. 'all' writes every aggregate."
        ),
    )
    g_fp.add_argument(
        "--focal-score",
        choices=[
            "mean",
            "share",
            "shareleft",
            "shareright",
            "diversity",
            "all",
        ],
        default="mean",
        help=(
            "Which focal aggregate to write. Each is its own element/value "
            "file, named by a desc entity. 'mean' (default): the in-lesion "
            "mean of the PATTERN -- size-independent, the profile shape. "
            "'share': the fraction of the target's total DENSITY inside the "
            "lesion -- size-coupled, and on tracer maps literally the "
            "fraction of that target's binding the lesion covers. Share is "
            "taken on the density because a sum needs a non-negative "
            "quantity with a real total, so it needs a set whose densities "
            "are recoverable. 'diversity': a one-row table holding the mean "
            "effective number of co-present targets under the lesion. Note it "
            "correlates r = +0.56 with a gray-matter prior, so about a third "
            "of it is how much gray matter the lesion covers. "
            "'shareleft'/'shareright': the same fraction normalized WITHIN "
            "each hemisphere, so the two sides stay comparable even though "
            "the maps are not symmetric. 'all' writes every aggregate."
        ),
    )
    g_fp.add_argument(
        "--normalize-targets",
        choices=["none", "demean", "zscore"],
        default="none",
        help=(
            "Normalize each subject's profile ACROSS its targets, for every "
            "lens. 'demean': subtract that subject's mean over targets. "
            "'zscore': also divide by their standard deviation. Both drop the "
            "overall magnitude of the profile -- which mostly tracks lesion "
            "size -- leaving its SHAPE: which targets stand out relative to the "
            "subject's own profile. Default: none (raw scores). The mode is not "
            "part of the filename, so write runs that differ only in it to "
            "different --output-dir."
        ),
    )
    g_fp.add_argument(
        "--struct-connectome-path",
        dest="struct_connectome_path",
        type=Path,
        metavar="PATH",
        help=(
            "Structural connectome tractogram (.tck) for the structural lens. "
            "Must be the same tractogram the structural product was built from."
        ),
    )


def _build_collect_parser(subparsers) -> None:
    """
    Add the collect subcommand parser.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        Subparsers object to add collect parser to.
    """
    collect_parser = subparsers.add_parser(
        "collect",
        help="Aggregate per-subject element tables across subjects",
        description=(
            "Aggregate subject-level element tables into group-level tables:\n"
            "one row per subject, one column per element.\n\n"
            "Scans a derivatives directory for *_parcelstats.tsv (atlas parcels)\n"
            "and *_profile.tsv (ntp reference-map targets) and combines each\n"
            "output type into its own group-level TSV.\n\n"
            "Examples:\n"
            "  lacuna collect /output\n"
            "  lacuna collect /output --analysis ntp\n"
            "  lacuna collect /output --pattern '*lens-focal*'\n"
            "  lacuna collect /output --output-dir /results --pattern '*acuteinfarct*'"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    # Positional arguments
    collect_parser.add_argument(
        "derivatives_dir",
        type=Path,
        help="Directory containing BIDS derivatives to aggregate (e.g., lacuna run output)",
    )
    collect_parser.add_argument(
        "--list",
        action="store_true",
        help=(
            "Show what WOULD be collected and exit, writing nothing: one row "
            "per output type with its subject count and the group table it "
            "would produce, and a warning naming any subjects an output type "
            "is missing. Narrow a real run with --pattern."
        ),
    )

    # Filtering options
    g_filter = collect_parser.add_argument_group("Filtering options")
    g_filter.add_argument(
        "--analysis",
        type=str,
        metavar="ANALYSIS",
        help=(
            "Only aggregate one analysis's outputs (fd, fnm, snm, afnm, ntp). "
            "Matched against the method entity in the filename"
        ),
    )
    g_filter.add_argument(
        "--label",
        type=str,
        metavar="LABEL",
        help="Only aggregate files carrying this mask label (e.g. lesion, WMH)",
    )
    g_filter.add_argument(
        "--pattern",
        type=str,
        metavar="GLOB",
        help=(
            "Glob pattern to filter the files (e.g., '*acuteinfarct*', "
            "'*lens-focal*'). Matched against both *_parcelstats.tsv and "
            "*_profile.tsv unless the pattern names one of them"
        ),
    )

    # Output options
    g_output = collect_parser.add_argument_group("Output options")
    g_output.add_argument(
        "--output-dir",
        type=Path,
        metavar="DIR",
        help="Directory for group-level TSV files (default: same as derivatives_dir)",
    )
    g_output.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing group files",
    )
    g_output.add_argument(
        "-v",
        "--verbose",
        dest="verbose_count",
        action="count",
        default=0,
        help="Increase verbosity (-v=INFO, -vv=DEBUG)",
    )


def _build_info_parser(subparsers) -> None:
    """
    Add the info subcommand parser.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        Subparsers object to add info parser to.
    """
    info_parser = subparsers.add_parser(
        "info",
        help="Display available resources (atlases, connectomes)",
        description=(
            "Display detailed information about available resources.\n\n"
            "Topics:\n"
            "  atlases     - Available brain parcellations (atlases)\n"
            "  connectomes - Registered connectomes (functional and structural)\n"
            "  licenses    - Licenses of the bundled and downloaded datasets\n\n"
            "Examples:\n"
            "  lacuna info atlases\n"
            "  lacuna info connectomes\n"
            "  lacuna info licenses"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    info_parser.add_argument(
        "topic",
        choices=["atlases", "connectomes", "licenses"],
        help="Topic to display information about",
    )


def _build_bidsify_parser(subparsers) -> None:
    """Add the top-level `bidsify` subcommand parser."""
    bidsify_parser = subparsers.add_parser(
        "bidsify",
        help="Convert NIfTI files to BIDS format",
        description=(
            "Convert a directory of NIfTI mask files to BIDS format.\n\n"
            "Input filenames become subject IDs (special characters removed).\n"
            "For example: patient_001.nii.gz -> sub-patient001/\n\n"
            "Examples:\n"
            "  lacuna bidsify /raw/masks /bids --space MNI152NLin6Asym\n"
            "  lacuna bidsify /raw /bids --space MNI152NLin6Asym --session 01 --label lesion\n"
            "  lacuna bidsify ./masks ./bids_masks --space MNI152NLin2009cAsym"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    bidsify_parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing NIfTI mask files (.nii or .nii.gz)",
    )
    bidsify_parser.add_argument(
        "output_dir",
        type=Path,
        help="Output directory for BIDS dataset",
    )

    bidsify_parser.add_argument(
        "--space",
        "-s",
        type=str,
        required=True,
        choices=["MNI152NLin6Asym", "MNI152NLin2009cAsym"],
        help="Coordinate space of the masks (MNI152NLin6Asym or MNI152NLin2009cAsym)",
    )

    g_opts = bidsify_parser.add_argument_group("Optional BIDS entities")
    g_opts.add_argument(
        "--session",
        "-ses",
        type=str,
        metavar="LABEL",
        help="Session label (e.g., '01', 'baseline'). Creates ses-<label> subdirectory.",
    )
    g_opts.add_argument(
        "--label",
        "-l",
        type=str,
        metavar="NAME",
        help="Label for the mask entity (e.g., 'lesion', 'tumor')",
    )

    g_other = bidsify_parser.add_argument_group("Other options")
    g_other.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print progress messages",
    )


def _add_prepare_afnm_args(p) -> None:
    """Add the inputs/parcellation/options arguments for the afnm target."""
    g_io = p.add_argument_group("Inputs / outputs")
    g_io.add_argument(
        "--connectome-path",
        type=Path,
        required=True,
        metavar="PATH",
        help="Path to the whole-brain functional connectome (voxelwise HDF5 file or directory).",
    )
    g_io.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        metavar="DIR",
        help="Output directory for the parcellated matrix (TSV + JSON sidecar).",
    )

    g_parc = p.add_argument_group("Parcellation selection")
    g_parc.add_argument(
        "--parcel-atlases",
        nargs="+",
        type=str,
        metavar="ATLAS",
        help="Atlas names to use. Use 'lacuna info atlases' to list available atlases.",
    )
    g_parc.add_argument(
        "--custom-parcellation",
        nargs=4,
        action="append",
        metavar=("NAME", "NIFTI", "LABELS", "SPACE"),
        help=(
            "Custom parcellation: a short name for output labelling, NIfTI file "
            "path, labels file path, and coordinate space (e.g., MNI152NLin6Asym). "
            "Can be specified multiple times."
        ),
    )

    g_other = p.add_argument_group("Other options")
    g_other.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    g_other.add_argument(
        "-v",
        "--verbose",
        dest="verbose_count",
        action="count",
        default=0,
        help="Increase verbosity (-v=INFO, -vv=DEBUG).",
    )


def _add_prepare_profiling_args(
    p, *, dir_flag: str, dir_help: str, sources: tuple[str, ...] = ()
) -> None:
    """Add the inputs/options arguments shared by every profile
    pipeline's ``prepare`` target (``ntp``, ``tf``).

    Only the reference-set directory flag (and its help text) differs
    between pipelines; the connectome/tractogram inputs and other options
    are identical, so they are built once here rather than copy-pasted per
    pipeline (a second copy would drift).
    """
    g_io = p.add_argument_group("Inputs / outputs")
    g_io.add_argument(
        dir_flag,
        type=Path,
        required=True,
        metavar="DIR",
        help=dir_help,
    )
    if sources:
        g_io.add_argument(
            "--source",
            choices=[*sources, "both"],
            default=None,
            help=(
                "Which source's maps to prepare. Default: every source present "
                "under the atlas directory."
            ),
        )
    g_io.add_argument(
        "--func-connectome-path",
        dest="func_connectome_path",
        type=Path,
        metavar="PATH",
        help=(
            "Path to a whole-brain functional connectome (voxelwise HDF5 file or "
            "directory, from 'lacuna fetch gsp1000'). When given, builds the "
            "stage-1 reference timeseries product."
        ),
    )
    g_io.add_argument(
        "--struct-connectome-path",
        dest="struct_connectome_path",
        type=Path,
        metavar="PATH",
        help=(
            "Path to a structural connectome tractogram (.tck, from "
            "'lacuna fetch dtor985'). When given, builds the per-streamline "
            "endpoint-value product."
        ),
    )

    g_other = p.add_argument_group("Other options")
    g_other.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing products instead of skipping them.",
    )
    g_other.add_argument(
        "-v",
        "--verbose",
        dest="verbose_count",
        action="count",
        default=0,
        help="Increase verbosity (-v=INFO, -vv=DEBUG).",
    )


def _build_prepare_parser(subparsers) -> None:
    """Add the top-level `prepare` subcommand parser.

    ``lacuna prepare <analysis>`` precomputes the non-subject-specific data
    product a given analysis consumes. Targets are named after the analysis
    they prepare for (mirroring ``lacuna run``); currently ``afnm``, ``ntp``
    and ``tf``.
    """
    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Precompute analysis inputs (e.g. the AFNM connectivity matrix)",
        description=(
            "Precompute the non-subject-specific data product an analysis consumes.\n"
            "Targets are named after the analysis they prepare for.\n\n"
            "Targets:\n"
            "  afnm - Reduce a functional connectome to a parcel-level N×N\n"
            "         ConnectivityMatrix (the --matrix-path input to 'lacuna run afnm').\n"
            "  ntp  - Add per-lens products to a neurotransmitter atlas\n"
            "         (the --ntatlas-dir input to 'lacuna run ntp').\n\n"
            "Examples:\n"
            "  lacuna prepare afnm --connectome-path ~/.cache/lacuna/gsp1000/ \\\n"
            "      --parcel-atlases schaefer2018parcels400networks17 \\\n"
            "      --output /data/parcellated/\n"
            "  lacuna prepare ntp --ntatlas-dir /data/ntatlas/ --func-connectome-path ..."
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    prepare_subparsers = prepare_parser.add_subparsers(
        dest="prepare_target",
        title="targets",
        description="Use 'lacuna prepare <target> --help' for more information.",
        metavar="<target>",
    )

    prepare_afnm = prepare_subparsers.add_parser(
        "afnm",
        help="Build the parcel-level connectivity matrix for accelerated FNM",
        description=(
            "Reduce a voxelwise functional connectome (HDF5, same format as\n"
            "'lacuna run fnm') to a parcel-level N×N ConnectivityMatrix — the\n"
            "--matrix-path input for 'lacuna run afnm'.\n\n"
            "Output is a BIDS-style TSV + JSON sidecar ConnectivityMatrix written\n"
            "under the output directory. Each selected parcellation produces its\n"
            "own file.\n\n"
            "Example:\n"
            "  lacuna prepare afnm --connectome-path ~/.cache/lacuna/gsp1000/ \\\n"
            "      --parcel-atlases schaefer2018parcels400networks17 \\\n"
            "      --output /data/parcellated/"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    _add_prepare_afnm_args(prepare_afnm)

    prepare_ntp = prepare_subparsers.add_parser(
        "ntp",
        help="Add per-lens products to a neurotransmitter atlas",
        description=(
            "Precompute the per-lens products 'lacuna run ntp' consumes, into "
            "a neurotransmitter atlas: a structural per-streamline "
            "endpoint-value product (--struct-connectome-path) and a functional "
            "stage-1 reference-timeseries product (--func-connectome-path). "
            "The atlas from 'lacuna fetch ntatlas' already has the functional "
            "products, so it only needs the structural one, built from the "
            "tractogram you will run with.\n\n"
            "Examples:\n"
            "  lacuna fetch ntatlas --output-dir /data/ntatlas/\n"
            "  lacuna prepare ntp --ntatlas-dir /data/ntatlas/ \\\n"
            "      --struct-connectome-path ~/.cache/lacuna/connectomes/dtor985_10pct/dtor985_10pct.tck"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    _add_prepare_profiling_args(
        prepare_ntp,
        dir_flag="--ntatlas-dir",
        dir_help=(
            "A prepared neurotransmitter atlas directory (from "
            "'lacuna fetch ntatlas') -- the same one 'lacuna run ntp' "
            "consumes. Products and network maps are written into each "
            "source subdirectory (pet/, mrna/), next to its provenance.json "
            "and target maps."
        ),
        sources=("pet", "mrna"),
    )

    prepare_tf = prepare_subparsers.add_parser(
        "tf",
        help="Add per-lens products to a gene-set reference collection",
        description=(
            "Precompute the per-lens products 'lacuna run tf' consumes, into "
            "a prepared gene-set collection (from 'lacuna fetch mrna'): "
            "a functional stage-1 reference-timeseries product "
            "(--func-connectome-path) and a structural per-streamline "
            "endpoint-value product (--struct-connectome-path). Fetch is the "
            "network step; this is the compute step.\n\n"
            "Examples:\n"
            "  lacuna fetch mrna --output-dir /data/mrna_SynGO\n"
            "  lacuna prepare tf --mrna-dir /data/mrna_SynGO \\\n"
            "      --func-connectome-path ~/.cache/lacuna/gsp1000/ \\\n"
            "      --struct-connectome-path ~/.cache/lacuna/dtor985/dtor985.tck"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    _hide_subcommand(prepare_subparsers, "tf")
    _add_prepare_profiling_args(
        prepare_tf,
        dir_flag="--mrna-dir",
        dir_help=(
            "A prepared gene-set collection directory (from "
            "'lacuna fetch mrna') -- the same one 'lacuna run tf' "
            "consumes. Products are written flat into it, next to the "
            "collection's provenance.json and target maps."
        ),
    )


def _build_tutorial_parser(subparsers) -> None:
    """
    Add the tutorial subcommand parser.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        Subparsers object to add tutorial parser to.
    """
    tutorial_parser = subparsers.add_parser(
        "tutorial",
        help="Setup tutorial data for learning Lacuna",
        description=(
            "Copy the bundled tutorial dataset to a directory.\n\n"
            "The tutorial dataset includes:\n"
            "  - 3 synthetic subjects (sub-01, sub-02, sub-03)\n"
            "  - Binary lesion masks in MNI152NLin6Asym space\n"
            "  - BIDS-compliant structure ready for analysis\n\n"
            "Use --raw to output a flat directory of NIfTI mask files\n"
            "(named by subject ID) instead of the BIDS structure.\n"
            "This is useful for demonstrating the bidsify workflow:\n"
            "  lacuna tutorial -> lacuna bidsify -> lacuna fetch -> lacuna run\n\n"
            "Examples:\n"
            "  lacuna tutorial ./my_tutorial\n"
            "  lacuna tutorial /data/lacuna_tutorial --force\n"
            "  lacuna tutorial ./raw_masks --raw"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    # Optional positional argument for output directory
    tutorial_parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        help="Output directory for tutorial data (default: ./lacuna_tutorial)",
    )

    # Options
    tutorial_parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Overwrite existing directory if it exists",
    )

    tutorial_parser.add_argument(
        "--raw",
        action="store_true",
        help=(
            "Output raw NIfTI mask files in a flat directory (no BIDS structure). "
            "Use this to practice the bidsify workflow."
        ),
    )


def _add_shared_check_arguments(parser: ArgumentParser) -> None:
    """Add arguments shared by all check analysis subcommands."""
    parser.add_argument(
        "bids_dir",
        type=Path,
        help="Root folder of BIDS dataset (sub-XXXXX folders at top level)",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Output directory to check for existing results",
    )

    g_bids = parser.add_argument_group("BIDS filtering options")
    g_bids.add_argument(
        "--participant-label",
        "--participant_label",
        nargs="+",
        type=_drop_sub,
        metavar="LABEL",
        help="Subject IDs to check (without sub- prefix)",
    )
    g_bids.add_argument(
        "--session-id",
        "--session_id",
        nargs="+",
        metavar="SESSION",
        help="Session IDs to check (without ses- prefix)",
    )
    g_bids.add_argument(
        "--pattern",
        type=str,
        metavar="GLOB",
        help="Glob pattern to filter mask files (e.g., '*label-WMH*')",
    )
    g_bids.add_argument(
        "--mask-space",
        type=str,
        choices=["MNI152NLin6Asym", "MNI152NLin2009cAsym"],
        metavar="SPACE",
        help=(
            "Coordinate space of input masks "
            "(MNI152NLin6Asym or MNI152NLin2009cAsym). "
            "Required if not detectable from filename or sidecar JSON."
        ),
    )

    g_out = parser.add_argument_group("Output options")
    g_out.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help=(
            "Suppress all output except missing/empty subject IDs (one per line). "
            "Useful for shell scripting."
        ),
    )
    g_out.add_argument(
        "--output-file",
        type=Path,
        metavar="PATH",
        help="Write missing/empty subject IDs to a file (one per line).",
    )
    g_out.add_argument(
        "--check-content",
        action="store_true",
        help=(
            "Inspect output file content to detect empty (all-zero) results. "
            "Without this flag, only file existence is checked. "
            "Adds overhead of reading sidecar JSON / TSV files."
        ),
    )


def _build_check_parser(subparsers) -> None:
    """Add the check subcommand parser."""
    check_parser = subparsers.add_parser(
        "check",
        help="Validate inputs and check output completeness",
        description=(
            "Validate input masks before a run, or check output completeness after.\n\n"
            "Use 'lacuna check input' to catch common mask issues (non-binary,\n"
            "empty, missing space) before committing to a long batch run.\n"
            "Use 'lacuna check fd|fnm|snm|afnm|ntp' to identify subjects with missing outputs.\n\n"
            "Available checks:\n"
            "  input - Validate input masks (binary, non-empty, space)\n"
            "  fd    - Check for parcelstats TSV files (FocalDamage)\n"
            "  fnm   - Check for functional rmap NIfTI files\n"
            "  snm   - Check for disconnection NIfTI files\n"
            "  afnm  - Check for accelerated functional LNM parcel outputs\n"
            "  ntp   - Check for Profiling reference-map outputs\n\n"
            "Examples:\n"
            "  lacuna check input /bids\n"
            "  lacuna check fd /bids /output\n"
            "  lacuna check fd /bids /output --parcel-atlases schaefer2018parcels400networks7\n"
            "  lacuna check fd /bids /output --output-file missing.txt\n"
            "  lacuna check fnm /bids /output --quiet\n"
            "  lacuna check snm /bids /output --participant-label 001 002"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    check_subparsers = check_parser.add_subparsers(
        dest="analysis",
        title="analyses",
        description="Use 'lacuna check <analysis> --help' for analysis-specific options.",
        metavar="<analysis>",
    )

    _build_check_input_parser(check_subparsers)
    _build_check_rd_parser(check_subparsers)
    _build_check_fnm_parser(check_subparsers)
    _build_check_snm_parser(check_subparsers)
    _build_check_afnm_parser(check_subparsers)
    _build_check_ntp_parser(check_subparsers)


def _build_check_rd_parser(subparsers) -> None:
    """Add the check fd subcommand parser."""
    rd_parser = subparsers.add_parser(
        "fd",
        aliases=["focaldamage"],
        help="Check for FocalDamage parcelstats outputs",
        description=(
            "Check which subjects have FocalDamage parcelstats TSV outputs.\n\n"
            "By default, any '*method-fd*parcelstats.tsv' file in a\n"
            "subject's output directory counts as complete. If --parcel-atlases is\n"
            "given, each named atlas is checked individually.\n\n"
            "Examples:\n"
            "  lacuna check fd /bids /output\n"
            "  lacuna check fd /bids /output --parcel-atlases schaefer2018parcels400networks7\n"
            "  lacuna check fd /bids /output --output-file missing.txt"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    _add_shared_check_arguments(rd_parser)

    g_rd = rd_parser.add_argument_group("FocalDamage options")
    g_rd.add_argument(
        "--parcel-atlases",
        nargs="+",
        type=str,
        metavar="ATLAS",
        help=(
            "Atlas name(s) to check individually. If omitted, any parcelstats "
            "TSV file counts as complete. Use 'lacuna info atlases' to list."
        ),
    )


def _build_check_fnm_parser(subparsers) -> None:
    """Add the check fnm subcommand parser."""
    fnm_parser = subparsers.add_parser(
        "fnm",
        aliases=["functionalnetworkmapping"],
        help="Check for FunctionalNetworkMapping rmap outputs",
        description=(
            "Check which subjects have FunctionalNetworkMapping rmap NIfTI outputs.\n\n"
            "A subject is considered complete if a '*method-fnm*desc-rmap*.nii.gz' file\n"
            "exists in their output directory.\n\n"
            "Examples:\n"
            "  lacuna check fnm /bids /output\n"
            "  lacuna check fnm /bids /output --quiet"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    _add_shared_check_arguments(fnm_parser)


def _build_check_snm_parser(subparsers) -> None:
    """Add the check snm subcommand parser."""
    snm_parser = subparsers.add_parser(
        "snm",
        aliases=["structuralnetworkmapping"],
        help="Check for StructuralNetworkMapping disconnection outputs",
        description=(
            "Check which subjects have StructuralNetworkMapping disconnection outputs.\n\n"
            "A subject is considered complete if a '*method-snm*desc-disconnectionpct*.nii.gz'\n"
            "file exists in their output directory.\n\n"
            "Examples:\n"
            "  lacuna check snm /bids /output\n"
            "  lacuna check snm /bids /output --output-file missing.txt"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    _add_shared_check_arguments(snm_parser)


def _build_check_afnm_parser(subparsers) -> None:
    """Add the check afnm subcommand parser."""
    afnm_parser = subparsers.add_parser(
        "afnm",
        aliases=["acceleratedfunctionalnetworkmapping"],
        help="Check for AcceleratedFunctionalNetworkMapping parcel outputs",
        description=(
            "Check which subjects have AcceleratedFunctionalNetworkMapping parcel outputs.\n\n"
            "A subject is considered complete if a '*method-afnm*parcelstats.tsv' file\n"
            "exists in their output directory.\n\n"
            "Examples:\n"
            "  lacuna check afnm /bids /output\n"
            "  lacuna check afnm /bids /output --quiet"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    _add_shared_check_arguments(afnm_parser)


def _build_check_ntp_parser(subparsers) -> None:
    """Add the check ntp subcommand parser."""
    ntp_parser = subparsers.add_parser(
        "ntp",
        aliases=["neurotransmitterprofiling"],
        help="Check for Profiling reference-map outputs",
        description=(
            "Check which subjects have Profiling (ntp) reference-map outputs.\n\n"
            "A subject is considered complete if a '*method-ntp*profile.tsv' file\n"
            "exists in their output directory.\n\n"
            "Examples:\n"
            "  lacuna check ntp /bids /output\n"
            "  lacuna check ntp /bids /output --quiet"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    _add_shared_check_arguments(ntp_parser)


def _build_check_input_parser(subparsers) -> None:
    """Add the check input subcommand parser."""
    input_parser = subparsers.add_parser(
        "input",
        help="Validate input masks before running analyses",
        description=(
            "Validate input mask files in a BIDS directory.\n\n"
            "Checks each mask for common issues that would cause analysis failures:\n"
            "  - File loadable by nibabel\n"
            "  - 3D image (not 4D or 2D)\n"
            "  - Binary (only values 0 and 1)\n"
            "  - Non-empty (at least 1 non-zero voxel)\n"
            "  - Coordinate space detectable\n"
            "  - Filename space consistent with affine\n"
            "  - Lesion not suspiciously small (<10 voxels)\n"
            "  - Consistent dimensions and spaces across dataset\n\n"
            "Examples:\n"
            "  lacuna check input /bids\n"
            "  lacuna check input /bids --mask-space MNI152NLin6Asym\n"
            "  lacuna check input /bids --output-file problems.txt"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    input_parser.add_argument(
        "bids_dir",
        type=Path,
        help="Root folder of BIDS dataset (sub-XXXXX folders at top level)",
    )

    g_bids = input_parser.add_argument_group("BIDS filtering options")
    g_bids.add_argument(
        "--participant-label",
        "--participant_label",
        nargs="+",
        type=_drop_sub,
        metavar="LABEL",
        help="Subject IDs to check (without sub- prefix)",
    )
    g_bids.add_argument(
        "--session-id",
        "--session_id",
        nargs="+",
        metavar="SESSION",
        help="Session IDs to check (without ses- prefix)",
    )
    g_bids.add_argument(
        "--pattern",
        type=str,
        metavar="GLOB",
        help="Glob pattern to filter mask files (e.g., '*label-WMH*')",
    )
    g_bids.add_argument(
        "--mask-space",
        type=str,
        choices=["MNI152NLin6Asym", "MNI152NLin2009cAsym"],
        metavar="SPACE",
        help=(
            "Coordinate space of input masks. Providing this suppresses "
            "'space not detectable' errors for files without space- in the filename."
        ),
    )

    g_out = input_parser.add_argument_group("Output options")
    g_out.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Print only paths with errors (one per line).",
    )
    g_out.add_argument(
        "--output-file",
        type=Path,
        metavar="PATH",
        help="Write paths with errors to a file (one per line).",
    )


def _build_statistics_parser(subparsers) -> None:
    """Add the top-level `statistics` subcommand parser."""
    stats_parser = subparsers.add_parser(
        "statistics",
        help="Group-level permutation statistics on lacuna outputs (MRtrix3)",
        description=(
            "Group-level statistical inference on lacuna outputs using MRtrix3\n"
            "permutation testing: cluster-based for voxel maps, element-wise for\n"
            "parcel data. The tool is chosen automatically from the feature.\n\n"
            "The design TSV selects the subjects: first column participant_id,\n"
            "optional session_id column, remaining columns are numeric covariates\n"
            "used as-is (add an intercept column of ones yourself; MRtrix does\n"
            "not add one). The contrast file is a plain MRtrix numeric matrix.\n\n"
            "<feature> is the MEASURE to test: a desc entity for voxel maps and\n"
            "parcel tables (tmap, disconnectionpct, damagepct, ...) or a lens for\n"
            "ntp/tf (focal, functional, ...). For fd/afnm parcel data the atlas\n"
            "(--atlas) says which elements the measure lives on, and only has to\n"
            "be given when one measure exists on several atlases.\n\n"
            "Run without <analysis> to list available features:\n"
            "  lacuna statistics /output\n\n"
            "Examples:\n"
            "  lacuna statistics /output fnm tmap /stats \\\n"
            "      --design design.tsv --contrasts contrasts.txt --nshuffles 5000\n"
            "  lacuna statistics /output fd damagepct /stats \\\n"
            "      --atlas schaefer2018parcels400networks17 \\\n"
            "      --design design.tsv --contrasts contrasts.txt\n"
            "  lacuna statistics /output ntp functional /stats \\\n"
            "      --design design.tsv --contrasts contrasts.txt\n"
            "  lacuna statistics /output snm disconnectionpct /stats \\\n"
            "      --design design.tsv --contrasts contrasts.txt --prepare-only"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )

    stats_parser.add_argument(
        "derivatives_dir",
        type=Path,
        help="Directory with lacuna outputs (sub-* folders at top level)",
    )
    stats_parser.add_argument(
        "analysis",
        nargs="?",
        choices=["fd", "fnm", "snm", "afnm", "ntp", "tf"],
        metavar="{fd,fnm,snm,afnm,ntp}",  # tf parses but is hidden
        help="Analysis whose outputs to test. Omit to list available features.",
    )
    stats_parser.add_argument(
        "feature",
        nargs="?",
        help=(
            "Measure to test: a desc token for voxel maps and parcel tables "
            "(e.g. tmap, disconnectionpct, damagepct) or a lens for ntp "
            "(e.g. functional). Run without <analysis> to see valid measures."
        ),
    )
    stats_parser.add_argument(
        "output_dir",
        nargs="?",
        type=Path,
        help="Output directory for the statistics scaffold and results",
    )

    g_model = stats_parser.add_argument_group("Model specification")
    g_model.add_argument(
        "--design",
        type=Path,
        metavar="TSV",
        help=(
            "Design TSV: participant_id column (subject selector), optional "
            "session_id, then numeric covariates in model order"
        ),
    )
    g_model.add_argument(
        "--contrasts",
        type=Path,
        metavar="FILE",
        help="MRtrix contrast matrix (numeric text file, one row per contrast)",
    )
    g_model.add_argument(
        "--mask",
        type=Path,
        metavar="NIFTI",
        help=(
            "Analysis mask for voxel statistics (default: bundled brain mask "
            "matching the inputs' space and grid)"
        ),
    )
    g_model.add_argument(
        "--atlas",
        type=str,
        metavar="ATLAS",
        help=(
            "Atlas the measure is defined on (parcel features: fd, afnm). "
            "Only needed when the same measure exists for several atlases"
        ),
    )
    g_model.add_argument(
        "--score",
        type=str,
        metavar="SCORE",
        help=(
            "Aggregate variant of an ntp lens to test (the desc entity, "
            "e.g. mean or share for the structural lens under "
            "--structural-score both). Only needed when a lens was exported "
            "with several variants"
        ),
    )
    g_model.add_argument(
        "--source",
        type=str,
        metavar="SOURCE",
        help=(
            "Reference-map source of an ntp profile to test (pet or mrna, the "
            "source entity). Only needed when the run used --source both"
        ),
    )

    g_stat = stats_parser.add_argument_group("Statistics options")
    g_stat.add_argument(
        "--nshuffles",
        type=int,
        metavar="N",
        help="Number of permutations (default: MRtrix default, 5000)",
    )
    g_stat.add_argument(
        "--nthreads",
        type=int,
        metavar="N",
        help="Number of threads for MRtrix3 (default: MRtrix default)",
    )
    g_stat.add_argument(
        "--threshold",
        type=float,
        metavar="VALUE",
        help=(
            "Cluster-forming threshold for standard cluster-based analysis "
            "(disables TFCE; voxel features only)"
        ),
    )
    g_stat.add_argument(
        "--extra-args",
        type=str,
        metavar="ARGS",
        help=(
            "Extra arguments passed verbatim to the MRtrix command, e.g. "
            "--extra-args '-ftests ftests.txt -errors ise'"
        ),
    )

    g_other = stats_parser.add_argument_group("Other options")
    g_other.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build the MRtrix-ready directory (with command.sh) but do not run",
    )
    g_other.add_argument(
        "--session-id",
        type=str,
        metavar="SESSION",
        help="Session to use when subjects have multiple sessions (without ses- prefix)",
    )
    g_other.add_argument(
        "--label",
        type=str,
        metavar="LABEL",
        help="Mask label to use when subjects have multiple labels (e.g. wmh)",
    )
    g_other.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild an existing scaffold and overwrite existing MRtrix outputs",
    )
    g_other.add_argument(
        "-v",
        "--verbose",
        dest="verbose_count",
        action="count",
        default=0,
        help="Increase verbosity (-v=INFO, -vv=DEBUG)",
    )


def _build_report_parser(subparsers) -> None:
    """Add the top-level `report` subcommand parser."""
    report_parser = subparsers.add_parser(
        "report",
        help="Build HTML reports from lacuna outputs (subject, cohort, statistics)",
        description=(
            "Generate HTML reports from a lacuna output directory: one page per\n"
            "subject, a cohort index, and one page per statistics run found.\n"
            "Static figures embedded; interactive views via niivue.\n\n"
            "The lesion mask shown on each subject page comes from the derivatives\n"
            "copy (the default since 'lacuna run') or, if missing, from --bids-dir.\n\n"
            "Examples:\n"
            "  lacuna report /output\n"
            "  lacuna report /output --bundle          # single-file shareable reports\n"
            "  lacuna report /output --participant-label 001 002\n"
            "  lacuna report /output --bids-dir /data/bids  # recover lesions from old runs\n"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    report_parser.add_argument(
        "--nprocs",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Render subject pages in N parallel processes (-1 for all CPUs). "
            "Pages are independent, so this scales nearly linearly; the "
            "figures dominate the runtime. Default: 1"
        ),
    )
    report_parser.add_argument(
        "derivatives_dir",
        type=Path,
        help="Directory with lacuna outputs (sub-* folders and/or statistics scaffolds)",
    )
    report_parser.add_argument(
        "--output",
        "-o",
        type=Path,
        metavar="DIR",
        help="Report output directory (default: <derivatives_dir>/reports)",
    )
    report_parser.add_argument(
        "--bids-dir",
        type=Path,
        metavar="PATH",
        help=(
            "Root of the original BIDS dataset, used to find lesion masks for "
            "subjects whose derivatives lack a copy (e.g. runs made with "
            "--no-lesion-copy). Looked up as "
            "<bids-dir>/sub-XX/[ses-YY/]anat/*_mask.nii.gz."
        ),
    )
    report_parser.add_argument(
        "--bundle",
        action="store_true",
        help="Emit self-contained single-file reports (data embedded; larger files)",
    )
    report_parser.add_argument(
        "--participant-label",
        "--participant_label",
        nargs="+",
        type=_drop_sub,
        metavar="LABEL",
        help="Only build reports for these subjects (without sub- prefix)",
    )
    report_parser.add_argument(
        "--theme",
        choices=["light", "dark"],
        default="light",
        help="Report color theme (default: light)",
    )
    report_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild existing report pages",
    )
    report_parser.add_argument(
        "-v",
        "--verbose",
        dest="verbose_count",
        action="count",
        default=0,
        help="Increase verbosity (-v=INFO, -vv=DEBUG)",
    )


def _build_view_parser(subparsers) -> None:
    """Add the top-level `view` subcommand parser."""
    view_parser = subparsers.add_parser(
        "view",
        help="Serve lacuna outputs locally and open the report in a browser",
        description=(
            "Serve a lacuna derivatives directory over local HTTP and open the\n"
            "report index in a browser. Reference-mode HTML reports fetch niivue\n"
            "volumes over HTTP, which browsers block for file:// pages — this\n"
            "command is the one-step fix. Ctrl-C stops the server.\n\n"
            "Examples:\n"
            "  lacuna view /output\n"
            "  lacuna view /output --port 8080\n"
            "  lacuna view /output --no-browser\n"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    view_parser.add_argument(
        "derivatives_dir",
        type=Path,
        help="Directory with lacuna outputs (served as the root, so ../ volume refs resolve)",
    )
    view_parser.add_argument(
        "--port",
        type=int,
        default=0,
        metavar="N",
        help="Port to serve on (default: 0, an OS-assigned free port)",
    )
    view_parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a browser automatically",
    )
    view_parser.add_argument(
        "-v",
        "--verbose",
        dest="verbose_count",
        action="count",
        default=0,
        help="Increase verbosity (-v=INFO, -vv=DEBUG)",
    )
