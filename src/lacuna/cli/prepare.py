"""Prepare command implementation for the Lacuna CLI.

Handles ``lacuna prepare <analysis>`` — precomputation of the non-subject-specific
data product a given analysis consumes. Targets are named after the analysis they
prepare for (mirroring ``lacuna run``):

- ``afnm`` reduces a whole-brain functional connectome to the parcel-level
  connectivity matrix used by accelerated functional network mapping.
- ``ntf`` builds reference-map sets (and their per-lens products) used by
  lesion fingerprinting.

Commands:
    lacuna prepare afnm - Build the parcel-level connectivity matrix that
                          'lacuna run afnm' consumes via --matrix-path.
    lacuna prepare ntf  - Build reference-map sets and per-lens products
                          that 'lacuna run ntf' consumes.
"""

from __future__ import annotations

import argparse
import sys


def handle_prepare_command(args: argparse.Namespace) -> int:
    """Dispatch the ``lacuna prepare`` subcommand by target.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments. ``args.prepare_target`` selects the
        precomputation target.

    Returns
    -------
    int
        Process exit code (0 on success).
    """
    target = getattr(args, "prepare_target", None)

    if target == "afnm":
        from lacuna.prepare.parcellate import run_parcellate_functional_cli

        return run_parcellate_functional_cli(args)

    if target == "ntf":
        from lacuna.prepare.fingerprint import run_prepare_fingerprint_cli

        return run_prepare_fingerprint_cli(args)

    print(
        "Error: 'lacuna prepare' requires a target. Try 'lacuna prepare afnm --help' "
        "or 'lacuna prepare ntf --help'.",
        file=sys.stderr,
    )
    return 1
