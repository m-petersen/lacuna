"""Statistics command implementation for the Lacuna CLI.

Handles ``lacuna statistics`` — group-level permutation statistics on
lacuna outputs via MRtrix3 mrclusterstats (voxel maps) and vectorstats
(parcel data).
"""

from __future__ import annotations

import argparse
import sys


def handle_statistics_command(args: argparse.Namespace) -> int:
    """Run the ``lacuna statistics`` subcommand. Returns an exit code."""
    from lacuna.stats.errors import StatisticsError
    from lacuna.utils.mrtrix import MRtrixError

    try:
        return _run(args)
    except (StatisticsError, MRtrixError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if getattr(args, "verbose_count", 0) >= 2:
            import traceback

            traceback.print_exc()
        return 1


def _run(args: argparse.Namespace) -> int:
    from lacuna.cli.main import _setup_logging
    from lacuna.stats.design import load_contrasts, load_design
    from lacuna.stats.discovery import discover_features, format_overview
    from lacuna.stats.runner import run_scaffold
    from lacuna.stats.scaffold import build_scaffold, resolve_inputs, resolve_mask

    log_level = max(25 - 5 * getattr(args, "verbose_count", 0), 10)
    _setup_logging(log_level)

    features = discover_features(args.derivatives_dir)

    # Overview mode: no analysis requested
    if args.analysis is None:
        print(format_overview(features, args.derivatives_dir))
        return 0

    if args.feature is None or args.output_dir is None:
        print(
            "Error: <feature> and <output_dir> are required to run statistics.",
            file=sys.stderr,
        )
        print(format_overview(features, args.derivatives_dir))
        return 1
    if args.design is None or args.contrasts is None:
        print("Error: --design and --contrasts are required.", file=sys.stderr)
        return 1

    matches = [f for f in features if f.analysis == args.analysis and f.token == args.feature]
    if args.desc is not None:
        matches = [f for f in matches if f.desc == args.desc]
    if not matches:
        print(
            f"Error: no feature '{args.feature}' found for analysis "
            f"'{args.analysis}' in {args.derivatives_dir}"
            + (f" with desc '{args.desc}'" if args.desc else ""),
            file=sys.stderr,
        )
        print(format_overview(features, args.derivatives_dir))
        return 1
    if len(matches) > 1:
        descs = ", ".join(sorted(f.desc or "-" for f in matches))
        print(
            f"Error: feature '{args.feature}' is ambiguous for analysis "
            f"'{args.analysis}'; select one with --desc ({descs})",
            file=sys.stderr,
        )
        return 1
    feature = matches[0]

    design = load_design(args.design)
    load_contrasts(args.contrasts, n_columns=len(design.columns))  # validate early

    session_id = args.session_id.removeprefix("ses-") if args.session_id else None
    inputs = resolve_inputs(feature, design, session_id=session_id, label=args.label)

    excluded = sorted(set(feature.files) - set(design.subjects))
    if excluded:
        print(
            f"Note: {len(excluded)} subject(s) with '{feature.analysis} "
            f"{feature.token}' outputs are not in the design and were excluded: "
            f"{', '.join(excluded)}"
        )

    mask_path = None
    if feature.kind == "voxel":
        mask_path = resolve_mask(inputs, args.mask)
    elif args.mask is not None:
        print("Error: --mask applies to voxel features (mrclusterstats) only.", file=sys.stderr)
        return 1

    result = build_scaffold(
        feature,
        design,
        inputs,
        args.contrasts,
        args.output_dir,
        mask_path=mask_path,
        nshuffles=args.nshuffles,
        nthreads=args.nthreads,
        threshold=args.threshold,
        extra_args=args.extra_args,
        design_file=args.design,
        overwrite=args.overwrite,
    )

    print(f"Statistics scaffold ({result.tool}) written to {result.scaffold_dir}")
    if args.prepare_only:
        print(
            f"Prepare-only: inspect/edit the scaffold, then execute it with\n"
            f"  {result.scaffold_dir / 'command.sh'}\n"
            f"or rerun this command without --prepare-only."
        )
        print(f"Next: lacuna report {args.output_dir}")
        return 0

    run_scaffold(result.scaffold_dir, verbose=args.verbose_count > 0, force=args.overwrite)
    print(f"Results written to {result.scaffold_dir / 'results'}")
    print(f"Next: lacuna report {args.output_dir}")
    return 0
