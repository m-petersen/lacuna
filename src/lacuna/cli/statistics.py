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
    from lacuna.reference.pipelines import is_profiling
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

    # --atlas names the element space of a parcel feature. A profile
    # pipeline (ntp, tf, ...) has none (one run covers one reference-map
    # set), so pairing it with --atlas is an error rather than a silently
    # ignored argument.
    is_profiling_analysis = is_profiling(args.analysis)
    if args.atlas is not None and is_profiling_analysis:
        print(
            f"Error: --atlas does not apply to {args.analysis} features; a "
            "profile's elements are the reference-map targets of the "
            "set it was run against.",
            file=sys.stderr,
        )
        return 1
    if args.score is not None and not is_profiling_analysis:
        print(
            f"Error: --score applies to profile (ntp, tf, ...) features "
            f"only, not '{args.analysis}'.",
            file=sys.stderr,
        )
        return 1
    source = args.source
    if source is not None and not is_profiling_analysis:
        print(
            f"Error: --source applies to profile (ntp) features only, not '{args.analysis}'.",
            file=sys.stderr,
        )
        return 1
    qualifier = args.atlas

    matches = [f for f in features if f.analysis == args.analysis and f.token == args.feature]
    if args.score is not None:
        scored = [f for f in matches if f.desc == args.score]
        if matches and not scored:
            available = ", ".join(sorted({f.desc or "-" for f in matches}))
            print(
                f"Error: --score '{args.score}' does not exist for "
                f"'{args.analysis} {args.feature}'"
                + (
                    f"; available: {available}"
                    if len(matches) > 1
                    else " — the lens has only one variant, drop --score"
                ),
                file=sys.stderr,
            )
            return 1
        matches = scored
    if source is not None:
        sourced = [f for f in matches if f.source == source]
        if matches and not sourced:
            available = ", ".join(sorted({f.source or "-" for f in matches}))
            print(
                f"Error: --source '{source}' does not exist for "
                f"'{args.analysis} {args.feature}'; available: {available}",
                file=sys.stderr,
            )
            return 1
        matches = sourced
    if qualifier is not None:
        if matches and all(f.kind == "voxel" for f in matches):
            print(
                f"Error: --atlas applies to parcel features "
                f"only; '{args.analysis} {args.feature}' is a "
                f"voxel feature.",
                file=sys.stderr,
            )
            return 1
        matches = [f for f in matches if f.atlas == qualifier]
    if not matches:
        print(
            f"Error: no feature '{args.feature}' found for analysis "
            f"'{args.analysis}' in {args.derivatives_dir}"
            + (f" with --atlas '{qualifier}'" if qualifier else ""),
            file=sys.stderr,
        )
        print(format_overview(features, args.derivatives_dir))
        return 1
    if len(matches) > 1 and len({f.source for f in matches}) > 1:
        # one lens profiled against several sources (run ntp --source both)
        available = ", ".join(sorted({f.source or "-" for f in matches}))
        print(
            f"Error: measure '{args.feature}' is ambiguous for analysis "
            f"'{args.analysis}' — it was exported for several reference-map "
            f"sources; select one with --source ({available})",
            file=sys.stderr,
        )
        return 1
    if len(matches) > 1:
        atlases = {f.atlas for f in matches}
        if len(atlases) == 1:
            # same element space, several desc variants (e.g. the structural
            # lens under --structural-score both): --score picks one.
            available = ", ".join(sorted(f.desc or "-" for f in matches))
            print(
                f"Error: measure '{args.feature}' is ambiguous for analysis "
                f"'{args.analysis}' — it was exported with several variants; "
                f"select one with --score ({available})",
                file=sys.stderr,
            )
            return 1
        available = ", ".join(sorted(f.atlas or "-" for f in matches))
        print(
            f"Error: measure '{args.feature}' is ambiguous for analysis "
            f"'{args.analysis}' — it exists for several atlases; "
            f"select one with --atlas ({available})",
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
        print("Error: --mask applies to voxel features only.", file=sys.stderr)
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

    print(f"Statistics scaffold written to {result.scaffold_dir}")
    if args.prepare_only:
        print(
            f"Prepare-only: inspect/edit the scaffold, then execute it with\n"
            f"  {result.scaffold_dir / 'command.sh'}\n"
            f"or rerun this command without --prepare-only."
        )
        return 0

    run_scaffold(result.scaffold_dir, verbose=args.verbose_count > 0, force=args.overwrite)
    print(f"Results written to {result.scaffold_dir / 'results'}")
    return 0
