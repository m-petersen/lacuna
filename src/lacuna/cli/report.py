"""Report command implementation for the Lacuna CLI."""

from __future__ import annotations

import argparse
import sys


def handle_report_command(args: argparse.Namespace) -> int:
    """Run the ``lacuna report`` subcommand. Returns an exit code."""
    import traceback

    from lacuna.viz.errors import VizError

    try:
        return _run(args)
    except VizError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except ImportError as e:
        print(
            f"Error: the report command needs the viz extra " f"(pip install 'lacuna[viz]'): {e}",
            file=sys.stderr,
        )
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if getattr(args, "verbose_count", 0) >= 2:
            traceback.print_exc()
        return 1


def _run(args: argparse.Namespace) -> int:
    from lacuna.cli.main import _setup_logging
    from lacuna.viz.report.build import build_reports
    from lacuna.viz.style import Style

    _setup_logging(max(25 - 5 * args.verbose_count, 10))

    subjects = None
    if args.participant_label:
        subjects = [f"sub-{s}" for s in args.participant_label]

    result = build_reports(
        args.derivatives_dir,
        output_dir=args.output,
        bundle=args.bundle,
        style=Style(theme=args.theme),
        subjects=subjects,
        overwrite=args.overwrite,
        bids_dir=getattr(args, "bids_dir", None),
    )
    print(f"Wrote {len(result.pages)} report page(s) to {result.output_dir}")
    print(f"View them: lacuna view {args.derivatives_dir}")
    for warning in result.warnings:
        print(f"  note: {warning}")
    # "already exists, skipped" notes just mean an incremental rebuild left
    # a page untouched — that's expected, not a degradation. Only point at
    # --overwrite when *every* note is one of those; otherwise something
    # actually failed to render and the original hint still applies.
    non_skip_warnings = [w for w in result.warnings if "already exists, skipped" not in w]
    if non_skip_warnings:
        print(
            "Some figures were skipped (see notes). Reports are still valid; "
            "rerun after fixing the noted issues to fill the gaps."
        )
    elif result.warnings:
        print("Use --overwrite to rebuild existing pages.")
    return 0
