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
    )
    print(f"Wrote {len(result.pages)} report page(s) to {result.output_dir}")
    for warning in result.warnings:
        print(f"  note: {warning}")
    if result.warnings:
        print(
            "Some figures were skipped (see notes). Reports are still valid; "
            "rerun after fixing the noted issues to fill the gaps."
        )
    return 0
