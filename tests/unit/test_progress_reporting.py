"""Tests for the shared progress helper and its use in the ntf passes.

The helper's contract is what the tests pin down: bars are TTY-gated (so a
redirected run, a log file, or a pytest capture buffer never sees bar bytes),
they write to stderr, and log records emitted mid-iteration are routed through
``tqdm.write`` rather than over the top of the bar.
"""

from __future__ import annotations

import io
import logging
import sys

import pytest

from lacuna.utils.progress import format_duration, progress_bar, progress_enabled


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


class TestProgressEnabled:
    def test_disabled_when_not_a_tty(self, monkeypatch):
        monkeypatch.setattr(sys, "stderr", io.StringIO())
        assert progress_enabled(True) is False

    def test_enabled_on_a_tty(self, monkeypatch):
        monkeypatch.setattr(sys, "stderr", _FakeTTY())
        assert progress_enabled(True) is True

    def test_caller_switch_wins(self, monkeypatch):
        monkeypatch.setattr(sys, "stderr", _FakeTTY())
        assert progress_enabled(False) is False


class TestProgressBar:
    def test_yields_every_item_unchanged(self, monkeypatch):
        monkeypatch.setattr(sys, "stderr", io.StringIO())
        items = list(progress_bar(range(5), desc="x", unit="item"))
        assert items == [0, 1, 2, 3, 4]

    def test_no_output_when_not_a_tty(self, monkeypatch):
        stream = io.StringIO()
        monkeypatch.setattr(sys, "stderr", stream)
        list(progress_bar(range(3), desc="quiet", unit="item"))
        assert stream.getvalue() == ""

    def test_writes_to_stderr_on_a_tty(self, monkeypatch):
        stream = _FakeTTY()
        monkeypatch.setattr(sys, "stderr", stream)
        list(progress_bar(range(3), desc="loud", unit="item"))
        assert "loud" in stream.getvalue()

    def test_non_tty_emits_periodic_progress_lines(self, monkeypatch):
        """An hour-long pass under nohup must not be silent: off-TTY, the bar
        is replaced by periodic plain stderr lines (item count, description).

        Direct stderr writes, NOT log records: the bar this replaces needs no
        logging configuration to be visible, so its fallback must not either
        (`lacuna prepare` under nohup is exactly the case that motivated
        this, and INFO records without a configured handler go nowhere).
        """
        stream = io.StringIO()
        monkeypatch.setattr(sys, "stderr", stream)
        items = list(progress_bar(range(3), desc="slowpass", unit="item", log_interval=0.0))
        assert items == [0, 1, 2]
        out = stream.getvalue()
        assert "slowpass" in out
        assert "3/3" in out
        assert "\r" not in out  # plain lines, no carriage-return bar noise

    def test_non_tty_stays_quiet_within_the_log_interval(self, monkeypatch):
        """Short loops must not spam: nothing is emitted before the
        (default 60 s) interval has elapsed."""
        stream = io.StringIO()
        monkeypatch.setattr(sys, "stderr", stream)
        list(progress_bar(range(3), desc="fast", unit="item"))
        assert stream.getvalue() == ""

    def test_caller_disabled_emits_no_progress_lines(self, monkeypatch):
        """enabled=False means the caller wants no progress at all -- the
        off-TTY fallback must respect that too."""
        stream = io.StringIO()
        monkeypatch.setattr(sys, "stderr", stream)
        list(progress_bar(range(3), desc="off", unit="item", enabled=False, log_interval=0.0))
        assert stream.getvalue() == ""

    def test_log_records_are_redirected_through_tqdm(self, monkeypatch):
        """With -v/-vv logging on, a record emitted inside the loop must go
        through tqdm's handler (which tears the bar down and redraws it),
        not straight to the raw stream over the bar."""
        stream = _FakeTTY()
        monkeypatch.setattr(sys, "stderr", stream)

        root = logging.getLogger()
        handler = logging.StreamHandler(stream)
        root.addHandler(handler)
        previous_level = root.level
        root.setLevel(logging.INFO)
        try:
            handlers_during_loop = []
            for _ in progress_bar(range(2), desc="bar", unit="item"):
                handlers_during_loop.append(list(root.handlers))
                logging.getLogger("lacuna.test").info("mid-loop message")
        finally:
            root.removeHandler(handler)
            root.setLevel(previous_level)

        assert all(handler not in hs for hs in handlers_during_loop), (
            "the plain StreamHandler must be swapped out for tqdm's while the " "bar is alive"
        )
        assert "mid-loop message" in stream.getvalue()
        assert list(root.handlers)  # handlers restored after the loop


class TestFormatDuration:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0.42, "0.4 s"),
            (12.75, "12.8 s"),
            (184.0, "3 min 04 s"),
            (4320.0, "1 h 12 min"),
        ],
    )
    def test_formats(self, seconds, expected):
        assert format_duration(seconds) == expected


class TestNtfPassesReportProgress:
    """The two long ntf passes must actually route their loops through the
    helper; monkeypatching it proves the wiring without needing a TTY."""

    def test_prepare_reports_a_line_per_product_with_elapsed_time(
        self, tmp_path, capsys, monkeypatch
    ):
        import nibabel as nib
        import numpy as np

        import lacuna.prepare.fingerprint as fp_mod
        from lacuna.cli.parser import build_parser
        from lacuna.prepare.fingerprint import run_prepare_fingerprint_cli
        from lacuna.reference.store import build_reference_set, save_set

        maps_dir = tmp_path / "maps"
        maps_dir.mkdir()
        rng = np.random.default_rng(0)
        for target in ("A", "B"):
            data = np.abs(rng.standard_normal((4, 4, 4))).astype(np.float32) + 1.0
            nib.save(
                nib.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0])),
                maps_dir / f"{target}_space-MNI152NLin6Asym.nii.gz",
            )
        atlas = tmp_path / "atlas"
        save_set(build_reference_set(maps_dir, name="maps", domain="neurotransmitter"), atlas)

        monkeypatch.setattr(fp_mod, "build_functional_product", lambda refset, **kw: None)

        parser = build_parser()
        args = parser.parse_args(
            [
                "prepare",
                "ntf",
                "--ntatlas-dir",
                str(atlas),
                "--func-connectome-path",
                str(tmp_path / "conn"),
            ]
        )
        assert run_prepare_fingerprint_cli(args) == 0
        out = capsys.readouterr().out
        assert "built functional product" in out
        assert " in " in out  # elapsed time on the line
