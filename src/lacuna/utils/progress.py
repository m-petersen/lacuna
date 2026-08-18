"""Console progress bars for lacuna's long-running passes.

One place where the ``tqdm`` conventions the rest of lacuna already uses
(``lacuna.io.bids``' group aggregation, ``lacuna.batch.api``'s per-mask bar,
``lacuna collect``) are spelled out once, so every long pass reports the same
way:

- **Never in a non-TTY.** A bar written to a redirected stream or a log file
  is thousands of carriage-return-separated lines of noise, and it corrupts
  captured output in tests; ``disable`` is therefore always ORed with ``not
  sys.stderr.isatty()``.
- **stderr, not stdout.** Progress is chatter, not output: a run whose stdout
  is piped somewhere still shows its bars on the terminal, and machine-read
  stdout never gains bar bytes.
- **Log records go through the bar.** With ``-v``/``-vv`` a bare
  ``logging.info`` emitted mid-iteration writes over the in-place bar line and
  leaves the terminal smeared with half-drawn bars. :func:`progress_bar`
  therefore iterates *inside* ``tqdm``'s own logging redirect, which routes
  every record through ``tqdm.write`` so the bar is torn down and redrawn
  around it. Callers get that for free -- there is nothing extra to remember
  at the call site.
- **Off-TTY is not silent.** The pass that most needs progress reporting is
  the hour-long one running under ``nohup``/redirect, which by the first rule
  can never show a bar. There :func:`progress_bar` writes a periodic plain
  line to stderr instead (item count, description, elapsed), rate-limited to
  one per ``log_interval`` seconds so short loops stay quiet. Written
  directly (like the bar it replaces), not via ``logging``: the bar needs no
  logging configuration to be visible, so neither does its fallback -- INFO
  records without a configured handler would go nowhere, which is exactly
  what used to happen to a redirected ``lacuna prepare``.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")


def progress_enabled(enabled: bool = True) -> bool:
    """Whether a progress bar should actually be drawn.

    ``enabled`` is the caller's own switch (e.g. "more than one item to do");
    it is ANDed with "stderr is a terminal" so bars never reach a log file,
    a pipe, or a pytest capture buffer.
    """
    return bool(enabled) and bool(getattr(sys.stderr, "isatty", lambda: False)())


def progress_bar(
    iterable: Iterable[T],
    *,
    desc: str,
    unit: str = "it",
    total: int | None = None,
    enabled: bool = True,
    leave: bool = True,
    log_interval: float = 60.0,
) -> Iterator[T]:
    """Iterate *iterable* behind a ``tqdm`` bar, disabled outside a TTY.

    Parameters
    ----------
    iterable : iterable
        The thing being iterated; yielded through unchanged.
    desc : str
        Bar label.
    unit : str, default "it"
        Unit noun for the rate display (e.g. ``"batch"``, ``"lesion"``).
    total : int, optional
        Item count when *iterable* has no ``__len__``.
    enabled : bool, default True
        Caller-side switch; see :func:`progress_enabled`. When False,
        nothing is reported anywhere -- no bar, no log fallback.
    leave : bool, default True
        Keep the finished bar on screen. Pass False for inner/nested bars.
    log_interval : float, default 60.0
        Off-TTY fallback cadence: at most one progress log line per this
        many seconds (see the module docstring).

    Yields
    ------
    The items of *iterable*, with logging redirected through ``tqdm.write``
    for the duration of the iteration (see the module docstring).
    """
    from tqdm import tqdm
    from tqdm.contrib.logging import logging_redirect_tqdm

    disable = not progress_enabled(enabled)
    if disable:
        if enabled:
            yield from _logged_iter(
                iterable, desc=desc, unit=unit, total=total, log_interval=log_interval
            )
        else:
            yield from iterable
        return
    bar = tqdm(
        iterable,
        desc=desc,
        unit=unit,
        total=total,
        leave=leave,
        file=sys.stderr,
        disable=False,
    )
    with logging_redirect_tqdm():
        yield from bar


def _logged_iter(
    iterable: Iterable[T],
    *,
    desc: str,
    unit: str,
    total: int | None,
    log_interval: float,
) -> Iterator[T]:
    """Off-TTY fallback for :func:`progress_bar`: periodic stderr lines.

    Writes at most one plain line per *log_interval* seconds, after the
    item that crossed the interval -- so a loop faster than the interval
    stays silent, and a slow pass reports at a bounded rate however slow
    its items are.
    """
    if total is None:
        try:
            total = len(iterable)  # type: ignore[arg-type]
        except TypeError:
            pass
    of_total = f"/{total}" if total is not None else ""

    started = time.monotonic()
    last_logged = started
    for count, item in enumerate(iterable, start=1):
        yield item
        now = time.monotonic()
        if now - last_logged >= log_interval:
            last_logged = now
            print(
                f"{desc}: {count}{of_total} {unit}(s) done "
                f"({format_duration(now - started)} elapsed)",
                file=sys.stderr,
                flush=True,
            )


def format_duration(seconds: float) -> str:
    """Human-readable elapsed time: ``"0.4 s"``, ``"3 min 04 s"``, ``"1 h 12 min"``."""
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        minutes, rest = divmod(seconds, 60)
        return f"{int(minutes)} min {int(rest):02d} s"
    hours, rest = divmod(seconds, 3600)
    minutes = rest / 60
    return f"{int(hours)} h {int(minutes):02d} min"
