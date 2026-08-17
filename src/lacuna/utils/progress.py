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
"""

from __future__ import annotations

import sys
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
        Caller-side switch; see :func:`progress_enabled`.
    leave : bool, default True
        Keep the finished bar on screen. Pass False for inner/nested bars.

    Yields
    ------
    The items of *iterable*, with logging redirected through ``tqdm.write``
    for the duration of the iteration (see the module docstring).
    """
    from tqdm import tqdm
    from tqdm.contrib.logging import logging_redirect_tqdm

    disable = not progress_enabled(enabled)
    bar = tqdm(
        iterable,
        desc=desc,
        unit=unit,
        total=total,
        leave=leave,
        file=sys.stderr,
        disable=disable,
    )
    if disable:
        yield from bar
        return
    with logging_redirect_tqdm():
        yield from bar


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
