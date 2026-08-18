"""View command implementation for the Lacuna CLI.

Reference-mode HTML reports embed interactive niivue panels that fetch
volumes over HTTP — browsers block those fetches when a report is opened
via ``file://``. ``lacuna view`` serves a derivatives directory locally
(so ``../`` volume references from ``reports/*.html`` resolve) and opens
the report index in a browser.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import logging
import sys
import webbrowser
from pathlib import Path

logger = logging.getLogger(__name__)


class _QuietHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler that stays quiet unless verbose logging is on.

    Per-request access logging is noisy for an interactive "serve and
    browse" command, so it is suppressed by default. Run with ``-v`` (which
    raises the ``lacuna.cli.view`` logger to INFO or below) to see it.

    ``/favicon.ico`` gets a 204 No Content instead of a 404: reports don't
    ship a favicon, and every browser probes for one — without this, each
    page open logs a 404 and often ends in the client aborting the
    connection mid-response.
    """

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
        if logger.isEnabledFor(logging.INFO):
            logger.info("%s - %s", self.address_string(), format % args)

    def do_GET(self) -> None:
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()


class _QuietHTTPServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer that doesn't traceback on client disconnects.

    Browsers abort in-flight requests all the time (tab closed, request
    superseded, favicon probe cancelled); the resulting BrokenPipeError /
    ConnectionResetError in a handler thread is business as usual, not a
    server bug — swallow it (visible at DEBUG), keep the traceback spew
    for everything else.
    """

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, ConnectionError):  # BrokenPipeError, ConnectionResetError, ...
            logger.debug("client %s disconnected: %s", client_address, exc)
            return
        super().handle_error(request, client_address)


def _make_server(directory: str | Path, port: int = 0) -> http.server.ThreadingHTTPServer:
    """Build a ``ThreadingHTTPServer`` bound to 127.0.0.1 serving ``directory``.

    A separate factory from :func:`serve` so tests can start the server in a
    background thread, issue requests against the assigned port, and shut it
    down cleanly without going through ``serve_forever``'s blocking loop.
    """
    handler = functools.partial(_QuietHTTPRequestHandler, directory=str(directory))
    return _QuietHTTPServer(("127.0.0.1", port), handler)


def serve(directory: str | Path, port: int = 0, open_browser: bool = True) -> None:
    """Serve ``directory`` over HTTP and open the report index in a browser.

    Binds to 127.0.0.1 on ``port`` (0 → OS-assigned free port). If
    ``<directory>/reports/index.html`` exists, that is the URL opened /
    printed; otherwise the server root is used and a note is printed
    pointing at ``lacuna report``. Blocks in ``serve_forever()`` until
    interrupted with Ctrl-C, then shuts down cleanly.
    """
    directory = Path(directory)
    server = _make_server(directory, port=port)
    try:
        actual_port = server.server_address[1]
        base_url = f"http://127.0.0.1:{actual_port}"
        print(f"Serving {directory} at {base_url}")

        index = directory / "reports" / "index.html"
        atlas_report = directory / "report.html"
        if index.is_file():
            url = f"{base_url}/reports/index.html"
        elif atlas_report.is_file():
            # An ntatlas directory: open the prepare-time atlas report.
            url = f"{base_url}/report.html"
        else:
            url = base_url
            print(
                "No reports found — generate them with: lacuna report <dir> "
                "(derivatives) or lacuna prepare ntf (atlas)"
            )

        if open_browser:
            print(f"Opening {url}")
            webbrowser.open(url)
        else:
            print(url)

        print("(Ctrl-C to stop)")

        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    finally:
        # serve_forever() runs synchronously in this thread, so by the time
        # we get here it has already exited its loop — shutdown() is only
        # for signaling a loop running on *another* thread to stop, and
        # calling it here would block forever waiting on an internal event
        # that only a still-running serve_forever() ever sets. Just release
        # the socket.
        server.server_close()
    print("Stopped.")


def handle_view_command(args: argparse.Namespace) -> int:
    """Run the ``lacuna view`` subcommand. Returns an exit code."""
    from lacuna.cli.main import _setup_logging

    _setup_logging(max(25 - 5 * getattr(args, "verbose_count", 0), 10))

    directory: Path = args.derivatives_dir
    if not directory.exists():
        print(f"Error: directory does not exist: {directory}", file=sys.stderr)
        return 1

    port = getattr(args, "port", 0) or 0
    open_browser = not getattr(args, "no_browser", False)

    serve(directory, port=port, open_browser=open_browser)
    return 0
