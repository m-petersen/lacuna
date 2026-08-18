"""CLI tests for `lacuna view`.

Uses the `derivatives` fixture from tests/unit/viz/conftest.py.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.request

from lacuna.cli.main import main
from lacuna.cli.view import _make_server


class TestViewCommand:
    def test_missing_dir_errors(self, tmp_path, capsys):
        exit_code = main(["view", str(tmp_path / "nope")])
        assert exit_code == 1
        assert "Error" in capsys.readouterr().err


class TestServeFactory:
    def test_serves_reports_and_volumes(self, derivatives):
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)

        server = _make_server(derivatives, port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{port}"

            with urllib.request.urlopen(f"{base_url}/reports/index.html") as resp:
                assert resp.status == 200
                body = resp.read().decode("utf-8")
            assert "sub-01" in body

            with urllib.request.urlopen(f"{base_url}/reports/sub-01_report.html") as resp:
                assert resp.status == 200
                subject_body = resp.read().decode("utf-8")

            match = re.search(r"data-nv-config='([^']+)'", subject_body)
            assert match is not None
            config = json.loads(match.group(1).replace("&amp;", "&"))
            volume_url = config["volumes"][0]["url"]

            with urllib.request.urlopen(f"{base_url}/reports/{volume_url}") as resp:
                assert resp.status == 200
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


class TestServerNoise:
    def test_favicon_returns_204_no_content(self, tmp_path):
        server = _make_server(tmp_path, port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/favicon.ico") as resp:
                assert resp.status == 204
                assert resp.read() == b""
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_handle_error_swallows_broken_pipe(self, tmp_path, capsys):
        # browsers routinely abort in-flight requests (e.g. after a 404
        # favicon probe); the resulting BrokenPipeError must not spew a
        # traceback into the terminal
        server = _make_server(tmp_path, port=0)
        try:
            try:
                raise BrokenPipeError("client went away")
            except BrokenPipeError:
                server.handle_error(None, ("127.0.0.1", 54321))
            captured = capsys.readouterr()
            assert captured.out == ""
            assert captured.err == ""
        finally:
            server.server_close()

    def test_handle_error_swallows_connection_reset(self, tmp_path, capsys):
        server = _make_server(tmp_path, port=0)
        try:
            try:
                raise ConnectionResetError("reset by peer")
            except ConnectionResetError:
                server.handle_error(None, ("127.0.0.1", 54321))
            captured = capsys.readouterr()
            assert captured.out == ""
            assert captured.err == ""
        finally:
            server.server_close()

    def test_handle_error_still_reports_other_errors(self, tmp_path, capsys):
        server = _make_server(tmp_path, port=0)
        try:
            try:
                raise ValueError("a real bug")
            except ValueError:
                server.handle_error(None, ("127.0.0.1", 54321))
            assert "ValueError" in capsys.readouterr().err
        finally:
            server.server_close()


class TestViewBrowserBehavior:
    def test_no_browser_flag_skips_browser_and_exits_zero(self, derivatives, monkeypatch, capsys):
        from lacuna.cli import view as view_module

        def _raise_immediately(self):
            raise KeyboardInterrupt

        monkeypatch.setattr(
            view_module.http.server.ThreadingHTTPServer, "serve_forever", _raise_immediately
        )
        opened = []
        monkeypatch.setattr(view_module.webbrowser, "open", lambda url: opened.append(url))

        exit_code = main(["view", str(derivatives), "--no-browser"])

        assert exit_code == 0
        assert opened == []
        assert "Stopped." in capsys.readouterr().out

    def test_derivatives_reports_take_precedence_over_atlas_report(
        self, tmp_path, monkeypatch, capsys
    ):
        """A derivatives tree (run ntf / statistics ntf -> lacuna report ->
        reports/index.html) wins over an atlas-style report.html in the same
        directory: the subject/statistics index is the richer entry point."""
        from lacuna.cli import view as view_module

        root = tmp_path / "both"
        (root / "reports").mkdir(parents=True)
        (root / "reports" / "index.html").write_text("<html></html>")
        (root / "report.html").write_text("<html></html>")

        def _raise_immediately(self):
            raise KeyboardInterrupt

        monkeypatch.setattr(
            view_module.http.server.ThreadingHTTPServer, "serve_forever", _raise_immediately
        )
        opened = []
        monkeypatch.setattr(view_module.webbrowser, "open", lambda url: opened.append(url))

        assert main(["view", str(root)]) == 0
        assert opened == [opened[0]]
        assert opened[0].endswith("/reports/index.html")

    def test_opens_atlas_report_when_pointed_at_an_ntatlas_dir(self, tmp_path, monkeypatch, capsys):
        from lacuna.cli import view as view_module

        atlas = tmp_path / "ntatlas"
        atlas.mkdir()
        (atlas / "report.html").write_text("<html></html>")

        def _raise_immediately(self):
            raise KeyboardInterrupt

        monkeypatch.setattr(
            view_module.http.server.ThreadingHTTPServer, "serve_forever", _raise_immediately
        )
        opened = []
        monkeypatch.setattr(view_module.webbrowser, "open", lambda url: opened.append(url))

        exit_code = main(["view", str(atlas)])

        assert exit_code == 0
        assert len(opened) == 1
        assert opened[0].endswith("/report.html")

    def test_default_opens_browser_at_report_index(self, derivatives, monkeypatch, capsys):
        from lacuna.cli import view as view_module
        from lacuna.viz.report.build import build_reports

        build_reports(derivatives)

        def _raise_immediately(self):
            raise KeyboardInterrupt

        monkeypatch.setattr(
            view_module.http.server.ThreadingHTTPServer, "serve_forever", _raise_immediately
        )
        opened = []
        monkeypatch.setattr(view_module.webbrowser, "open", lambda url: opened.append(url))

        exit_code = main(["view", str(derivatives)])

        assert exit_code == 0
        assert len(opened) == 1
        assert opened[0].endswith("/reports/index.html")
