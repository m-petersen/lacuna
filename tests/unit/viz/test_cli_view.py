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
