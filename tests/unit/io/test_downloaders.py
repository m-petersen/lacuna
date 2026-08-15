"""
Unit tests for connectome downloaders.

These tests use mocked HTTP responses to test downloader functionality
without making actual network requests.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


class TestDataverseDownloader:
    """Unit tests for DataverseDownloader."""

    def test_dataverse_downloader_requires_api_key(self):
        """DataverseDownloader should raise AuthenticationError without API key."""
        from lacuna.core.exceptions import AuthenticationError
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.dataverse import DataverseDownloader

        source = CONNECTOME_SOURCES["gsp1000"]

        # Clear any env var that might be set
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(AuthenticationError) as exc_info:
                DataverseDownloader(source, api_key=None)

            assert "API key required" in str(exc_info.value)

    def test_dataverse_downloader_accepts_api_key(self):
        """DataverseDownloader should accept API key via constructor."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.dataverse import DataverseDownloader

        source = CONNECTOME_SOURCES["gsp1000"]
        downloader = DataverseDownloader(source, api_key="test-key")

        assert downloader.api_key == "test-key"
        assert downloader.session.headers["X-Dataverse-key"] == "test-key"

    def test_dataverse_downloader_uses_env_var(self):
        """DataverseDownloader should use DATAVERSE_API_KEY env var."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.dataverse import DataverseDownloader

        source = CONNECTOME_SOURCES["gsp1000"]

        with patch.dict("os.environ", {"DATAVERSE_API_KEY": "env-key"}):
            downloader = DataverseDownloader(source)
            assert downloader.api_key == "env-key"

    def test_get_dataset_files_parses_response(self):
        """_get_dataset_files should parse Dataverse API response correctly."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.dataverse import DataverseDownloader

        source = CONNECTOME_SOURCES["gsp1000"]

        mock_response = {
            "status": "OK",
            "data": [
                {
                    "dataFile": {
                        "id": 12345,
                        "filename": "test_file.nii.gz",
                        "filesize": 1024,
                        "checksum": {"type": "MD5", "value": "abc123"},
                    }
                }
            ],
        }

        with patch.dict("os.environ", {"DATAVERSE_API_KEY": "test-key"}):
            downloader = DataverseDownloader(source)

            with patch.object(downloader.session, "get") as mock_get:
                mock_resp = MagicMock()
                mock_resp.json.return_value = mock_response
                mock_resp.status_code = 200
                mock_resp.headers = {"content-type": "application/json;charset=utf-8"}
                mock_resp.text = json.dumps(mock_response)
                mock_get.return_value = mock_resp

                files = downloader._get_dataset_files()

                assert len(files) == 1
                assert files[0]["id"] == 12345
                assert files[0]["filename"] == "test_file.nii.gz"
                assert files[0]["checksum"] == "abc123"

    def test_get_dataset_files_raises_actionable_error_on_202_empty_body(self):
        """A 202 with an empty body (Dataverse outage/WAF) should raise an
        actionable DownloadError, not a raw JSONDecodeError."""
        import requests

        from lacuna.core.exceptions import DownloadError
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.dataverse import DataverseDownloader

        source = CONNECTOME_SOURCES["gsp1000"]

        with patch.dict("os.environ", {"DATAVERSE_API_KEY": "test-key"}):
            downloader = DataverseDownloader(source)

            with patch.object(downloader.session, "get") as mock_get:
                mock_resp = MagicMock()
                mock_resp.status_code = 202
                mock_resp.headers = {}
                mock_resp.text = ""
                mock_resp.json.side_effect = requests.exceptions.JSONDecodeError(
                    "Expecting value", "", 0
                )
                mock_get.return_value = mock_resp

                with pytest.raises(DownloadError) as exc_info:
                    downloader._get_dataset_files()

                message = str(exc_info.value)
                assert "JSONDecodeError" not in message
                assert "Expecting value" not in message
                assert "202" in message
                assert "not a problem with your API key" in message
                assert "dataverse.harvard.edu" in message

    def test_get_dataset_files_raises_actionable_error_on_html_body(self):
        """A 200 response whose body is an HTML page (e.g. WAF interception)
        should raise a DownloadError mentioning the content-type, not attempt
        to parse HTML as JSON."""
        from lacuna.core.exceptions import DownloadError
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.dataverse import DataverseDownloader

        source = CONNECTOME_SOURCES["gsp1000"]

        with patch.dict("os.environ", {"DATAVERSE_API_KEY": "test-key"}):
            downloader = DataverseDownloader(source)

            with patch.object(downloader.session, "get") as mock_get:
                mock_resp = MagicMock()
                mock_resp.status_code = 200
                mock_resp.headers = {"content-type": "text/html;charset=utf-8"}
                mock_resp.text = "<html><body>Access Denied</body></html>"
                mock_get.return_value = mock_resp

                with pytest.raises(DownloadError) as exc_info:
                    downloader._get_dataset_files()

                message = str(exc_info.value)
                assert "text/html" in message
                assert "not a problem with your API key" in message

    def test_get_dataset_files_reports_api_error_status(self):
        """A well-formed JSON body with status != 'OK' should still raise the
        existing API-error DownloadError (not be swallowed by the new parsing
        guard)."""
        import json as json_module

        from lacuna.core.exceptions import DownloadError
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.dataverse import DataverseDownloader

        source = CONNECTOME_SOURCES["gsp1000"]
        api_error_body = {"status": "ERROR", "message": "Dataset not found"}

        with patch.dict("os.environ", {"DATAVERSE_API_KEY": "test-key"}):
            downloader = DataverseDownloader(source)

            with patch.object(downloader.session, "get") as mock_get:
                mock_resp = MagicMock()
                mock_resp.status_code = 200
                mock_resp.headers = {"content-type": "application/json"}
                mock_resp.text = json_module.dumps(api_error_body)
                mock_resp.json.return_value = api_error_body
                mock_get.return_value = mock_resp

                with pytest.raises(DownloadError) as exc_info:
                    downloader._get_dataset_files()

                assert "Dataset not found" in str(exc_info.value)

    def test_verify_checksum_correct(self, tmp_path):
        """_verify_checksum should return True for matching checksum."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.dataverse import DataverseDownloader

        source = CONNECTOME_SOURCES["gsp1000"]

        # Create test file with known content
        test_file = tmp_path / "test.txt"
        test_file.write_text("hello world")

        # MD5 of "hello world"
        expected_md5 = "5eb63bbbe01eeed093cb22bb8f5acdc3"

        with patch.dict("os.environ", {"DATAVERSE_API_KEY": "test-key"}):
            downloader = DataverseDownloader(source)
            assert downloader._verify_checksum(test_file, expected_md5) is True
            assert downloader._verify_checksum(test_file, "wrong-hash") is False


class TestFigshareDownloader:
    """Unit tests for FigshareDownloader."""

    def test_figshare_downloader_requires_api_key(self, tmp_path):
        """FigshareDownloader should raise DownloadError without API key."""
        from lacuna.core.exceptions import DownloadError
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.figshare import FigshareDownloader

        source = CONNECTOME_SOURCES["dtor985"]

        # Clear any env var that might be set
        with patch.dict("os.environ", {}, clear=True):
            downloader = FigshareDownloader(source, api_key=None)

            with pytest.raises(DownloadError) as exc_info:
                downloader.download(tmp_path)

            assert "Figshare API key required" in str(exc_info.value)

    def test_figshare_downloader_accepts_api_key(self):
        """FigshareDownloader should accept API key via constructor."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.figshare import FigshareDownloader

        source = CONNECTOME_SOURCES["dtor985"]
        downloader = FigshareDownloader(source, api_key="test-key")

        assert downloader.api_key == "test-key"

    def test_figshare_downloader_uses_env_var(self):
        """FigshareDownloader should use FIGSHARE_API_KEY env var."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.figshare import FigshareDownloader

        source = CONNECTOME_SOURCES["dtor985"]

        with patch.dict("os.environ", {"FIGSHARE_API_KEY": "env-key"}):
            downloader = FigshareDownloader(source)
            assert downloader.api_key == "env-key"

    def test_figshare_downloader_extracts_filename(self):
        """FigshareDownloader should extract filename from URL."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.figshare import FigshareDownloader

        source = CONNECTOME_SOURCES["dtor985"]
        downloader = FigshareDownloader(source, api_key="test-key")

        # Test URL with filename
        url = "https://figshare.com/ndownloader/files/12345/tractogram.trk"
        filename = downloader._get_filename_from_url(url)
        assert filename == "tractogram.trk"

        # Test URL without clear filename
        url = "https://figshare.com/ndownloader/files/12345"
        filename = downloader._get_filename_from_url(url)
        assert filename is None

    def test_figshare_get_file_info_raises_actionable_error_on_202_empty_body(self):
        """A 202 with an empty body should raise an actionable DownloadError,
        not a raw JSONDecodeError."""
        import requests

        from lacuna.core.exceptions import DownloadError
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.figshare import FigshareDownloader

        source = CONNECTOME_SOURCES["dtor985"]
        downloader = FigshareDownloader(source, api_key="test-key")

        mock_resp = MagicMock()
        mock_resp.status_code = 202
        mock_resp.headers = {}
        mock_resp.text = ""
        mock_resp.json.side_effect = requests.exceptions.JSONDecodeError("Expecting value", "", 0)

        with patch.object(requests, "get", return_value=mock_resp):
            with pytest.raises(DownloadError) as exc_info:
                downloader._get_file_info()

            message = str(exc_info.value)
            assert "JSONDecodeError" not in message
            assert "Expecting value" not in message
            assert "202" in message
            assert "not a problem with your API key" in message

    def test_figshare_get_file_info_raises_actionable_error_on_html_body(self):
        """A 200 response whose body is an HTML page should raise a
        DownloadError mentioning the content-type."""
        import requests

        from lacuna.core.exceptions import DownloadError
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.figshare import FigshareDownloader

        source = CONNECTOME_SOURCES["dtor985"]
        downloader = FigshareDownloader(source, api_key="test-key")

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.headers = {"content-type": "text/html;charset=utf-8"}
        mock_resp.text = "<html><body>Service Unavailable</body></html>"

        with patch.object(requests, "get", return_value=mock_resp):
            with pytest.raises(DownloadError) as exc_info:
                downloader._get_file_info()

            message = str(exc_info.value)
            assert "text/html" in message
            assert "not a problem with your API key" in message

    def test_figshare_download_requires_article_id(self, tmp_path):
        """FigshareDownloader should raise DownloadError if no article_id configured."""
        from lacuna.core.exceptions import DownloadError
        from lacuna.io.downloaders import ConnectomeSource
        from lacuna.io.downloaders.figshare import FigshareDownloader

        source = ConnectomeSource(
            name="test",
            display_name="Test",
            type="structural",
            description="Test",
            source_type="figshare",
            article_id=None,  # No article ID
        )

        downloader = FigshareDownloader(source, api_key="test-key")

        with pytest.raises(DownloadError) as exc_info:
            downloader.download(tmp_path)

        assert "No article_id configured" in str(exc_info.value)

    def test_figshare_download_with_mock(self, tmp_path):
        """FigshareDownloader should download file using API."""
        import requests

        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.figshare import FigshareDownloader

        source = CONNECTOME_SOURCES["dtor985"]
        downloader = FigshareDownloader(source, api_key="test-key")

        # Mock API response for file info
        mock_api_response = MagicMock()
        mock_api_response.status_code = 200
        mock_api_response.headers = {"content-type": "application/json"}
        mock_api_files = [
            {
                "name": "tractogram.trk",
                "download_url": "https://figshare.com/download/12345",
                "size": 11000000000,  # 11GB
            }
        ]
        mock_api_response.json.return_value = mock_api_files
        mock_api_response.text = json.dumps(mock_api_files)

        # Mock download response
        mock_download_response = MagicMock()
        mock_download_response.headers = {
            "content-length": "11000000000",
            "content-type": "application/octet-stream",
        }
        # Create fake content that's larger than 10KB to pass validation
        fake_content = (
            b"TRACK" + b"\x00" * 995 + b"\xe8\x03\x00\x00"
        )  # Valid TRK header (1000 bytes at end)
        mock_download_response.iter_content.return_value = [fake_content]

        def mock_get(url, **kwargs):
            if "api.figshare.com" in url:
                return mock_api_response
            else:
                return mock_download_response

        with patch.object(requests, "get", side_effect=mock_get):
            # Patch validation to skip .trk header check since mock file is tiny
            with patch.object(downloader, "_validate_downloaded_file"):
                files = downloader.download(tmp_path)

                assert len(files) == 1
                assert files[0].exists()
                assert files[0].name == "tractogram.trk"


class TestGithubReleaseDownloader:
    """Unit tests for GithubReleaseDownloader."""

    def test_github_downloader_no_api_key_needed(self):
        """GithubReleaseDownloader should create instance without any API key."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.github import GithubReleaseDownloader

        source = CONNECTOME_SOURCES["hcp1065"]
        downloader = GithubReleaseDownloader(source)

        assert downloader.source == source

    def test_github_downloader_requires_download_url(self, tmp_path):
        """GithubReleaseDownloader should raise DownloadError if no download_url."""
        from lacuna.core.exceptions import DownloadError
        from lacuna.io.downloaders import ConnectomeSource
        from lacuna.io.downloaders.github import GithubReleaseDownloader

        source = ConnectomeSource(
            name="test",
            display_name="Test",
            type="structural",
            description="Test",
            source_type="github",
            download_url=None,
        )

        downloader = GithubReleaseDownloader(source)

        with pytest.raises(DownloadError) as exc_info:
            downloader.download(tmp_path)

        assert "No download_url configured" in str(exc_info.value)

    def test_github_downloader_extracts_filename(self):
        """GithubReleaseDownloader should extract filename from URL."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.github import GithubReleaseDownloader

        source = CONNECTOME_SOURCES["hcp1065"]
        downloader = GithubReleaseDownloader(source)

        filename = downloader._get_filename_from_url(source.download_url)
        assert filename == "hcp1065_avg_tracts_trk.zip"

    def test_github_download_with_mock(self, tmp_path):
        """GithubReleaseDownloader should download a file and pass integrity checks."""
        import hashlib
        from dataclasses import replace

        import requests

        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.github import GithubReleaseDownloader

        # Mock body; pin the source sha256 to its digest so the verification passes.
        body = b"fake zip data"
        source = replace(CONNECTOME_SOURCES["hcp1065"], sha256=hashlib.sha256(body).hexdigest())
        downloader = GithubReleaseDownloader(source)

        # Content-Length must match the body length so the truncation guard accepts it.
        mock_response = MagicMock()
        mock_response.headers = {
            "content-length": str(len(body)),
            "content-type": "application/zip",
        }
        mock_response.iter_content.return_value = [body]

        with patch.object(requests, "get", return_value=mock_response):
            files = downloader.download(tmp_path)

            assert len(files) == 1
            assert files[0].exists()
            assert files[0].name == "hcp1065_avg_tracts_trk.zip"

    def test_github_download_detects_checksum_mismatch(self, tmp_path):
        """A body whose sha256 differs from the pinned hash must raise."""
        from dataclasses import replace

        import pytest
        import requests

        from lacuna.core.exceptions import DownloadError
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.github import GithubReleaseDownloader

        body = b"tampered content"
        source = replace(CONNECTOME_SOURCES["hcp1065"], sha256="0" * 64)
        downloader = GithubReleaseDownloader(source)
        mock_response = MagicMock()
        mock_response.headers = {
            "content-length": str(len(body)),
            "content-type": "application/zip",
        }
        mock_response.iter_content.return_value = [body]

        with patch.object(requests, "get", return_value=mock_response):
            with pytest.raises(DownloadError, match="Checksum mismatch"):
                downloader.download(tmp_path)

    def test_github_download_detects_truncation(self, tmp_path):
        """A short read (bytes received != Content-Length) must raise rather than
        silently accept a truncated download (no sha256 is published for this asset)."""
        import pytest
        import requests

        from lacuna.core.exceptions import DownloadError
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.github import GithubReleaseDownloader

        downloader = GithubReleaseDownloader(CONNECTOME_SOURCES["hcp1065"])
        mock_response = MagicMock()
        mock_response.headers = {"content-length": "1000", "content-type": "application/zip"}
        mock_response.iter_content.return_value = [b"short"]  # 5 bytes, not 1000

        with patch.object(requests, "get", return_value=mock_response):
            with pytest.raises(DownloadError, match="Incomplete download"):
                downloader.download(tmp_path)

    def test_github_download_skips_existing(self, tmp_path):
        """GithubReleaseDownloader should skip already downloaded files."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES
        from lacuna.io.downloaders.github import GithubReleaseDownloader

        source = CONNECTOME_SOURCES["hcp1065"]
        downloader = GithubReleaseDownloader(source)

        # Create existing file
        existing = tmp_path / "hcp1065_avg_tracts_trk.zip"
        existing.write_bytes(b"existing data")

        files = downloader.download(tmp_path)

        assert len(files) == 1
        assert files[0] == existing


class TestGetApiKey:
    """Unit tests for get_api_key helper function."""

    def test_get_api_key_prefers_cli_arg(self):
        """get_api_key should prefer CLI argument over env var."""
        from lacuna.io.downloaders import get_api_key

        with patch.dict("os.environ", {"DATAVERSE_API_KEY": "env-key"}):
            result = get_api_key(cli_key="cli-key")
            assert result == "cli-key"

    def test_get_api_key_falls_back_to_env(self):
        """get_api_key should use env var if no CLI arg."""
        from lacuna.io.downloaders import get_api_key

        with patch.dict("os.environ", {"DATAVERSE_API_KEY": "env-key"}):
            result = get_api_key(cli_key=None)
            assert result == "env-key"

    def test_get_api_key_returns_none_if_not_found(self):
        """get_api_key should return None if no key found anywhere."""
        from lacuna.io.downloaders import get_api_key

        with patch.dict("os.environ", {}, clear=True):
            result = get_api_key(cli_key=None)
            assert result is None


class TestConnectomeSources:
    """Unit tests for CONNECTOME_SOURCES registry."""

    def test_gsp1000_source_configuration(self):
        """GSP1000 source should have correct configuration."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES

        gsp = CONNECTOME_SOURCES["gsp1000"]

        assert gsp.name == "gsp1000"
        assert gsp.type == "functional"
        assert gsp.source_type == "dataverse"
        assert gsp.persistent_id is not None
        assert "doi:" in gsp.persistent_id
        assert gsp.n_subjects == 1000
        assert gsp.estimated_size_gb > 0

    def test_dtor985_source_configuration(self):
        """dTOR985 source should have correct configuration."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES

        dtor = CONNECTOME_SOURCES["dtor985"]

        assert dtor.name == "dtor985"
        assert dtor.type == "structural"
        assert dtor.source_type == "figshare"
        assert dtor.article_id == 25209947
        assert dtor.n_subjects == 985
        assert dtor.n_subjects == 985
        assert dtor.estimated_size_gb > 0

    def test_hcp1065_source_configuration(self):
        """HCP1065 source should have correct configuration."""
        from lacuna.io.downloaders import CONNECTOME_SOURCES

        hcp = CONNECTOME_SOURCES["hcp1065"]

        assert hcp.name == "hcp1065"
        assert hcp.type == "structural"
        assert hcp.source_type == "github"
        assert hcp.download_url is not None
        assert "github.com" in hcp.download_url
        assert hcp.n_subjects == 1065
        assert hcp.space == "MNI152NLin2009cAsym"
        assert hcp.estimated_size_gb > 0
