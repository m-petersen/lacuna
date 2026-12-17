"""The `lacuna fetch mrna` CLI target."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from lacuna.cli.main import main
from lacuna.cli.parser import build_parser


class TestParser:
    def test_mrna_is_a_known_target(self):
        args = build_parser().parse_args(["fetch", "mrna", "--collection", "SynGO"])
        assert args.collection == "SynGO"

    def test_collection_defaults_to_the_dataset_default(self):
        from lacuna.data.mrna import load_dataset

        args = build_parser().parse_args(["fetch", "mrna"])
        assert args.collection == load_dataset()["default_collection"]

    def test_collection_and_collection_file_are_mutually_exclusive(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(
                ["fetch", "mrna", "--collection", "SynGO", "--collection-file", "x.txt"]
            )

    def test_bundled_collection_and_collection_file_are_mutually_exclusive(self):
        """The mutex group is on the flags, not the value -- a bundled name
        wired through --collection still trips it."""
        with pytest.raises(SystemExit):
            build_parser().parse_args(
                ["fetch", "mrna", "--collection", "nt-genes", "--collection-file", "x.txt"]
            )

    def test_mrna_is_hidden_from_the_fetch_listing(self, capsys):
        """Still fetchable, but hidden until lesion transcriptome profiling."""
        main(["fetch", "--list"])
        assert "mrna" not in capsys.readouterr().out


class TestCommand:
    def test_passes_the_chosen_collection_through(self, tmp_path):
        with (
            patch("lacuna.reference.mrna.fetch.ensure_mrna_inputs") as ensure,
            patch("lacuna.reference.mrna.build.build_mrna_set") as build,
        ):
            ensure.return_value = {"collection": tmp_path / "c.collect"}
            code = main(
                ["fetch", "mrna", "--collection", "SynGO", "--output-dir", str(tmp_path / "out")]
            )
        assert code == 0
        assert ensure.call_args.kwargs["collection"] == "SynGO"
        assert build.called

    def test_a_bundled_collection_skips_the_download(self, tmp_path):
        """'nt-genes' is shipped with lacuna itself; --collection nt-genes
        must not attempt to download a NiSpace collection of that name."""
        with (
            patch("lacuna.reference.mrna.fetch.ensure_mrna_inputs") as ensure,
            patch("lacuna.reference.mrna.build.build_mrna_set") as build,
        ):
            ensure.return_value = {}
            code = main(
                [
                    "fetch",
                    "mrna",
                    "--collection",
                    "nt-genes",
                    "--output-dir",
                    str(tmp_path / "out"),
                ]
            )
        assert code == 0
        assert ensure.call_args.kwargs["collection"] is None
        assert build.call_args.kwargs.get("bundled_collection") == "nt-genes"

    def test_collection_file_skips_the_download_of_a_collection(self, tmp_path):
        genes = tmp_path / "mine.txt"
        genes.write_text("GFAP\nAQP4\n")
        with (
            patch("lacuna.reference.mrna.fetch.ensure_mrna_inputs") as ensure,
            patch("lacuna.reference.mrna.build.build_mrna_set") as build,
        ):
            ensure.return_value = {}
            code = main(
                [
                    "fetch",
                    "mrna",
                    "--collection-file",
                    str(genes),
                    "--output-dir",
                    str(tmp_path / "out"),
                ]
            )
        assert code == 0
        assert ensure.call_args.kwargs["collection"] is None
        assert build.called

    def test_a_missing_collection_file_is_an_error(self, tmp_path):
        code = main(
            [
                "fetch",
                "mrna",
                "--collection-file",
                str(tmp_path / "absent.txt"),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )
        assert code != 0

    def test_a_download_failure_returns_non_zero(self, tmp_path):
        from lacuna.reference.errors import ReferenceSetError

        with patch(
            "lacuna.reference.mrna.fetch.ensure_mrna_inputs",
            side_effect=ReferenceSetError("network down"),
        ):
            code = main(["fetch", "mrna", "--output-dir", str(tmp_path / "out")])
        assert code != 0
