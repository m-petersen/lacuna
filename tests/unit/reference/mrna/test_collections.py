"""Parsing NiSpace gene-set collection files."""

from __future__ import annotations

import json

import pytest

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.mrna.collections import parse_collection


class TestJsonCollections:
    def test_unweighted_sets_get_weight_one(self, tmp_path):
        path = tmp_path / "collection-Cells.collect"
        path.write_text(json.dumps({"Astro": ["GFAP", "AQP4"], "Micro": ["CX3CR1"]}))
        assert parse_collection(path) == {
            "Astro": {"GFAP": 1.0, "AQP4": 1.0},
            "Micro": {"CX3CR1": 1.0},
        }

    def test_duplicate_gene_in_a_set_is_collapsed(self, tmp_path):
        path = tmp_path / "c.collect"
        path.write_text(json.dumps({"Astro": ["GFAP", "GFAP"]}))
        assert parse_collection(path) == {"Astro": {"GFAP": 1.0}}

    def test_empty_set_is_dropped_with_a_warning(self, tmp_path, caplog):
        path = tmp_path / "c.collect"
        path.write_text(json.dumps({"Astro": ["GFAP"], "Empty": []}))
        with caplog.at_level("WARNING"):
            parsed = parse_collection(path)
        assert set(parsed) == {"Astro"}
        assert "Empty" in caplog.text


class TestWeightedCollections:
    def test_csv_weights_are_read(self, tmp_path):
        path = tmp_path / "collection-BrainSpanWeights.collect"
        path.write_text("set,map,weight\nprenatal-OFC,AAAS,0.3496\nprenatal-OFC,AADAT,0.4338\n")
        assert parse_collection(path) == {"prenatal-OFC": {"AAAS": 0.3496, "AADAT": 0.4338}}

    def test_non_numeric_weight_raises(self, tmp_path):
        path = tmp_path / "c.collect"
        path.write_text("set,map,weight\nA,GFAP,notanumber\n")
        with pytest.raises(ReferenceSetError, match="weight"):
            parse_collection(path)


class TestErrors:
    def test_unparseable_file_raises(self, tmp_path):
        path = tmp_path / "c.collect"
        path.write_text("this is neither JSON nor a weight table")
        with pytest.raises(ReferenceSetError, match="neither"):
            parse_collection(path)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(ReferenceSetError, match="not found"):
            parse_collection(tmp_path / "absent.collect")


class TestPlainGeneLists:
    def test_a_bare_list_is_one_set_named_after_the_file(self, tmp_path):
        path = tmp_path / "my_favourites.txt"
        path.write_text("GFAP\nAQP4\nSLC1A2\n")
        assert parse_collection(path) == {
            "my_favourites": {"GFAP": 1.0, "AQP4": 1.0, "SLC1A2": 1.0}
        }

    def test_comments_and_blanks_are_skipped(self, tmp_path):
        path = tmp_path / "genes.txt"
        path.write_text("# from Smith et al. 2024, Table S3\nGFAP\n\n  AQP4  \n")
        assert parse_collection(path) == {"genes": {"GFAP": 1.0, "AQP4": 1.0}}

    def test_a_trailing_comment_is_stripped(self, tmp_path):
        path = tmp_path / "genes.txt"
        path.write_text("GFAP  # astrocyte marker\nAQP4\n")
        assert parse_collection(path) == {"genes": {"GFAP": 1.0, "AQP4": 1.0}}

    def test_duplicates_are_collapsed(self, tmp_path):
        path = tmp_path / "genes.txt"
        path.write_text("GFAP\nGFAP\n")
        assert parse_collection(path) == {"genes": {"GFAP": 1.0}}

    def test_a_json_file_is_still_read_as_json(self, tmp_path):
        """The new format must not swallow the existing ones."""
        path = tmp_path / "sets.json"
        path.write_text(json.dumps({"Astro": ["GFAP"]}))
        assert parse_collection(path) == {"Astro": {"GFAP": 1.0}}

    def test_a_weighted_csv_is_still_read_as_weighted(self, tmp_path):
        path = tmp_path / "w.collect"
        path.write_text("set,map,weight\nA,GFAP,0.5\n")
        assert parse_collection(path) == {"A": {"GFAP": 0.5}}

    def test_an_empty_list_raises(self, tmp_path):
        path = tmp_path / "genes.txt"
        path.write_text("# nothing but a comment\n")
        with pytest.raises(ReferenceSetError, match="no gene"):
            parse_collection(path)

    def test_a_line_with_internal_whitespace_is_rejected(self, tmp_path):
        """Catches a TSV or a pasted table header being read as a gene name."""
        path = tmp_path / "genes.txt"
        path.write_text("GFAP\ngene symbol\n")
        with pytest.raises(ReferenceSetError, match="whitespace"):
            parse_collection(path)


def test_negative_weights_are_refused(tmp_path):
    """A negative weight can flip a density's sign and corrupt the structural lens.

    The density profile is a weighted mean of non-negative expression values,
    and the structural lens multiplies the values at a streamline's two
    endpoints -- so a negative density lets two target-poor endpoints score
    like two rich ones. The shipped NiSpace weighted collections are all
    strictly positive; a user's own signed collection must fail loudly rather
    than corrupt that lens.
    """
    path = tmp_path / "signed.collect"
    path.write_text("set,map,weight\nup,AAAS,0.5\ndown,AADAT,-0.4\n")
    with pytest.raises(ReferenceSetError, match="negative weight"):
        parse_collection(path)


def test_positive_weights_still_parse(tmp_path):
    path = tmp_path / "ok.collect"
    path.write_text("set,map,weight\ns1,AAAS,0.5\ns1,AADAT,0.4\n")
    assert parse_collection(path) == {"s1": {"AAAS": 0.5, "AADAT": 0.4}}
