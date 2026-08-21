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
