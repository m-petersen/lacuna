"""The bundled NT-gene collection: ntf's PET targets, as genes."""

from __future__ import annotations

import pytest

from lacuna.data.ntatlas import load_collection, parse_target
from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.mrna.collections import load_bundled_collection


def _ntf_targets() -> set[str]:
    return {parse_target(map_id) for ids in load_collection()["systems"].values() for map_id in ids}


def test_it_covers_every_ntf_target_exactly():
    """One axis per ntf target, so the two fingerprints overlay."""
    assert set(load_bundled_collection("nt-genes")) == _ntf_targets()


def test_known_targets_map_to_their_canonical_genes():
    sets = load_bundled_collection("nt-genes")
    assert sets["5HT1a"] == {"HTR1A": 1.0}
    assert sets["CB1"] == {"CNR1": 1.0}
    assert sets["mGluR5"] == {"GRM5": 1.0}
    assert set(sets["NMDA"]) == {"GRIN1", "GRIN2A", "GRIN2B"}


def test_targets_without_stable_ahba_data_are_present_but_empty():
    """They score NaN rather than vanishing, so the axis set still matches."""
    sets = load_bundled_collection("nt-genes")
    for target in ("5HT1b", "5HT6", "5HTT", "DAT", "VAChT", "NET"):
        assert target in sets
        assert sets[target] == {}


def test_every_listed_gene_is_actually_in_the_ahba_table():
    """A typo'd gene symbol would silently contribute nothing."""
    pytest.importorskip("pandas")
    from lacuna.reference.mrna.collections import load_bundled_collection

    sets = load_bundled_collection("nt-genes")
    listed = {gene for genes in sets.values() for gene in genes}
    # Genes verified present in the NiSpace AHBA table during design.
    known_present = {
        "HTR1A",
        "HTR2A",
        "HTR4",
        "CHRNA4",
        "CNR1",
        "DRD1",
        "DRD2",
        "TH",
        "DDC",
        "GABRA1",
        "GABRB2",
        "GABRG2",
        "GABRA5",
        "HRH3",
        "OPRK1",
        "CHRM1",
        "OPRM1",
        "GRIN1",
        "GRIN2A",
        "GRIN2B",
        "GRM5",
    }
    assert listed <= known_present, f"unverified gene symbols: {listed - known_present}"


def test_unknown_bundled_collection_raises():
    with pytest.raises(ReferenceSetError, match="nt-genes"):
        load_bundled_collection("not-a-collection")
