"""Radar axis ordering follows the pipeline, not the data's domain."""

from __future__ import annotations

from lacuna.reference.pipelines import get_pipeline
from lacuna.viz.ntatlas import fingerprint_axis_order


class TestStrategySelection:
    def test_ntf_orders_by_neurotransmitter_system(self):
        assert get_pipeline("ntf").axis_strategy == "nt-system"

    def test_tf_orders_alphabetically(self):
        assert get_pipeline("tf").axis_strategy == "alphabetical"


class TestOrdering:
    def test_nt_system_ordering_is_unchanged(self):
        """ntf's radars must not move."""
        targets = ["MOR", "5HT1a", "D1", "GABAa", "CB1"]
        assert fingerprint_axis_order(targets, strategy="nt-system") == (
            fingerprint_axis_order(targets)
        )

    def test_alphabetical_ordering_sorts_by_name(self):
        targets = ["Oligo", "Astro", "Ex1 CortProject (L2/3)", "In1 (PV)"]
        assert fingerprint_axis_order(targets, strategy="alphabetical") == sorted(targets)

    def test_an_unknown_strategy_falls_back_rather_than_raising(self):
        targets = ["B", "A"]
        assert fingerprint_axis_order(targets, strategy="nonsense") == ["A", "B"]

    def test_gene_set_names_survive_nt_system_ordering(self):
        """Even misconfigured, it must not lose or duplicate an axis."""
        targets = ["Astro", "Ex1 CortProject (L2/3)"]
        assert sorted(fingerprint_axis_order(targets, strategy="nt-system")) == sorted(targets)
