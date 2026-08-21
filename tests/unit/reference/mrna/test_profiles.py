"""Collapsing genes into set-level parcel profiles."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.mrna.profiles import build_profiles


def _table(rows):
    """``{gene: [p1, p2, p3]}`` -> a gene x parcel frame."""
    return pd.DataFrame.from_dict(rows, orient="index", columns=["p1", "p2", "p3"])


class TestPattern:
    def test_pattern_is_the_mean_of_per_gene_zscores(self):
        table = _table({"A": [1.0, 2.0, 3.0], "B": [10.0, 20.0, 30.0]})
        pattern, _ = build_profiles(table, {"S": {"A": 1.0, "B": 1.0}})
        # identical SHAPE, different scale: z-scoring makes them the same
        assert pattern.loc["S"].to_numpy() == pytest.approx([-1.0, 0.0, 1.0])

    def test_scale_alone_does_not_change_the_pattern(self):
        """The property that motivates z-scoring at all."""
        small = _table({"A": [1.0, 2.0, 3.0]})
        large = _table({"A": [100.0, 200.0, 300.0]})
        a, _ = build_profiles(small, {"S": {"A": 1.0}})
        b, _ = build_profiles(large, {"S": {"A": 1.0}})
        assert a.loc["S"].to_numpy() == pytest.approx(b.loc["S"].to_numpy())

    def test_weights_scale_each_gene(self):
        table = _table({"A": [1.0, 2.0, 3.0], "B": [3.0, 2.0, 1.0]})
        equal, _ = build_profiles(table, {"S": {"A": 1.0, "B": 1.0}})
        skewed, _ = build_profiles(table, {"S": {"A": 3.0, "B": 1.0}})
        # opposite shapes cancel when equally weighted
        assert equal.loc["S"].to_numpy() == pytest.approx([0.0, 0.0, 0.0])
        # weighting A up lets its rising shape win
        assert skewed.loc["S", "p3"] > 0

    def test_a_flat_gene_contributes_nothing_rather_than_nan(self):
        """A gene with no spread has no z-score; it must not poison the set."""
        table = _table({"A": [1.0, 2.0, 3.0], "FLAT": [5.0, 5.0, 5.0]})
        pattern, _ = build_profiles(table, {"S": {"A": 1.0, "FLAT": 1.0}})
        assert not pattern.loc["S"].isna().any()
        assert pattern.loc["S"].to_numpy() == pytest.approx([-1.0, 0.0, 1.0])


class TestDensity:
    def test_density_is_the_mean_of_raw_values(self):
        table = _table({"A": [1.0, 2.0, 3.0], "B": [3.0, 4.0, 5.0]})
        _, density = build_profiles(table, {"S": {"A": 1.0, "B": 1.0}})
        assert density.loc["S"].to_numpy() == pytest.approx([2.0, 3.0, 4.0])

    def test_density_stays_non_negative(self):
        """The structural lens' precondition: it multiplies endpoint values."""
        table = _table({"A": [0.1, 0.5, 0.9], "B": [0.0, 0.2, 0.4]})
        _, density = build_profiles(table, {"S": {"A": 1.0, "B": 1.0}})
        assert (density.to_numpy() >= 0).all()


class TestMissingData:
    def test_missing_cells_are_skipped_per_parcel(self):
        table = _table({"A": [1.0, np.nan, 3.0], "B": [5.0, 6.0, 7.0]})
        _, density = build_profiles(table, {"S": {"A": 1.0, "B": 1.0}})
        assert density.loc["S", "p2"] == pytest.approx(6.0)  # B only

    def test_a_parcel_with_no_finite_gene_stays_nan(self):
        """NOT a fabricated zero -- the scoring layer reads zero as background."""
        table = _table({"A": [1.0, np.nan, 3.0]})
        _, density = build_profiles(table, {"S": {"A": 1.0}})
        assert np.isnan(density.loc["S", "p2"])

    def test_genes_absent_from_the_table_are_reported_and_skipped(self, caplog):
        table = _table({"A": [1.0, 2.0, 3.0]})
        with caplog.at_level("INFO"):
            pattern, _ = build_profiles(table, {"S": {"A": 1.0, "GHOST": 1.0}})
        assert not pattern.loc["S"].isna().all()
        assert "GHOST" in caplog.text or "1" in caplog.text

    def test_a_set_losing_every_gene_is_dropped(self, caplog):
        table = _table({"A": [1.0, 2.0, 3.0]})
        with caplog.at_level("WARNING"):
            pattern, density = build_profiles(table, {"S": {"A": 1.0}, "Lost": {"GHOST": 1.0}})
        assert list(pattern.index) == ["S"]
        assert list(density.index) == ["S"]
        assert "Lost" in caplog.text

    def test_every_set_lost_raises(self):
        table = _table({"A": [1.0, 2.0, 3.0]})
        with pytest.raises(ReferenceSetError, match="no gene"):
            build_profiles(table, {"Lost": {"GHOST": 1.0}})


class TestDeclaredEmpty:
    """A set with ``{}`` -- no genes listed at all -- is a collection's own
    intentional placeholder axis (bundled collections use this to keep an
    axis set aligned with another pipeline's, e.g. nt-genes), distinct from
    a set that LISTED genes but lost every one of them to the table."""

    def test_a_declared_empty_set_survives_as_all_nan(self):
        table = _table({"A": [1.0, 2.0, 3.0]})
        pattern, density = build_profiles(table, {"S": {"A": 1.0}, "Placeholder": {}})
        assert list(pattern.index) == ["S", "Placeholder"]
        assert list(density.index) == ["S", "Placeholder"]
        assert np.isnan(pattern.loc["Placeholder"]).all()
        assert np.isnan(density.loc["Placeholder"]).all()

    def test_a_declared_empty_set_is_not_warned_about(self, caplog):
        """It is intentional, not an accident -- no 'dropping it' warning."""
        table = _table({"A": [1.0, 2.0, 3.0]})
        with caplog.at_level("WARNING"):
            build_profiles(table, {"S": {"A": 1.0}, "Placeholder": {}})
        assert "Placeholder" not in caplog.text

    def test_a_set_losing_every_listed_gene_is_still_dropped_not_kept(self, caplog):
        """Distinguishes 'declared empty' from 'lost to the table': a set
        that LISTED a gene still gets the drop-and-warn treatment."""
        table = _table({"A": [1.0, 2.0, 3.0]})
        with caplog.at_level("WARNING"):
            pattern, density = build_profiles(table, {"S": {"A": 1.0}, "Lost": {"GHOST": 1.0}})
        assert list(pattern.index) == ["S"]
        assert list(density.index) == ["S"]
        assert "Lost" in caplog.text

    def test_all_declared_empty_still_raises(self):
        """Nothing could ever be scored, so this should raise just like the
        all-lost case, not silently produce an all-NaN reference set."""
        table = _table({"A": [1.0, 2.0, 3.0]})
        with pytest.raises(ReferenceSetError, match="no gene"):
            build_profiles(table, {"Placeholder1": {}, "Placeholder2": {}})

    def test_a_mix_of_declared_empty_and_scored_does_not_raise(self):
        table = _table({"A": [1.0, 2.0, 3.0]})
        pattern, _ = build_profiles(table, {"S": {"A": 1.0}, "Placeholder": {}})
        assert not pattern.loc["S"].isna().all()


class TestShape:
    def test_both_frames_are_sets_by_parcels_in_table_column_order(self):
        table = _table({"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]})
        pattern, density = build_profiles(table, {"S1": {"A": 1.0}, "S2": {"B": 1.0}})
        for frame in (pattern, density):
            assert list(frame.index) == ["S1", "S2"]
            assert list(frame.columns) == ["p1", "p2", "p3"]


class TestScaleGuard:
    def test_too_many_sets_is_refused(self):
        from lacuna.reference.mrna.profiles import MAX_GENE_SETS, check_set_count

        with pytest.raises(ReferenceSetError, match="MAX_GENE_SETS"):
            check_set_count({f"S{i}": {"A": 1.0} for i in range(MAX_GENE_SETS + 1)})

    def test_a_curated_collection_passes(self):
        """CellTypesPsychEncodeTPM's real size."""
        from lacuna.reference.mrna.profiles import check_set_count

        check_set_count({f"S{i}": {"A": 1.0} for i in range(24)})

    def test_exactly_the_limit_passes(self):
        from lacuna.reference.mrna.profiles import MAX_GENE_SETS, check_set_count

        check_set_count({f"S{i}": {"A": 1.0} for i in range(MAX_GENE_SETS)})

    def test_the_error_names_workable_alternatives(self):
        from lacuna.reference.mrna.profiles import MAX_GENE_SETS, check_set_count

        with pytest.raises(ReferenceSetError) as excinfo:
            check_set_count({f"S{i}": {"A": 1.0} for i in range(MAX_GENE_SETS + 1)})
        message = str(excinfo.value)
        assert "CellTypesPsychEncodeTPM" in message
        assert "CorticalLayers" in message

    def test_build_profiles_applies_the_guard(self):
        """The guard must fire before any work is done, not after."""
        from lacuna.reference.mrna.profiles import MAX_GENE_SETS, build_profiles

        table = _table({"A": [1.0, 2.0, 3.0]})
        oversized = {f"S{i}": {"A": 1.0} for i in range(MAX_GENE_SETS + 1)}
        with pytest.raises(ReferenceSetError, match="MAX_GENE_SETS"):
            build_profiles(table, oversized)


class TestCoverageReporting:
    def test_user_supplied_missing_genes_are_a_warning_naming_them(self, caplog):
        table = _table({"A": [1.0, 2.0, 3.0]})
        with caplog.at_level("WARNING"):
            build_profiles(
                table,
                {"mine": {"A": 1.0, "GHOST1": 1.0, "GHOST2": 1.0}},
                user_supplied=True,
            )
        assert "GHOST1" in caplog.text
        assert "GHOST2" in caplog.text

    def test_curated_missing_genes_stay_at_info(self, caplog):
        table = _table({"A": [1.0, 2.0, 3.0]})
        with caplog.at_level("WARNING"):
            build_profiles(table, {"Astro": {"A": 1.0, "GHOST": 1.0}})
        assert "GHOST" not in caplog.text

    def test_a_long_missing_list_is_truncated(self, caplog):
        table = _table({"A": [1.0, 2.0, 3.0]})
        missing = {f"GHOST{i}": 1.0 for i in range(30)}
        with caplog.at_level("WARNING"):
            build_profiles(table, {"mine": {"A": 1.0, **missing}}, user_supplied=True)
        assert "..." in caplog.text
