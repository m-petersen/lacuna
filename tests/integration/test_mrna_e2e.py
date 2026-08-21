"""End-to-end test of the transcriptomic reference-data pipeline against the
real NiSpace mRNA data (:mod:`lacuna.reference.mrna`).

Every piece of Phase 2 (download, parcellation merge, table join, collection
parsing, gene-set-to-parcel collapse, painting, save/load) is unit-tested
offline against synthetic fixtures: three genes, three parcels, two-voxel
images. That proves the *logic*. It says nothing about whether the pipeline
survives contact with the actual AHBA data NiSpace curates -- 11,059 genes x
432 parcels, painted into a 182x218x182 1mm grid, with real donor-coverage
gaps and real per-gene variance.

This test is network-only and opt-in (see ``tests/conftest.py``, around line
28: skipped unless ``--run-network`` or ``LACUNA_TEST_NETWORK=1``). The
logic it exercises is already covered offline with a mocked HTTP layer and
tiny fixtures; what remains when this runs for real is an upstream-drift
canary plus a scale check that only appears with the full 11,059 x 432
table -- e.g. AHBA donor-coverage gaps in the parcellation footprint,
which no three-parcel fixture can reproduce.

Uses ``CellTypesPsychEncodeTPM``: the dataset's default collection (24 gene
sets), small enough to paint (2 profiles x 24 sets = 48 whole-brain volumes
at 1mm) in a bounded time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lacuna.reference.mrna.build import build_mrna_set
from lacuna.reference.mrna.collections import parse_collection
from lacuna.reference.mrna.fetch import ensure_mrna_inputs
from lacuna.reference.mrna.parcels import combine_parcellations, combine_tables
from lacuna.reference.store import load_set

pytestmark = [pytest.mark.integration, pytest.mark.requires_network]

COLLECTION = "CellTypesPsychEncodeTPM"
N_PARCELS = 432


# ----------------------------------------------------------------------
# One expensive build, shared by every assertion below.
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def mrna_pipeline(tmp_path_factory):
    cache_dir = tmp_path_factory.mktemp("mrna_cache")
    output_dir = tmp_path_factory.mktemp("mrna_out")

    inputs = ensure_mrna_inputs(cache_dir, collection=COLLECTION)
    refset = build_mrna_set(inputs, name="mrna", output_dir=output_dir)

    return {"inputs": inputs, "refset": refset, "output_dir": output_dir}


def _ordered_names(labels_path) -> list[str]:
    """Bare-name-per-line labels, in (1-based) index order.

    Mirrors ``lacuna.reference.mrna.build._ordered_names`` (private):
    NiSpace's own parcellation label files use this layout (see
    ``lacuna.data.mrna.parcellation_urls``'s docstring).
    """
    from pathlib import Path

    return [line.strip() for line in Path(labels_path).read_text().splitlines() if line.strip()]


@pytest.fixture(scope="module")
def uncovered_parcel_names(mrna_pipeline) -> list[str]:
    """Names of parcels that are all-NaN across every gene in the combined
    cortical+subcortical expression table -- i.e. no AHBA donor coverage."""
    inputs = mrna_pipeline["inputs"]
    cortical_names = _ordered_names(inputs["cortical_labels"])
    subcortical_names = _ordered_names(inputs["subcortical_labels"])

    import nibabel as nib

    _, labels = combine_parcellations(
        nib.load(str(inputs["cortical_image"])),
        cortical_names,
        nib.load(str(inputs["subcortical_image"])),
        subcortical_names,
    )
    cortical_table = pd.read_csv(inputs["cortical_table"], index_col=0)
    subcortical_table = pd.read_csv(inputs["subcortical_table"], index_col=0)
    table = combine_tables(cortical_table, subcortical_table, labels)

    all_nan = table.columns[table.isna().all(axis=0)]
    return list(all_nan)


# ----------------------------------------------------------------------
# 1. Target count matches the collection's gene-set count.
# ----------------------------------------------------------------------


def test_target_count_matches_the_collection(mrna_pipeline):
    gene_sets = parse_collection(mrna_pipeline["inputs"]["collection"])
    assert len(mrna_pipeline["refset"].targets) == len(gene_sets)


# ----------------------------------------------------------------------
# 2. The combined parcellation has 432 labels.
# ----------------------------------------------------------------------


def test_painted_parcellation_has_432_labels(mrna_pipeline):
    labels_path = mrna_pipeline["output_dir"] / "parcellation.txt"
    names = _ordered_names(labels_path)
    assert len(names) == N_PARCELS


# ----------------------------------------------------------------------
# 3. Every target has both a pattern map and a density entry.
# ----------------------------------------------------------------------


def test_every_target_has_both_profiles(mrna_pipeline):
    refset = mrna_pipeline["refset"]
    for target in refset.targets:
        assert refset.pattern_map(target) is not None
        assert target in refset.density_maps


# ----------------------------------------------------------------------
# 4. Densities are non-negative everywhere -- the structural lens'
#    precondition.
# ----------------------------------------------------------------------


def test_densities_are_non_negative(mrna_pipeline):
    refset = mrna_pipeline["refset"]
    negative = []
    for target in refset.targets:
        data = np.asarray(refset.density_maps[target].dataobj)
        if not (data >= 0).all():
            negative.append((target, float(data.min())))
    assert not negative, f"negative density voxel(s) found: {negative}"


# ----------------------------------------------------------------------
# 5. Unpainted parcels (no AHBA coverage) stay exactly 0.0 -- not a
#    fabricated value.
# ----------------------------------------------------------------------


def test_unpainted_parcels_are_exactly_zero(mrna_pipeline, uncovered_parcel_names):
    assert uncovered_parcel_names, "expected at least one all-NaN parcel in the real AHBA table"

    import nibabel as nib

    output_dir = mrna_pipeline["output_dir"]
    labels_path = output_dir / "parcellation.txt"
    parc_names = _ordered_names(labels_path)
    name_to_index = {name: i + 1 for i, name in enumerate(parc_names)}

    parc_img = nib.load(str(output_dir / "parcellation.nii.gz"))
    parc_data = np.asarray(parc_img.dataobj).astype(int)

    refset = mrna_pipeline["refset"]
    any_target = refset.targets[0]
    density_data = np.asarray(refset.density_maps[any_target].dataobj)

    for name in uncovered_parcel_names:
        index = name_to_index[name]
        voxels = density_data[parc_data == index]
        assert voxels.size > 0, f"parcel {name!r} has no voxels in the painted image"
        assert (voxels == 0.0).all(), f"parcel {name!r} carries non-zero density: {voxels}"


# ----------------------------------------------------------------------
# 6. Round trip through the store.
# ----------------------------------------------------------------------


def test_round_trips_through_the_store(mrna_pipeline):
    refset = mrna_pipeline["refset"]
    loaded = load_set(mrna_pipeline["output_dir"])

    assert sorted(loaded.targets) == sorted(refset.targets)
    assert set(loaded.density_maps) == set(refset.density_maps)

    ijk = np.array([[10, 10, 10]])
    for target in refset.targets:
        assert loaded.density_values(target, ijk) == pytest.approx(
            refset.density_values(target, ijk)
        )


# ----------------------------------------------------------------------
# 7. Patterns are centred: each target's pattern, averaged over the
#    parcels it covers, is near zero (each gene was z-scored before
#    averaging).
# ----------------------------------------------------------------------


def test_patterns_are_centred_over_covered_parcels(mrna_pipeline):
    refset = mrna_pipeline["refset"]
    offenders = []
    for target in refset.targets:
        data = np.asarray(refset.pattern_map(target).dataobj)
        covered = data[data != 0.0]
        assert covered.size > 0, f"target {target!r} paints no voxels"
        mean = float(covered.mean())
        if abs(mean) >= 0.5:
            offenders.append((target, mean))
    assert not offenders, f"pattern mean(s) not near zero: {offenders}"
