"""The pinned NiSpace mRNA dataset metadata."""

from __future__ import annotations

import pytest

from lacuna.data.mrna import (
    collection_url,
    load_dataset,
    parcellation_urls,
    table_url,
)


def test_dataset_pins_a_commit():
    dataset = load_dataset()
    assert len(dataset["nispace_commit"]) == 40
    assert dataset["default_collection"] == "CellTypesPsychEncodeTPM"


def test_parcellations_are_the_two_the_design_chose():
    dataset = load_dataset()
    assert dataset["parcellations"] == ["Schaefer400Parcels7Networks", "TianS2"]


def test_table_url_embeds_the_commit_and_parcellation():
    dataset = load_dataset()
    url = table_url("TianS2")
    assert dataset["nispace_commit"] in url
    assert url.endswith("dset-mrna_parc-TianS2.csv.gz")


def test_parcellation_urls_give_image_and_labels():
    image, labels = parcellation_urls("TianS2")
    assert image.endswith("parc-TianS2_space-MNI152NLin6Asym.label.nii.gz")
    assert labels.endswith("parc-TianS2_space-MNI152NLin6Asym.label.txt")


def test_collection_url_names_the_collection():
    assert collection_url("SynGO").endswith("collection-SynGO.collect")


def test_unknown_parcellation_raises():
    with pytest.raises(KeyError, match="Schaefer400Parcels7Networks"):
        table_url("NotAParcellation")
