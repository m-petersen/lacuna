"""Bundled NiSpace mRNA dataset metadata pinned to one NiSpace-data commit.

Loads ``dataset.json``, which names the AHBA expression tables, the
parcellations they are defined on, and where gene-set collections live, all
at a fixed upstream commit so a rebuild is reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_DATASET_PATH = Path(__file__).parent / "dataset.json"


def load_dataset() -> dict[str, Any]:
    """Load the bundled mRNA dataset metadata."""
    with _DATASET_PATH.open() as f:
        return json.load(f)


def _url(path: str) -> str:
    dataset = load_dataset()
    return dataset["url_template"].format(commit=dataset["nispace_commit"], path=path)


def _check_parcellation(parcellation: str) -> dict[str, Any]:
    dataset = load_dataset()
    if parcellation not in dataset["parcellations"]:
        known = ", ".join(dataset["parcellations"])
        raise KeyError(f"Unknown parcellation {parcellation!r} (known: {known})")
    return dataset


def table_url(parcellation: str) -> str:
    """Raw URL for a parcellation's gene x parcel expression table."""
    dataset = _check_parcellation(parcellation)
    return _url(dataset["table_path_template"].format(parcellation=parcellation))


def parcellation_urls(parcellation: str) -> tuple[str, str]:
    """``(image_url, labels_url)`` for NiSpace's own parcellation files.

    NiSpace's parcellation label order matches its table column order
    exactly, so painting with these makes the join correct by construction.
    lacuna's own atlas registry is deliberately not involved: its Schaefer
    sub-region names differ from NiSpace's, and its Tian block is ordered
    right hemisphere first where NiSpace's is left, so a name- or
    index-based join would silently mismatch parcels.
    """
    dataset = _check_parcellation(parcellation)
    return (
        _url(dataset["parcellation_image_template"].format(parcellation=parcellation)),
        _url(dataset["parcellation_labels_template"].format(parcellation=parcellation)),
    )


def collection_url(collection: str) -> str:
    """Raw URL for a gene-set collection file."""
    dataset = load_dataset()
    return _url(dataset["collection_path_template"].format(collection=collection))


def hashes_url() -> str:
    """Raw URL for ``file_hashes.json`` at the pinned commit."""
    dataset = load_dataset()
    return _url(dataset["hashes_path"])
