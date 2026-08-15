"""Build a ReferenceMapSet from an ROI table painted onto a parcellation.

The ROI-level path of the ingestion spec: a TSV with a ``region`` column
and one numeric column per target, plus the parcellation that gives those
regions their voxels. Each parcel is painted with its value; the result is
ordinary voxel maps consumed identically by every lens.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from lacuna.refmaps.errors import RefmapError
from lacuna.refmaps.types import ReferenceMapSet


def _read_labels(labels_path: str | Path) -> dict[str, int]:
    """Parse '<index> <name>' lines -> {name: index}."""
    mapping: dict[str, int] = {}
    for line in Path(labels_path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        idx, name = line.split(maxsplit=1)
        mapping[name.strip()] = int(idx)
    return mapping


def build_set_from_roi_table(
    table_path: str | Path,
    *,
    parcellation_img: str | Path,
    parcellation_labels: str | Path,
    name: str,
    space: str,
    resolution: float,
    domain: str = "custom",
    zscore: bool = True,
) -> ReferenceMapSet:
    """Paint per-region values into parcels, one voxel map per target column."""
    import pandas as pd

    df = pd.read_csv(table_path, sep="\t")
    if "region" not in df.columns:
        raise RefmapError(f"ROI table {table_path} needs a 'region' column")
    targets = [c for c in df.columns if c != "region"]
    if not targets:
        raise RefmapError(f"ROI table {table_path} has no target columns")

    label_map = _read_labels(parcellation_labels)
    unknown = sorted(set(df["region"].astype(str)) - set(label_map))
    if unknown:
        raise RefmapError(
            f"ROI table regions not found in parcellation labels: " f"{', '.join(unknown)}"
        )

    parc = nib.load(parcellation_img)
    parc_data = np.asarray(parc.dataobj).astype(int)

    maps: dict[str, nib.Nifti1Image] = {}
    for target in targets:
        values = pd.to_numeric(df[target], errors="coerce")
        if values.isna().any():
            raise RefmapError(f"Non-numeric values in target column '{target}'")
        painted = np.zeros(parc_data.shape, dtype=np.float32)
        for region, value in zip(df["region"].astype(str), values, strict=True):
            painted[parc_data == label_map[region]] = value
        if zscore:
            nz = painted != 0
            if nz.any() and painted[nz].std() > 0:
                painted[nz] = (painted[nz] - painted[nz].mean()) / painted[nz].std()
        maps[target] = nib.Nifti1Image(painted, parc.affine)

    return ReferenceMapSet(
        name=name,
        maps=maps,
        space=space,
        resolution=resolution,
        domain=domain,
        metadata={
            "source": "roi_table",
            "table": str(table_path),
            "parcellation": str(parcellation_img),
        },
    )
