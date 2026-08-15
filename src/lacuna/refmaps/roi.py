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
    seen_at: dict[str, int] = {}
    for lineno, raw_line in enumerate(Path(labels_path).read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise RefmapError(
                f"Malformed label line {lineno} in {labels_path}: {raw_line!r} "
                "(expected '<index> <name>')"
            )
        idx, name = parts
        try:
            index = int(idx)
        except ValueError:
            raise RefmapError(
                f"Malformed label line {lineno} in {labels_path}: {raw_line!r} "
                f"(index {idx!r} is not an integer)"
            ) from None
        name = name.strip()
        if name in seen_at:
            raise RefmapError(
                f"Duplicate region name {name!r} in {labels_path}: lines "
                f"{seen_at[name]} and {lineno}"
            )
        seen_at[name] = lineno
        mapping[name] = index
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
    """Paint per-region values into parcels, one voxel map per target column.

    Painting is done via a per-target lookup table (LUT) indexed by parcel
    label rather than one full-volume boolean mask per region, which keeps
    this tractable at atlas scale (e.g. AHBA-derived tables with thousands
    of regions).

    Note
    ----
    Voxels outside any painted region are exactly ``0.0`` -- the same value
    a region could legitimately be painted with. Exact-zero values in a
    resulting map are therefore indistinguishable from unpainted background;
    scoring functions in this package treat zeros as background for this
    reason (see :mod:`lacuna.refmaps.scoring`).
    """
    import pandas as pd

    df = pd.read_csv(table_path, sep="\t")
    if "region" not in df.columns:
        raise RefmapError(f"ROI table {table_path} needs a 'region' column")
    targets = [c for c in df.columns if c != "region"]
    if not targets:
        raise RefmapError(f"ROI table {table_path} has no target columns")

    dup_mask = df["region"].astype(str).duplicated()
    if dup_mask.any():
        dupes = sorted(set(df.loc[dup_mask, "region"].astype(str)))
        raise RefmapError(f"ROI table {table_path} has duplicate region rows: {', '.join(dupes)}")

    label_map = _read_labels(parcellation_labels)
    unknown = sorted(set(df["region"].astype(str)) - set(label_map))
    if unknown:
        raise RefmapError(
            f"ROI table regions not found in parcellation labels: " f"{', '.join(unknown)}"
        )

    parc = nib.load(parcellation_img)
    parc_data = np.asarray(parc.dataobj).astype(int)
    if parc_data.size and int(parc_data.min()) < 0:
        raise RefmapError(
            f"Parcellation {parcellation_img} has negative label(s) "
            f"(min={int(parc_data.min())}); negative labels would wrap the "
            "painting lookup table."
        )
    max_label = int(max(int(parc_data.max()) if parc_data.size else 0, max(label_map.values())))

    maps: dict[str, nib.Nifti1Image] = {}
    for target in targets:
        values = pd.to_numeric(df[target], errors="coerce")
        if values.isna().any():
            raise RefmapError(f"Non-numeric values in target column '{target}'")
        lut = np.zeros(max_label + 1, dtype=np.float64)
        for region, value in zip(df["region"].astype(str), values, strict=True):
            lut[label_map[region]] = value
        painted = lut[parc_data].astype(np.float32)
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
