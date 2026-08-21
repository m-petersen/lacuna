"""Build a ReferenceMapSet from an ROI table painted onto a parcellation.

The ROI-level path of the ingestion spec: a TSV with a ``region`` column
and one numeric column per target, plus the parcellation that gives those
regions their voxels. Each parcel is painted with its value; the result is
ordinary voxel maps consumed identically by every lens.

Normalization of the painted maps is an explicit choice (``normalize``, see
:mod:`lacuna.reference.normalization`). Tables whose values were summarized
from already-normalized voxel maps should use ``normalize="none"``:
re-standardizing them over the parcellation footprint re-references the
targets and reorders the focal/structural fingerprints.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from lacuna.reference.errors import ReferenceSetError
from lacuna.reference.normalization import (
    DEFAULT_NORMALIZE,
    apply_normalization,
    validate_normalize,
)
from lacuna.reference.types import ReferenceMapSet


def _read_labels(labels_path: str | Path) -> dict[str, int]:
    """Parse a parcellation label file -> ``{name: index}``.

    Two layouts are accepted, and a file must use one of them throughout:

    - ``<index> <name>`` per line, the explicit form;
    - ``<name>`` per line, where the index is the 1-based position among
      the non-blank lines. This is what lacuna's bundled label files and
      NiSpace's parcellation label files use.

    A file that mixes the two is ambiguous -- ``12 34`` could be either --
    so it is refused rather than guessed at.
    """
    lines = [
        (lineno, line.strip())
        for lineno, line in enumerate(Path(labels_path).read_text().splitlines(), start=1)
        if line.strip()
    ]
    if not lines:
        raise ReferenceSetError(f"Label file {labels_path} is empty")

    def _is_indexed(text: str) -> bool:
        head = text.split(maxsplit=1)
        return len(head) == 2 and head[0].lstrip("+-").isdigit()

    indexed = [_is_indexed(text) for _, text in lines]
    if any(indexed) and not all(indexed):
        bad_lineno, bad_text = next(
            (lineno, text) for (lineno, text), flag in zip(lines, indexed, strict=True) if not flag
        )
        raise ReferenceSetError(
            f"Label file {labels_path} mixes '<index> <name>' and bare-name "
            f"lines: line {bad_lineno} is {bad_text!r}; use one layout throughout"
        )

    mapping: dict[str, int] = {}
    seen_at: dict[str, int] = {}
    for position, (lineno, text) in enumerate(lines, start=1):
        if all(indexed):
            idx, name = text.split(maxsplit=1)
            index, name = int(idx), name.strip()
        else:
            index, name = position, text
        if name in seen_at:
            raise ReferenceSetError(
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
    normalize: str = DEFAULT_NORMALIZE,
) -> ReferenceMapSet:
    """Paint per-region values into parcels, one voxel map per target column.

    Painting is done via a per-target lookup table (LUT) indexed by parcel
    label rather than one full-volume boolean mask per region, which keeps
    this tractable at atlas scale (e.g. AHBA-derived tables with thousands
    of regions).

    Parameters
    ----------
    normalize : {"common-support", "own-support", "none"}
        Normalization domain applied to the painted maps, recorded in the
        set's provenance (see :mod:`lacuna.reference.normalization`). The
        default ``"common-support"`` z-scores every painted map over the
        parcels that are nonzero in every target -- for a fully populated
        table, the parcellation footprint.

        **If the table's values already come from normalized maps, pass
        ``normalize="none"``.** The common case is summarizing an existing,
        already-normalized voxel set per parcel: re-standardizing those
        values over the parcellation footprint re-references every target to
        that footprint's mean/SD, which measurably reorders the focal and
        structural fingerprints (it accounted for 88-92% of the apparent
        "painting loss" for the structural lens and 51-77% for the focal
        lens in the ROI-vs-voxel experiment). Normalizing here is right only
        when the table carries raw, arbitrary-unit values.

    Note
    ----
    Voxels outside any painted region are exactly ``0.0`` -- the same value
    a region could legitimately be painted with. Exact-zero values in a
    resulting map are therefore indistinguishable from unpainted background;
    scoring functions in this package treat zeros as background for this
    reason (see :mod:`lacuna.reference.scoring`). A region whose value is
    ``NaN`` in the table (e.g. no donor coverage for that parcel) is left
    unpainted for the same reason, rather than raising: it is background,
    not a measurement. A malformed value (non-numeric where a number is
    expected) still raises.
    """
    import pandas as pd

    validate_normalize(normalize)

    df = pd.read_csv(table_path, sep="\t")
    if "region" not in df.columns:
        raise ReferenceSetError(f"ROI table {table_path} needs a 'region' column")
    targets = [c for c in df.columns if c != "region"]
    if not targets:
        raise ReferenceSetError(f"ROI table {table_path} has no target columns")

    dup_mask = df["region"].astype(str).duplicated()
    if dup_mask.any():
        dupes = sorted(set(df.loc[dup_mask, "region"].astype(str)))
        raise ReferenceSetError(
            f"ROI table {table_path} has duplicate region rows: {', '.join(dupes)}"
        )

    label_map = _read_labels(parcellation_labels)
    unknown = sorted(set(df["region"].astype(str)) - set(label_map))
    if unknown:
        raise ReferenceSetError(
            f"ROI table regions not found in parcellation labels: " f"{', '.join(unknown)}"
        )

    parc = nib.load(parcellation_img)
    parc_data = np.asarray(parc.dataobj).astype(int)
    if parc_data.size and int(parc_data.min()) < 0:
        raise ReferenceSetError(
            f"Parcellation {parcellation_img} has negative label(s) "
            f"(min={int(parc_data.min())}); negative labels would wrap the "
            "painting lookup table."
        )
    max_label = int(max(int(parc_data.max()) if parc_data.size else 0, max(label_map.values())))

    raw_arrays: dict[str, np.ndarray] = {}
    for target in targets:
        raw = df[target]
        values = pd.to_numeric(raw, errors="coerce")
        # Two different things arrive as NaN after coercion, and only one is
        # an error: a cell that was never a number (malformed input), versus
        # a region with no data (a genuine NaN in numeric input). The latter
        # is left unpainted -- exactly 0.0, which the scoring layer reads as
        # background rather than as a measurement of zero.
        malformed = values.isna() & raw.notna()
        if malformed.any():
            bad = sorted(set(df.loc[malformed, "region"].astype(str)))[:5]
            raise ReferenceSetError(
                f"Non-numeric value(s) in target column '{target}' for region(s): "
                f"{', '.join(bad)}"
            )
        lut = np.zeros(max_label + 1, dtype=np.float64)
        for region, value in zip(df["region"].astype(str), values, strict=True):
            if np.isnan(value):
                continue  # no data for this region: leave it as background
            lut[label_map[region]] = value
        raw_arrays[target] = lut[parc_data]

    processed, normalize_params = apply_normalization(
        raw_arrays, normalize, context=str(table_path)
    )
    maps: dict[str, nib.Nifti1Image] = {
        target: nib.Nifti1Image(data.astype(np.float32), parc.affine)
        for target, data in processed.items()
    }

    return ReferenceMapSet(
        name=name,
        maps=maps,
        space=space,
        resolution=resolution,
        domain=domain,
        metadata={
            "normalize": normalize,
            "normalize_params": normalize_params,
            # Same shape as build_reference_set's source descriptor (type /
            # path / parcellation) so save_set can persist one polymorphic
            # thing rather than special-casing per source kind -- and so the
            # parcellation identity survives a save/load round trip.
            "source": {
                "type": "roi_table",
                "path": str(table_path),
                "parcellation": str(parcellation_img),
            },
        },
    )
