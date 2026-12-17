"""Build a painted gene-set ``ReferenceMapSet`` from the fetched NiSpace inputs.

A gene set is painted TWICE, into two different volumes per target:

- **pattern**: the mean, over the set's genes, of each gene's per-parcel
  z-score (:func:`~lacuna.reference.mrna.profiles.build_profiles`). Read by
  the focal and functional lenses via
  :meth:`~lacuna.reference.types.ReferenceMapSet.pattern_map`.
- **density**: the mean, over the set's genes, of the RAW (never z-scored)
  expression values, which stay non-negative. Read by the structural lens
  via :meth:`~lacuna.reference.types.ReferenceMapSet.density_values`, which
  multiplies the values at a streamline's two endpoints and so must never
  see a z-score -- two target-poor endpoints (both negative) would then
  score identically to two target-rich ones.

The two cannot be derived from one another: each gene contributes its own
mean and SD to the pattern, so there is no single per-target affine map that
recovers density from pattern (unlike, say, an ROI table normalized as a
whole set, whose raw values are recoverable via ``normalize_params``). That
is why a gene set is exactly the case
:attr:`~lacuna.reference.types.ReferenceMapSet.density_maps` exists for:
this module paints both volumes and attaches the density set's maps onto
the pattern set before returning it.

Painting itself is delegated to
:func:`~lacuna.reference.roi.build_set_from_roi_table`, which needs a TSV
(a ``region`` column plus one column per target) and the parcellation that
gives those regions their voxels. The cortical and subcortical
parcellations NiSpace ships the expression tables on are combined in memory
first (:func:`~lacuna.reference.mrna.parcels.combine_parcellations`), then
written to *output_dir* alongside the two per-lens TSVs -- these
intermediates are the provenance of what was painted, so they are kept
rather than discarded in a temp dir.

``normalize="none"`` is mandatory for both calls: the pattern values are
already per-gene z-scores collapsed to a per-set mean, and re-standardizing
them over the parcellation footprint (``build_set_from_roi_table``'s
default) would re-reference every gene set to that footprint's mean/SD --
see that function's docstring for why this measurably reorders profiles.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from lacuna.data.mrna import load_dataset
from lacuna.reference.mrna.collections import load_bundled_collection, parse_collection
from lacuna.reference.mrna.parcels import combine_parcellations, combine_tables
from lacuna.reference.mrna.profiles import build_profiles
from lacuna.reference.roi import _read_labels, build_set_from_roi_table
from lacuna.reference.store import save_set
from lacuna.reference.types import ReferenceMapSet

_PARCELLATION_FILENAME = "parcellation.nii.gz"
_LABELS_FILENAME = "parcellation.txt"
_PATTERN_FILENAME = "pattern.tsv"
_DENSITY_FILENAME = "density.tsv"


def _ordered_names(labels_path: str | Path) -> list[str]:
    """Label names from *labels_path*, ordered by their (1-based) index."""
    label_map = _read_labels(labels_path)
    return sorted(label_map, key=label_map.get)


def _write_roi_table(profile: pd.DataFrame, path: Path) -> None:
    """Transpose a sets x parcels profile to parcels x sets and write a TSV.

    ``build_set_from_roi_table`` requires a ``region`` column plus one
    column per target.
    """
    table = profile.T
    table.insert(0, "region", table.index)
    table.to_csv(path, sep="\t", index=False)


def build_mrna_set(
    inputs: dict,
    *,
    name: str,
    output_dir: str | Path,
    user_supplied: bool = False,
    bundled_collection: str | None = None,
    domain: str = "transcriptomic",
) -> ReferenceMapSet:
    """Paint a gene-set collection into a whole-brain ``ReferenceMapSet``,
    saving it into ``output_dir``.

    Like :func:`lacuna.prepare.profiling.build_bundled_ntatlas`, this both
    builds and persists: ``output_dir`` is left as a complete reference-set
    directory, alongside the intermediates it was painted from.

    Parameters
    ----------
    inputs : dict
        The mapping returned by
        :func:`~lacuna.reference.mrna.fetch.ensure_mrna_inputs`: local
        paths keyed by ``cortical_table``, ``subcortical_table``,
        ``cortical_image``, ``cortical_labels``, ``subcortical_image``,
        ``subcortical_labels``, and ``collection``.
    name : str
        Set identity, e.g. ``"mrna"``.
    output_dir : str or Path
        Directory to write the combined parcellation, the two painted
        TSVs, and the persisted reference-map set (one NIfTI per target
        plus ``provenance.json``, via
        :func:`~lacuna.reference.store.save_set`) into. Created if
        missing. This is the directory a caller then points
        ``lacuna run tf --mrna-dir`` at (or, for ``nt-genes``, the ``mrna/``
        source of a neurotransmitter atlas).
    user_supplied : bool
        Whether ``inputs["collection"]`` is a user's own collection file
        rather than a curated NiSpace collection. Forwarded to
        :func:`~lacuna.reference.mrna.profiles.build_profiles`, which logs
        missing genes at WARNING (with names) instead of INFO when True --
        the coverage report a user needs when their own gene list loses
        members to NiSpace's donor-stability filter.
    bundled_collection : str or None
        Name of a gene-set collection lacuna ships itself (see
        :data:`~lacuna.reference.mrna.collections.BUNDLED_COLLECTIONS`),
        e.g. ``"nt-genes"``. When given, takes precedence over
        ``inputs["collection"]``: the collection is loaded via
        :func:`~lacuna.reference.mrna.collections.load_bundled_collection`
        instead of parsed from a file, and ``inputs`` need not carry a
        ``"collection"`` key at all (the caller should have passed
        ``collection=None`` to
        :func:`~lacuna.reference.mrna.fetch.ensure_mrna_inputs`).
    domain : str
        Domain recorded in the set's provenance, which decides the pipeline
        that accepts it: ``"transcriptomic"`` for ``lacuna run tf``,
        ``"neurotransmitter"`` for the mRNA source of ``lacuna run ntp``.

    Returns
    -------
    ReferenceMapSet
        One target per non-empty gene set in the collection, its pattern
        map readable via :meth:`~ReferenceMapSet.pattern_map` and its
        density readable via :meth:`~ReferenceMapSet.density_values`.
    """
    import nibabel as nib

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cortical_names = _ordered_names(inputs["cortical_labels"])
    subcortical_names = _ordered_names(inputs["subcortical_labels"])

    combined_img, labels = combine_parcellations(
        nib.load(str(inputs["cortical_image"])),
        cortical_names,
        nib.load(str(inputs["subcortical_image"])),
        subcortical_names,
    )

    parcellation_path = output_dir / _PARCELLATION_FILENAME
    labels_path = output_dir / _LABELS_FILENAME
    nib.save(combined_img, str(parcellation_path))
    labels_path.write_text("\n".join(labels) + "\n")

    cortical_table = pd.read_csv(inputs["cortical_table"], index_col=0)
    subcortical_table = pd.read_csv(inputs["subcortical_table"], index_col=0)
    table = combine_tables(cortical_table, subcortical_table, labels)

    if bundled_collection is not None:
        gene_sets = load_bundled_collection(bundled_collection)
    else:
        gene_sets = parse_collection(inputs["collection"])
    pattern, density = build_profiles(table, gene_sets, user_supplied=user_supplied)

    pattern_path = output_dir / _PATTERN_FILENAME
    density_path = output_dir / _DENSITY_FILENAME
    _write_roi_table(pattern, pattern_path)
    _write_roi_table(density, density_path)

    dataset = load_dataset()
    space = dataset["space"]
    resolution = dataset["resolution"]

    pattern_set = build_set_from_roi_table(
        pattern_path,
        parcellation_img=parcellation_path,
        parcellation_labels=labels_path,
        name=name,
        space=space,
        resolution=resolution,
        domain=domain,
        normalize="none",
    )
    density_set = build_set_from_roi_table(
        density_path,
        parcellation_img=parcellation_path,
        parcellation_labels=labels_path,
        name=name,
        space=space,
        resolution=resolution,
        domain=domain,
        normalize="none",
    )

    collection_label = (
        bundled_collection if bundled_collection is not None else Path(inputs["collection"]).stem
    )
    pattern_set.density_maps = density_set.maps
    # The pinned NiSpace commit is the whole reason the inputs are
    # reproducible; record it so a built set can say WHICH data it came from.
    # save_set persists it via PROVENANCE_EXTRA_KEYS, as the NT atlas does.
    pattern_set.metadata["nispace_commit"] = dataset["nispace_commit"]
    pattern_set.metadata["collection"] = collection_label
    pattern_set.metadata["source"] = {
        "type": "gene_table",
        "collection": collection_label,
        "parcellations": dataset["parcellations"],
        "subcortex_precedence": True,
    }

    # Persist the finished set into output_dir too, alongside the
    # intermediates written above: one NIfTI per target plus
    # provenance.json, the format 'lacuna run' reads.
    # A caller that only wants the in-memory set for further processing
    # (e.g. the round-trip test) is free to also call save_set(...) at a
    # different location; writing here as well does not conflict with that.
    save_set(pattern_set, output_dir)

    return pattern_set
