"""
BIDS dataset loading and derivative export functionality.

Provides functions to load mask data from BIDS-compliant datasets and
export analysis results in BIDS derivatives format.

No external BIDS validation library (pybids) is required.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ..core.exceptions import LacunaError
from ..core.keys import METHOD_ABBREVIATIONS, BidsFilename, to_bids_label
from ..core.subject_data import SubjectData

if TYPE_CHECKING:
    from ..core.data_types import ConnectivityMatrix, ParcelData, VoxelMap


from lacuna.core.json_utils import NumpyJSONEncoder

logger = logging.getLogger(__name__)


class BidsError(LacunaError):
    """Raised when BIDS dataset operations fail."""

    pass


def load_bids_dataset(
    bids_root: str | Path,
    pattern: str = "*",
    suffix: str = "_mask.nii.gz",
    recursive: bool = True,
    space: str | None = None,
    resolution: float | None = None,
    subjects: list[str] | None = None,
) -> dict[str, SubjectData]:
    """
    Load mask files from a BIDS dataset using pattern matching.

    This function finds all files matching the pattern and suffix in the BIDS
    dataset structure and loads them as SubjectData objects. No external BIDS
    validation library (pybids) is required.

    Parameters
    ----------
    bids_root : str or Path
        Path to BIDS dataset root directory (or any directory containing masks).
    pattern : str, default="*"
        Glob/fnmatch pattern to filter files. Matched against the full filename
        (without path). Examples:
        - "*" : All mask files
        - "CAS001*" : All masks for subject CAS001
        - "*ses-01*" : All session 01 masks
        - "*acuteinfarct*" : All acute infarct masks
        - "CAS001*ses-01*acuteinfarct" : Specific subject, session, and label
    suffix : str, default="_mask.nii.gz"
        File suffix to search for. Common options:
        - "_mask.nii.gz" : Standard BIDS mask suffix
        - "_mask.nii" : Uncompressed masks
        - ".nii.gz" : Any NIfTI file
    recursive : bool, default=True
        If True, search recursively in subdirectories.
    space : str or None, default=None
        Coordinate space for loaded masks. If None, attempts to detect from
        filename (_space-XXX) or sidecar JSON. If detection fails and space
        is not provided, a warning is emitted and the file is skipped.
        Supported spaces: MNI152NLin6Asym, MNI152NLin2009cAsym
    resolution : float or None, default=None
        Voxel resolution in mm. If None, attempts to detect from filename
        (_res-X) or sidecar JSON.
    subjects : list of str, optional
        List of subject IDs to include (without 'sub-' prefix). If provided,
        only files from these subjects will be loaded. This is more efficient
        than loading all subjects and filtering afterward.

    Returns
    -------
    dict of str -> SubjectData
        Dictionary mapping filenames (without suffix) to SubjectData objects.

    Raises
    ------
    FileNotFoundError
        If bids_root doesn't exist.
    BidsError
        If no matching files are found.

    Examples
    --------
    Load all masks in a BIDS dataset:

    >>> dataset = load_bids_dataset('/data/METAVCI_PSCI_BIDS')
    >>> print(f"Loaded {len(dataset)} masks")

    Load specific subject:

    >>> dataset = load_bids_dataset(
    ...     '/data/METAVCI_PSCI_BIDS',
    ...     pattern="CAS001*"
    ... )

    Load specific session and label:

    >>> dataset = load_bids_dataset(
    ...     '/data/METAVCI_PSCI_BIDS',
    ...     pattern="CAS001*ses-01*acuteinfarct"
    ... )

    Load from a specific subject's anat folder:

    >>> dataset = load_bids_dataset(
    ...     '/data/METAVCI_PSCI_BIDS/sub-CAS001/ses-01/anat',
    ...     pattern="*WMH*"
    ... )

    Load all WMH masks across all subjects:

    >>> dataset = load_bids_dataset(
    ...     '/data/METAVCI_PSCI_BIDS',
    ...     pattern="*WMH*"
    ... )

    Load masks with explicit space (when not in filename):

    >>> dataset = load_bids_dataset(
    ...     '/data/METAVCI_PSCI_BIDS',
    ...     pattern="*CAS005*",
    ...     space="MNI152NLin6Asym",
    ...     resolution=2.0
    ... )
    """
    bids_root = Path(bids_root)

    # Check if path exists
    if not bids_root.exists():
        raise FileNotFoundError(f"Directory not found: {bids_root}")

    # Find all matching files
    if recursive:
        # Search recursively
        all_files = list(bids_root.rglob(f"*{suffix}"))
    else:
        # Search only in root
        all_files = list(bids_root.glob(f"*{suffix}"))

    # Filter by pattern - match pattern anywhere in filename
    matching_files = []
    for filepath in all_files:
        filename = filepath.name
        # Remove suffix for pattern matching
        name_without_suffix = filename
        if filename.endswith(".nii.gz"):
            name_without_suffix = filename[:-7]
        elif filename.endswith(".nii"):
            name_without_suffix = filename[:-4]

        # Match pattern (supports wildcards) - try multiple patterns
        if (
            fnmatch.fnmatch(name_without_suffix, f"*{pattern}*")
            or fnmatch.fnmatch(name_without_suffix, pattern)
            or fnmatch.fnmatch(name_without_suffix, f"{pattern}*")
            or fnmatch.fnmatch(name_without_suffix, f"*{pattern}")
        ):
            matching_files.append(filepath)

    # Filter by subject IDs if specified (before loading for efficiency)
    if subjects:
        # Normalize subject IDs (handle with/without 'sub-' prefix)
        normalized_subjects = set()
        for subj in subjects:
            if subj.startswith("sub-"):
                normalized_subjects.add(subj)
            else:
                normalized_subjects.add(f"sub-{subj}")

        filtered_files = []
        for filepath in matching_files:
            # Extract subject ID from path or filename
            path_str = str(filepath)
            # Look for sub-XXX pattern in path
            import re

            match = re.search(r"sub-([^/_]+)", path_str)
            if match:
                file_subject = f"sub-{match.group(1)}"
                if file_subject in normalized_subjects:
                    filtered_files.append(filepath)
        matching_files = filtered_files

    if not matching_files:
        subject_msg = f" for subjects {subjects}" if subjects else ""
        # Build diagnostic message
        diag_parts = [
            f"No files matching pattern '{pattern}' with suffix '{suffix}'{subject_msg} "
            f"found in: {bids_root}",
            f"Searched {'recursively' if recursive else 'non-recursively'}.",
        ]
        if subjects and all_files:
            # Files exist but were filtered out — show what was found
            n_pattern = len(
                [
                    f
                    for f in all_files
                    if any(
                        fnmatch.fnmatch(
                            (
                                f.name[:-7]
                                if f.name.endswith(".nii.gz")
                                else f.name[:-4] if f.name.endswith(".nii") else f.name
                            ),
                            p,
                        )
                        for p in (f"*{pattern}*", pattern, f"{pattern}*", f"*{pattern}")
                    )
                ]
            )
            diag_parts.append(
                f"Found {len(all_files)} file(s) with suffix '{suffix}', "
                f"{n_pattern} matched pattern '{pattern}', "
                f"but none matched subjects {subjects}."
            )
            # Show sample filenames to help debugging
            sample = [f.name for f in all_files[:5]]
            diag_parts.append(f"Sample files found: {sample}")
        elif not all_files:
            diag_parts.append(f"No files with suffix '{suffix}' exist under {bids_root}.")
        raise BidsError("\n".join(diag_parts))

    # Load each file as SubjectData
    mask_data_dict = {}

    for filepath in sorted(matching_files):
        # Create key from filename (without suffix)
        filename = filepath.name
        if filename.endswith(".nii.gz"):
            key = filename[:-7]  # Remove .nii.gz
        elif filename.endswith(".nii"):
            key = filename[:-4]  # Remove .nii
        else:
            key = filename

        # Build metadata from BIDS entities in filename
        metadata = _parse_bids_entities(filename)
        metadata["source_path"] = str(filepath)
        metadata["bids_root"] = str(bids_root)

        # Parse sidecar JSON if available
        sidecar_data = _parse_sidecar(filepath)

        # Get space: function parameter > sidecar JSON > filename entity
        file_space = (
            space  # Function parameter takes precedence
            or sidecar_data.get("Space")
            or sidecar_data.get("space")
            or metadata.get("space")
        )

        # Get resolution: function parameter > sidecar JSON > filename entity
        file_resolution = _parse_resolution(
            resolution  # Function parameter takes precedence
            or sidecar_data.get("Resolution")
            or sidecar_data.get("resolution")
            or metadata.get("resolution")
        )

        try:
            mask_data = SubjectData.from_nifti(
                mask_path=filepath,
                metadata=metadata,
                space=file_space,
                resolution=file_resolution,
            )
            mask_data_dict[key] = mask_data
        except Exception as e:
            warnings.warn(
                f"Failed to load {filepath}: {e}",
                UserWarning,
                stacklevel=2,
            )

    if not mask_data_dict:
        raise BidsError(
            f"No valid mask files could be loaded from: {bids_root}\n"
            f"Pattern: '{pattern}', Suffix: '{suffix}'"
        )

    return mask_data_dict


def _parse_bids_entities(filename: str) -> dict:
    """
    Parse BIDS entities from filename.

    Extracts subject, session, label, desc, and other BIDS key-value pairs.

    Parameters
    ----------
    filename : str
        BIDS-compliant filename

    Returns
    -------
    dict
        Extracted entities
    """
    metadata = {}

    # Remove extension
    name = filename
    for ext in [".nii.gz", ".nii", ".json"]:
        if name.endswith(ext):
            name = name[: -len(ext)]
            break

    # Parse underscore-separated entities
    parts = name.split("_")
    for part in parts:
        if "-" in part:
            key, value = part.split("-", 1)
            # Map BIDS keys to metadata keys
            if key == "sub":
                metadata["subject_id"] = f"sub-{value}"
            elif key == "ses":
                metadata["session_id"] = f"ses-{value}"
            elif key == "label":
                metadata["label"] = value
            elif key == "desc":
                metadata["description"] = value
            elif key == "space":
                metadata["space"] = value
            elif key == "res":
                try:
                    metadata["resolution"] = float(value)
                except ValueError:
                    metadata["resolution_label"] = value
            else:
                metadata[key] = value

    return metadata


def _parse_resolution(value: str | float | int | None) -> float | None:
    """
    Parse resolution value from various formats.

    Parameters
    ----------
    value : str, float, int, or None
        Resolution value (e.g., "2mm", "2", 2, 2.0)

    Returns
    -------
    float or None
        Numeric resolution value in mm, or None if not parseable
    """
    if value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        import re

        # Match numeric part with optional units
        match = re.match(r"^(\d+(?:\.\d+)?)\s*(mm)?$", value.strip())
        if match:
            return float(match.group(1))

    return None


def _parse_sidecar(nifti_path: Path) -> dict:
    """
    Parse JSON sidecar file for a NIfTI image.

    Parameters
    ----------
    nifti_path : Path
        Path to NIfTI file

    Returns
    -------
    dict
        Sidecar data, or empty dict if no sidecar exists
    """
    nifti_path = Path(nifti_path)

    # Try both .nii.gz and .nii extensions
    if nifti_path.suffix == ".gz":
        sidecar_path = nifti_path.with_suffix("").with_suffix(".json")
    else:
        sidecar_path = nifti_path.with_suffix(".json")

    if sidecar_path.exists():
        try:
            with open(sidecar_path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}

    return {}


def _extract_space_from_filename(filename: str) -> str | None:
    """
    Extract space entity from BIDS filename.

    Parameters
    ----------
    filename : str
        BIDS filename (e.g., 'sub-001_space-MNI152NLin6Asym_mask.nii.gz')

    Returns
    -------
    str or None
        Space name if found, None otherwise
    """

    match = re.search(r"space-([a-zA-Z0-9]+)", filename)
    if match:
        return match.group(1)
    return None


def _bids_basename(
    subject_id: str,
    session_id: str | None = None,
    label: str | None = None,
    desc: str | None = None,
) -> str:
    """Assemble a BIDS-style base filename from its entities.

    ``subject_id``/``session_id`` already include their ``sub-``/``ses-`` prefixes;
    ``label`` is the bare value (rendered as ``label-<value>``); ``desc`` is the
    pre-formatted remainder (e.g. ``method-fnm_space-..._desc-rmap_map``).
    """
    parts = [subject_id]
    if session_id:
        parts.append(session_id)
    if label:
        parts.append(f"label-{label}")
    if desc:
        parts.append(desc)
    return "_".join(parts)


def export_voxelmap(
    voxelmap: VoxelMap,
    output_dir: str | Path,
    subject_id: str,
    session_id: str | None = None,
    desc: str = "map",
    label: str | None = None,
    overwrite: bool = False,
) -> Path:
    """
    Export a VoxelMap to BIDS-compliant NIfTI with JSON sidecar.

    Parameters
    ----------
    voxelmap : VoxelMap
        VoxelMap to export
    output_dir : str or Path
        Output directory for the file
    subject_id : str
        SubjectData identifier (e.g., 'sub-001')
    session_id : str, optional
        Session identifier (e.g., 'ses-01')
    desc : str, default='map'
        BIDS-formatted key with entities and suffix (e.g.,
        'method-snm_space-MNI152NLin2009cAsym_desc-disconnectionpct_map').
        Space is expected to be included in this string via BidsFilename.
    label : str, optional
        Label entity for disambiguation (e.g., 'WMH', 'acuteinfarct', 'lesion')
    overwrite : bool, default=False
        Overwrite existing files

    Returns
    -------
    Path
        Path to the saved NIfTI file
    """
    import nibabel as nib

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build BIDS filename - desc already contains full formatted key with suffix
    # including space entity from BidsFilename
    space = voxelmap.space
    base_name = _bids_basename(subject_id, session_id, label, desc)

    nifti_path = output_dir / f"{base_name}.nii.gz"
    sidecar_path = output_dir / f"{base_name}.json"

    if nifti_path.exists() and not overwrite:
        raise FileExistsError(f"File exists: {nifti_path}. Use overwrite=True.")

    # Save NIfTI
    nib.save(voxelmap.data, nifti_path)

    # Create sidecar
    sidecar = {
        "Space": space,
        "Resolution": voxelmap.resolution,
        "Description": voxelmap.name,
    }
    if voxelmap.metadata:
        sidecar["Metadata"] = voxelmap.metadata

    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2, cls=NumpyJSONEncoder)

    return nifti_path


def export_parcel_data(
    parcel_data: ParcelData,
    output_dir: str | Path,
    subject_id: str,
    session_id: str | None = None,
    desc: str = "parcels",
    label: str | None = None,
    overwrite: bool = False,
) -> Path:
    """
    Export ParcelData to BIDS-compliant TSV with JSON sidecar.

    Parameters
    ----------
    parcel_data : ParcelData
        ParcelData to export
    output_dir : str or Path
        Output directory for the file
    subject_id : str
        SubjectData identifier (e.g., 'sub-001')
    session_id : str, optional
        Session identifier (e.g., 'ses-01')
    desc : str, default='parcels'
        BIDS-formatted key with entities and suffix (e.g.,
        'parc-Schaefer100_source-maskimg_maskimg_values')
    label : str, optional
        Label entity for disambiguation (e.g., 'WMH', 'acuteinfarct', 'lesion')
    overwrite : bool, default=False
        Overwrite existing files

    Returns
    -------
    Path
        Path to the saved TSV file
    """
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build BIDS filename - desc already contains full formatted key with suffix
    base_name = _bids_basename(subject_id, session_id, label, desc)

    tsv_path = output_dir / f"{base_name}.tsv"
    sidecar_path = output_dir / f"{base_name}.json"

    if tsv_path.exists() and not overwrite:
        raise FileExistsError(f"File exists: {tsv_path}. Use overwrite=True.")

    # Create DataFrame. The label column is 'element', not 'region': the rows
    # of a ParcelData are atlas parcels for fd/afnm/snm but reference-map
    # targets (a receptor, a gene, a microstructural measure) for ntp, and
    # 'element' is the name MRtrix's vectorstats -- the consumer of these
    # files in `lacuna statistics` -- gives a row of a value vector.
    df = pd.DataFrame([{"element": k, "value": v} for k, v in parcel_data.data.items()])

    # No extra columns. Every aggregate is its own element/value table, the
    # convention the parcelstats outputs already use -- so a reader never has
    # to know which column of a shared file holds the quantity they asked for,
    # and two files can no longer differ only in which column was copied into
    # ``value``.

    # Save TSV
    df.to_csv(tsv_path, sep="\t", index=False)

    # Create sidecar
    sidecar = {
        "Description": parcel_data.name,
        "Parcellation": parcel_data.parcel_names,
    }
    if hasattr(parcel_data, "aggregation_method") and parcel_data.aggregation_method:
        sidecar["AggregationMethod"] = parcel_data.aggregation_method
    if parcel_data.metadata:
        sidecar["Metadata"] = parcel_data.metadata

    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2, cls=NumpyJSONEncoder)

    return tsv_path


def export_connectivity_matrix(
    matrix: ConnectivityMatrix,
    output_dir: str | Path,
    subject_id: str,
    session_id: str | None = None,
    desc: str = "connectivity",
    label: str | None = None,
    overwrite: bool = False,
) -> Path:
    """
    Export ConnectivityMatrix to BIDS-compliant TSV with JSON sidecar.

    Parameters
    ----------
    matrix : ConnectivityMatrix
        ConnectivityMatrix to export
    output_dir : str or Path
        Output directory for the file
    subject_id : str
        SubjectData identifier (e.g., 'sub-001')
    session_id : str, optional
        Session identifier (e.g., 'ses-01')
    desc : str, default='connectivity'
        BIDS-formatted key with entities and suffix (e.g.,
        'method-snm_atlas-schaefer100_desc-connectome_connmatrix')
    label : str, optional
        Label entity for disambiguation (e.g., 'WMH', 'acuteinfarct', 'lesion')
    overwrite : bool, default=False
        Overwrite existing files

    Returns
    -------
    Path
        Path to the saved TSV file
    """
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build BIDS filename - desc already contains full formatted key with suffix
    base_name = _bids_basename(subject_id, session_id, label, desc)

    tsv_path = output_dir / f"{base_name}.tsv"
    sidecar_path = output_dir / f"{base_name}.json"

    if tsv_path.exists() and not overwrite:
        raise FileExistsError(f"File exists: {tsv_path}. Use overwrite=True.")

    # Create DataFrame with region labels
    df = pd.DataFrame(
        matrix.matrix,
        index=matrix.region_labels,
        columns=matrix.region_labels,
    )

    # Save TSV
    df.to_csv(tsv_path, sep="\t")

    # Create sidecar
    sidecar = {
        "Description": matrix.name,
        "MatrixType": matrix.matrix_type,
        "RegionLabels": matrix.region_labels,
        "Shape": list(matrix.matrix.shape),
    }
    if matrix.metadata:
        sidecar["Metadata"] = matrix.metadata

    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2, cls=NumpyJSONEncoder)

    return tsv_path


def export_bids_derivatives_batch(
    results: list,
    output_dir: str | Path,
    export_lesion_mask: bool = True,
    export_voxelmaps: bool = True,
    export_parcel_data: bool = True,
    export_connectivity: bool = True,
    export_scalars: bool = True,
    export_provenance: bool = True,
    overwrite: bool = False,
) -> Path:
    """
    Export multiple SubjectData results to BIDS derivatives format.

    Parameters
    ----------
    results : list[SubjectData]
        List of processed SubjectData objects
    output_dir : str or Path
        Root directory for derivatives
    export_lesion_mask : bool, default=True
        Save original lesion masks as NIfTI files
    export_voxelmaps : bool, default=True
        Save VoxelMap results (e.g., correlation maps) as NIfTI files
    export_parcel_data : bool, default=True
        Save ParcelData results as TSV files
    export_connectivity : bool, default=True
        Save ConnectivityMatrix results as TSV files
    export_scalars : bool, default=True
        Save ScalarMetric and other scalar results as JSON files
    export_provenance : bool, default=True
        Save processing provenance as JSON
    overwrite : bool, default=False
        Overwrite existing files

    Returns
    -------
    Path
        Path to the derivatives directory
    """
    output_dir = Path(output_dir)

    # Create dataset_description.json once
    desc_file = output_dir / "dataset_description.json"
    if not desc_file.exists():
        desc_file.parent.mkdir(parents=True, exist_ok=True)
        from .. import __version__

        dataset_description = {
            "Name": "Lacuna Derivatives",
            "BIDSVersion": "1.6.0",
            "GeneratedBy": [
                {
                    "Name": "lesion-decoding-toolkit",
                    "Version": __version__,
                    "Description": "Lesion network mapping and analysis",
                }
            ],
        }
        with open(desc_file, "w") as f:
            json.dump(dataset_description, f, indent=2)

    # Export each subject
    for subject_data in results:
        export_bids_derivatives(
            subject_data=subject_data,
            output_dir=output_dir,
            export_lesion_mask=export_lesion_mask,
            export_voxelmaps=export_voxelmaps,
            export_parcel_data=export_parcel_data,
            export_connectivity=export_connectivity,
            export_scalars=export_scalars,
            export_provenance=export_provenance,
            overwrite=overwrite,
        )

    return output_dir


def export_bids_derivatives(
    subject_data: SubjectData,
    output_dir: str | Path,
    export_lesion_mask: bool = True,
    export_voxelmaps: bool = True,
    export_parcel_data: bool = True,
    export_connectivity: bool = True,
    export_scalars: bool = True,
    export_provenance: bool = True,
    overwrite: bool = False,
) -> Path:
    """
    Export SubjectData and all its analysis results to BIDS derivatives format.

    Exports the full spectrum of results stored in a SubjectData object:
    - Lesion mask as NIfTI
    - VoxelMaps (correlation maps, disconnection maps, etc.) as NIfTI
    - ParcelData (regional values) as TSV
    - ConnectivityMatrix as TSV
    - ScalarMetric and other scalars as JSON
    - Processing provenance as JSON

    Parameters
    ----------
    subject_data : SubjectData
        Processed lesion data with analysis results.
    output_dir : str or Path
        Root directory for derivatives (e.g., 'derivatives/lacuna-v0.1.0').
    export_lesion_mask : bool, default=True
        Save the original lesion mask as NIfTI file.
    export_voxelmaps : bool, default=True
        Save VoxelMap results (e.g., correlation maps, z-maps) as NIfTI files.
    export_parcel_data : bool, default=True
        Save ParcelData results (regional aggregations) as TSV files.
    export_connectivity : bool, default=True
        Save ConnectivityMatrix results as TSV files.
    export_scalars : bool, default=True
        Save ScalarMetric and other scalar results as JSON files.
    export_provenance : bool, default=True
        Save processing provenance as JSON.
    overwrite : bool, default=False
        Overwrite existing files.

    Returns
    -------
    Path
        Path to created subject derivatives directory.

    Raises
    ------
    FileExistsError
        If output files exist and overwrite=False.
    ValueError
        If subject_data has no subject_id in metadata.

    Examples
    --------
    >>> # Export all results
    >>> output_path = export_bids_derivatives(
    ...     subject_data,
    ...     'derivatives/lacuna-v0.1.0'
    ... )
    >>> print(f"Derivatives saved to: {output_path}")
    >>>
    >>> # Export only VoxelMaps (NIfTI files)
    >>> export_bids_derivatives(
    ...     subject_data,
    ...     'derivatives/lacuna-v0.1.0',
    ...     export_lesion_mask=False,
    ...     export_parcel_data=False,
    ...     export_connectivity=False,
    ...     export_scalars=False,
    ...     export_provenance=False
    ... )
    """
    import nibabel as nib

    from ..core.data_types import (
        ConnectivityMatrix,
        ScalarMetric,
        Tractogram,
        VoxelMap,
    )
    from ..core.data_types import (
        ParcelData as ParcelDataType,
    )

    output_dir = Path(output_dir)

    # Validate metadata
    if "subject_id" not in subject_data.metadata:
        raise ValueError("SubjectData metadata must contain 'subject_id' for BIDS export")

    subject_id = subject_data.metadata["subject_id"]
    session_id = subject_data.metadata.get("session_id")

    # Determine base filename
    base_name = _bids_basename(subject_id, session_id)

    # Create subject directory
    subject_dir = output_dir / subject_id
    if session_id:
        subject_dir = subject_dir / session_id

    # Create dataset_description.json if it doesn't exist
    desc_file = output_dir / "dataset_description.json"
    if not desc_file.exists():
        desc_file.parent.mkdir(parents=True, exist_ok=True)
        from .. import __version__

        dataset_description = {
            "Name": "Lacuna Derivatives",
            "BIDSVersion": "1.6.0",
            "GeneratedBy": [
                {
                    "Name": "lacuna",
                    "Version": __version__,
                    "Description": "Lesion network mapping and analysis toolkit",
                }
            ],
        }
        with open(desc_file, "w") as f:
            json.dump(dataset_description, f, indent=2)

    # Create anat/ directory for all derivatives (BIDS compliant)
    # All lesion-derived outputs go in anat/ per BIDS derivatives spec
    anat_dir = subject_dir / "anat"
    anat_dir.mkdir(parents=True, exist_ok=True)

    # Track writes so a re-run that ADDS new outputs (e.g. parcel tables next to
    # already-present voxel maps) still writes them instead of aborting on the
    # first pre-existing file. With overwrite=False we skip files that already
    # exist and only raise if there is nothing new to write at all.
    written_files: list[Path] = []
    skipped_files: list[Path] = []
    mask_kept: Path | None = None

    # Save lesion mask - use label entity per BIDS spec
    # Preserve original label from metadata if available (e.g., WMH, acuteinfarct, lacune)
    label = subject_data.metadata.get("label", "lesion")
    if export_lesion_mask:
        coord_space = subject_data.get_coordinate_space()
        mask_bf = BidsFilename(space=coord_space, suffix="mask")
        lesion_filename = f"{base_name}_label-{label}_{mask_bf}.nii.gz"
        lesion_path = anat_dir / lesion_filename

        if lesion_path.exists() and not overwrite:
            # The input mask copy is shared by every analysis written to this
            # directory: keeping it is expected, not a skipped output.
            mask_kept = lesion_path
        else:
            nib.save(subject_data.mask_img, lesion_path)
            written_files.append(lesion_path)

    # Save analysis results
    if subject_data.results:
        for _namespace, results_data in subject_data.results.items():
            if not isinstance(results_data, dict):
                continue

            for key, value in results_data.items():
                # VoxelMap -> NIfTI (goes to anat/ for spatial data)
                if isinstance(value, VoxelMap) and export_voxelmaps:
                    bf = BidsFilename.from_result_key(key, "map", namespace=_namespace)
                    if value.space:
                        bf.space = value.space
                    bids_key = str(bf)
                    try:
                        written_files.append(
                            export_voxelmap(
                                value,
                                anat_dir,
                                subject_id=subject_id,
                                session_id=session_id,
                                desc=bids_key,
                                label=label,
                                overwrite=overwrite,
                            )
                        )
                    except FileExistsError:
                        skipped_files.append(anat_dir / f"{bids_key} (voxelmap)")

                # ParcelData -> TSV (goes to anat/ for BIDS compliance)
                elif isinstance(value, ParcelDataType) and export_parcel_data:
                    from ..reference.pipelines import is_profiling_class

                    if is_profiling_class(_namespace):
                        # Profiling (ntp, tf, ...) results: a lens-<lens>
                        # entity and a dedicated 'profile' suffix instead
                        # of atlas/parcelstats. Dispatched on the namespace
                        # (the analysis class that produced the result), not
                        # on duck-typed metadata keys, so a non-profile
                        # ParcelData can never be misrouted here. This covers
                        # every registered profile pipeline's analysis
                        # class, not one hardcoded name. The reference-map
                        # source (pet, mrna) of a multi-source atlas is a
                        # source- entity so --source both cannot collide; a
                        # flat custom set has no source and no entity.
                        ntp_metadata = value.metadata or {}
                        lens = ntp_metadata.get("lens")
                        # Every lens now reports one of two aggregates
                        # ("mean"/"share"), recorded in a desc entity so both
                        # can coexist in one output directory. Focal is
                        # included: with --focal-score both it emits two
                        # results, and without a desc they would collide on
                        # one filename and silently overwrite each other.
                        desc = (
                            to_bids_label(str(ntp_metadata["method"]))
                            if lens in ("focal", "functional", "structural")
                            and ntp_metadata.get("method")
                            else None
                        )
                        try:
                            method_entity = METHOD_ABBREVIATIONS[_namespace]
                        except KeyError:
                            # is_profiling_class already confirmed _namespace
                            # names a registered profile pipeline's
                            # analysis class, so a missing entry here is a
                            # registry inconsistency (a new pipeline added to
                            # PROFILING_PIPELINES without a matching
                            # METHOD_ABBREVIATIONS entry), not a real "unknown
                            # class" case. Fail loudly instead of silently
                            # mislabeling the outputs as ntp.
                            raise BidsError(
                                f"{_namespace!r} is registered as a profile pipeline's "
                                "analysis class but has no METHOD_ABBREVIATIONS entry; add "
                                "one so its outputs aren't mislabeled."
                            ) from None
                        bf = BidsFilename(
                            method=method_entity,
                            source=ntp_metadata.get("source"),
                            lens=lens,
                            desc=desc,
                            suffix="profile",
                        )
                    else:
                        bf = BidsFilename.from_result_key(key, "values", namespace=_namespace)
                    bids_key = str(bf)
                    try:
                        written_files.append(
                            _export_parcel_data(
                                value,
                                anat_dir,
                                subject_id=subject_id,
                                session_id=session_id,
                                desc=bids_key,
                                label=label,
                                overwrite=overwrite,
                            )
                        )
                    except FileExistsError:
                        skipped_files.append(anat_dir / f"{bids_key} (parcelstats)")

                # ConnectivityMatrix -> TSV (goes to anat/ for BIDS compliance)
                elif isinstance(value, ConnectivityMatrix) and export_connectivity:
                    bf = BidsFilename.from_result_key(key, "connmatrix", namespace=_namespace)
                    bids_key = str(bf)
                    try:
                        written_files.append(
                            export_connectivity_matrix(
                                value,
                                anat_dir,
                                subject_id=subject_id,
                                session_id=session_id,
                                desc=bids_key,
                                label=label,
                                overwrite=overwrite,
                            )
                        )
                    except FileExistsError:
                        skipped_files.append(anat_dir / f"{bids_key} (connmatrix)")

                # Tractogram -> .tck file (goes to anat/ for BIDS compliance)
                elif isinstance(value, Tractogram):
                    bf = BidsFilename.from_result_key(key, "tractogram", namespace=_namespace)
                    bids_key = str(bf)
                    suffix = value.tractogram_path.suffix or ".tck"
                    label_part = f"_label-{label}" if label else ""
                    tck_filename = f"{base_name}{label_part}_{bids_key}{suffix}"
                    tck_path = anat_dir / tck_filename

                    if not tck_path.exists() or overwrite:
                        try:
                            value.save(tck_path)
                            written_files.append(tck_path)
                        except FileNotFoundError:
                            pass  # Source file no longer exists and no in-memory data
                    else:
                        skipped_files.append(tck_path)

                # ScalarMetric or other serializable -> JSON (goes to anat/ for BIDS compliance)
                elif export_scalars:
                    if isinstance(value, ScalarMetric):
                        data_to_save = value.get_data()
                    else:
                        data_to_save = value

                    try:
                        bf = BidsFilename.from_result_key(key, "metrics", namespace=_namespace)
                        bids_key = str(bf)
                        label_part = f"_label-{label}" if label else ""
                        results_filename = f"{base_name}{label_part}_{bids_key}.json"
                        results_path = anat_dir / results_filename

                        if results_path.exists() and not overwrite:
                            skipped_files.append(results_path)
                            continue

                        with open(results_path, "w") as f:
                            json.dump(data_to_save, f, indent=2, default=str)
                        written_files.append(results_path)
                    except (TypeError, ValueError):
                        # Skip non-serializable results
                        pass

    # Save provenance (goes to anat/ for BIDS compliance)
    if export_provenance and subject_data.provenance:
        prov_filename = f"{base_name}_desc-provenance.json"
        prov_path = anat_dir / prov_filename

        if prov_path.exists() and not overwrite:
            skipped_files.append(prov_path)
        else:
            # Convert provenance to serializable format
            prov_data = []
            for step in subject_data.provenance:
                if hasattr(step, "to_dict"):
                    prov_data.append(step.to_dict())
                elif isinstance(step, dict):
                    prov_data.append(step)
                else:
                    prov_data.append(str(step))

            with open(prov_path, "w") as f:
                json.dump(prov_data, f, indent=2, default=str)
            written_files.append(prov_path)

    # If nothing new was written but outputs already exist, the caller almost
    # certainly re-ran the same analysis into a populated directory. Preserve the
    # safety guard and refuse rather than silently doing nothing. When at least
    # one new file was written (e.g. adding parcel tables to existing voxel maps),
    # keep the new outputs and just note the untouched pre-existing files.
    if (skipped_files or mask_kept) and not written_files and not overwrite:
        raise FileExistsError(
            f"Output for {base_name} already exists (e.g. {(skipped_files or [mask_kept])[0]}); "
            f"nothing new to write. Use overwrite=True to regenerate."
        )
    if skipped_files and written_files:
        warnings.warn(
            f"{base_name}: wrote {len(written_files)} new output file(s); left "
            f"{len(skipped_files)} existing file(s) unchanged. Use overwrite=True "
            f"to regenerate them.",
            stacklevel=2,
        )

    return subject_dir


# Alias to avoid name collision with ParcelData type
_export_parcel_data = export_parcel_data


def save_nifti(
    mask_data: SubjectData, output_path: str | Path, save_anatomical: bool = False
) -> None:
    """
    Save lesion mask to NIfTI file.

    Parameters
    ----------
    mask_data : SubjectData
        Lesion data to save.
    output_path : str or Path
        Path for output NIfTI file (e.g., 'lesion.nii.gz').
    save_anatomical : bool, default=False
        Also save anatomical image (if present) to adjacent file.

    Raises
    ------
    ValueError
        If output_path doesn't have .nii or .nii.gz extension.

    Examples
    --------
    >>> save_nifti(mask_data, 'output/lesion.nii.gz')
    >>> save_nifti(mask_data, 'output/lesion.nii.gz', save_anatomical=True)
    """
    import nibabel as nib

    output_path = Path(output_path)

    # Validate extension
    if output_path.suffix not in [".nii", ".gz"]:
        raise ValueError(
            f"Output path must have .nii or .nii.gz extension, got: {output_path.suffix}"
        )

    # Create parent directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save lesion mask
    nib.save(mask_data.mask_img, output_path)


def validate_bids_derivatives(
    derivatives_dir: str | Path,
    raise_on_error: bool = True,
) -> dict[str, list[str]]:
    """
    Validate BIDS derivatives directory structure.

    Checks that a derivatives directory follows BIDS specifications:
    - Has dataset_description.json
    - SubjectData directories follow naming conventions
    - Files follow BIDS naming patterns
    - Required metadata is present

    Parameters
    ----------
    derivatives_dir : str or Path
        Path to derivatives directory (e.g., 'derivatives/lacuna-v0.1.0')
    raise_on_error : bool, default=True
        If True, raises BidsError on validation failure.
        If False, returns errors as list.

    Returns
    -------
    dict[str, list[str]]
        Dictionary with validation results:
        - 'errors': List of error messages (MUST fix)
        - 'warnings': List of warning messages (SHOULD fix)
        Empty lists indicate passing validation.

    Raises
    ------
    BidsError
        If validation fails and raise_on_error=True
    FileNotFoundError
        If derivatives_dir doesn't exist

    Examples
    --------
    >>> from lacuna.io import validate_bids_derivatives
    >>>
    >>> # Validate after export
    >>> validate_bids_derivatives('derivatives/lacuna-v0.1.0')
    {'errors': [], 'warnings': []}
    >>>
    >>> # Check without raising exceptions
    >>> result = validate_bids_derivatives('derivatives/lacuna-v0.1.0', raise_on_error=False)
    >>> if result['errors']:
    ...     print(f"Found {len(result['errors'])} errors")

    Notes
    -----
    Validation checks:
    - dataset_description.json exists and is valid JSON
    - Contains required fields: Name, BIDSVersion, GeneratedBy
    - SubjectData directories match pattern: sub-<label>[/ses-<label>]
    - File naming follows BIDS conventions
    - No unexpected files in root directory
    """
    derivatives_dir = Path(derivatives_dir)
    errors = []
    warnings_list = []

    # Check directory exists
    if not derivatives_dir.exists():
        raise FileNotFoundError(f"Derivatives directory not found: {derivatives_dir}")

    if not derivatives_dir.is_dir():
        errors.append(f"Path is not a directory: {derivatives_dir}")
        if raise_on_error:
            raise BidsError("Validation failed:\n" + "\n".join(errors))
        return {"errors": errors, "warnings": warnings_list}

    # Check for dataset_description.json
    desc_file = derivatives_dir / "dataset_description.json"
    if not desc_file.exists():
        errors.append(
            "Missing required file: dataset_description.json\n"
            "This file is required for BIDS derivatives."
        )
    else:
        # Validate dataset_description.json content
        try:
            with open(desc_file) as f:
                desc_data = json.load(f)

            # Check required fields
            required_fields = ["Name", "BIDSVersion", "GeneratedBy"]
            for field in required_fields:
                if field not in desc_data:
                    errors.append(f"dataset_description.json missing required field: '{field}'")

            # Check GeneratedBy structure if present
            if "GeneratedBy" in desc_data:
                if not isinstance(desc_data["GeneratedBy"], list):
                    errors.append("dataset_description.json: 'GeneratedBy' must be a list")
                elif desc_data["GeneratedBy"]:
                    # Check first entry has required fields
                    gen_by = desc_data["GeneratedBy"][0]
                    if not isinstance(gen_by, dict):
                        errors.append(
                            "dataset_description.json: GeneratedBy entries must be objects"
                        )
                    elif "Name" not in gen_by:
                        warnings_list.append(
                            "dataset_description.json: GeneratedBy entry should have 'Name' field"
                        )

        except json.JSONDecodeError as e:
            errors.append(f"dataset_description.json is not valid JSON: {e}")
        except Exception as e:
            errors.append(f"Error reading dataset_description.json: {e}")

    # Check subject directories
    subject_dirs = [d for d in derivatives_dir.iterdir() if d.is_dir()]

    if not subject_dirs:
        warnings_list.append("No subject directories found in derivatives")
    else:
        for subj_dir in subject_dirs:
            subj_name = subj_dir.name

            # Check subject directory naming
            if not subj_name.startswith("sub-"):
                # Skip non-subject directories (like sourcedata, code)
                if subj_name not in ["sourcedata", "code", ".git"]:
                    warnings_list.append(
                        f"Directory '{subj_name}' doesn't follow BIDS naming "
                        f"(should start with 'sub-')"
                    )
                continue

            # Check for expected subdirectories (all outputs go to anat/ per BIDS spec)
            expected_subdirs = ["anat", "func", "dwi"]
            has_subdirs = any((subj_dir / sd).exists() for sd in expected_subdirs)

            if not has_subdirs:
                warnings_list.append(
                    f"SubjectData '{subj_name}' has no standard BIDS subdirectories "
                    f"(anat, func, dwi)"
                )

            # Check for session subdirectories
            session_dirs = [
                d for d in subj_dir.iterdir() if d.is_dir() and d.name.startswith("ses-")
            ]
            for ses_dir in session_dirs:
                ses_name = ses_dir.name
                # Validate session naming
                if not ses_name.startswith("ses-"):
                    warnings_list.append(
                        f"Session directory '{ses_name}' in {subj_name} doesn't follow "
                        f"BIDS naming (should start with 'ses-')"
                    )

    # Check for unexpected files in root
    root_files = [f for f in derivatives_dir.iterdir() if f.is_file()]
    expected_root_files = [
        "dataset_description.json",
        "README",
        "README.md",
        "CHANGES",
        "LICENSE",
        ".bidsignore",
    ]

    for root_file in root_files:
        if root_file.name not in expected_root_files:
            warnings_list.append(
                f"Unexpected file in derivatives root: {root_file.name}\n"
                f"Consider moving to a subject directory or removing"
            )

    # Raise error if requested and errors found
    if errors and raise_on_error:
        error_msg = "BIDS derivatives validation failed:\n\nErrors:\n" + "\n".join(
            f"  - {e}" for e in errors
        )
        if warnings_list:
            error_msg += "\n\nWarnings:\n" + "\n".join(f"  - {w}" for w in warnings_list)
        raise BidsError(error_msg)

    return {"errors": errors, "warnings": warnings_list}


def aggregate_parcelstats(
    derivatives_dir: str | Path,
    output_dir: str | Path | None = None,
    pattern: str | Sequence[str] = ("*_parcelstats.tsv", "*_profile.tsv"),
    overwrite: bool = False,
    label_filter: str | None = None,
    analysis_filter: str | None = None,
    progress: bool = True,
) -> dict[str, Path]:
    """
    Aggregate subject-level parcelstats TSV files into group-level DataFrames.

    Scans a BIDS derivatives directory for parcelstats TSV files and combines
    them into single TSV files per output type, with each row representing a
    subject and each column representing one element of the subject vector
    (a brain region for fd/fnm/snm/afnm, a reference-map target for ntp).

    This is the "group" analysis level, similar to fMRIprep's group analysis.

    Parameters
    ----------
    derivatives_dir : str or Path
        Path to BIDS derivatives directory containing subject folders.
    output_dir : str or Path, optional
        Output directory for group-level TSV files. If None, uses
        derivatives_dir root.
    pattern : str or sequence of str, default=("*_parcelstats.tsv", "*_profile.tsv")
        Glob pattern(s) to match. A single pattern matches only that glob;
        the default matches both regular parcelstats outputs (fd, fnm,
        snm, afnm) and Profiling (ntp) ``*_profile.tsv`` outputs.
    overwrite : bool, default=False
        Overwrite existing group-level files.
    label_filter : str, optional
        Filter by mask label (e.g., 'lesion', 'WMH').
    analysis_filter : str, optional
        Filter by analysis type (e.g., 'FocalDamage', 'FunctionalNetworkMapping').

    Returns
    -------
    dict[str, Path]
        Dictionary mapping output type names to paths of created group TSV files.

    Raises
    ------
    BidsError
        If no parcelstats files are found or aggregation fails.

    Examples
    --------
    >>> from lacuna.io.bids import aggregate_parcelstats
    >>> # After running participant-level analysis
    >>> group_files = aggregate_parcelstats("output/lacuna")
    >>> print(group_files)
    {'method-fnm_atlas-schaefer2018parcels100networks7_desc-rmap_parcelstats':
     PosixPath('output/lacuna/group_method-fnm_atlas-schaefer2018..._parcelstats.tsv')}

    Notes
    -----
    The output TSV files have the following structure:
    - First column: participant_id (e.g., sub-001)
    - Second column: session_id (if present, e.g., ses-01)
    - Third column: label (if present, e.g., acuteinfarct)
    - Remaining columns: element names (parcels/targets) with their values

    This enables direct loading into statistical analysis tools.
    """
    import pandas as pd
    from tqdm import tqdm

    derivatives_dir = Path(derivatives_dir)
    if not derivatives_dir.exists():
        raise BidsError(f"Derivatives directory not found: {derivatives_dir}")

    output_dir = Path(output_dir) if output_dir else derivatives_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all parcelstats files (exclude group-level files from previous runs)
    patterns = [pattern] if isinstance(pattern, str) else list(pattern)
    seen: set[Path] = set()
    parcelstats_files = []
    for pat in patterns:
        for f in derivatives_dir.rglob(pat):
            if f.name.startswith("group_") or f in seen:
                continue
            seen.add(f)
            parcelstats_files.append(f)

    if not parcelstats_files:
        raise BidsError(
            f"No element tables (*_parcelstats.tsv / *_profile.tsv) found "
            f"matching {patterns!r} in {derivatives_dir}"
        )

    # Apply filters if specified
    if label_filter:
        parcelstats_files = [
            f
            for f in parcelstats_files
            if f"label-{label_filter}" in f.name or f"_label-{label_filter}_" in f.name
        ]
        if not parcelstats_files:
            raise BidsError(f"No element tables found with label '{label_filter}'")

    if analysis_filter:
        # Two sets of keywords per analysis:
        # - method_kw: exact match against method / source BIDS entities
        # - desc_kw:   substring match against the desc entity
        _analysis_patterns: dict[str, tuple[list[str], list[str]]] = {
            "focaldamage": (["fd", "focaldamage"], []),
            "fd": (["fd", "focaldamage"], []),
            "functionalnetworkmapping": (
                ["fnm", "functionalnetworkmapping"],
                ["rmap", "tmap", "zmap"],
            ),
            "fnm": (["fnm", "functionalnetworkmapping"], ["rmap", "tmap", "zmap"]),
            "structuralnetworkmapping": (["snm", "structuralnetworkmapping"], ["disconnection"]),
            "snm": (["snm", "structuralnetworkmapping"], ["disconnection"]),
            "acceleratedfunctionalnetworkmapping": (
                ["afnm", "acceleratedfunctionalnetworkmapping"],
                ["afnmstatistics", "lesionweights"],
            ),
            "afnm": (
                ["afnm", "acceleratedfunctionalnetworkmapping"],
                ["afnmstatistics", "lesionweights"],
            ),
            "neurotransmitterprofiling": (
                ["ntp", "neurotransmitterprofiling"],
                [],
            ),
            "ntp": (["ntp", "neurotransmitterprofiling"], []),
            # The analysis class is named Profiling; accept that spelling too
            # so a user filtering by the class name gets the same files as
            # filtering by the CLI target name.
            "profile": (["ntp", "neurotransmitterprofiling"], []),
        }
        filter_lower = analysis_filter.lower()
        method_kw, desc_kw = _analysis_patterns.get(filter_lower, ([filter_lower], []))

        def _matches_analysis(f: Path) -> bool:
            entities = _parse_bids_filename(f.name)
            method = entities.get("method", "").lower()
            source = entities.get("source", "").lower()
            desc = entities.get("desc", "").lower()
            # When a method/source entity is present it must exact-match. This
            # prevents e.g. filter='fnm' from picking up 'method-afnm' files via
            # the shared desc tokens (rmap/zmap/...) that both analyses produce.
            if method or source:
                return any(kw == method or kw == source for kw in method_kw)
            # Fall back to desc-substring match only for files that lack a
            # method/source entity (legacy / non-lacuna derivatives).
            return any(kw in desc for kw in desc_kw)

        parcelstats_files = [f for f in parcelstats_files if _matches_analysis(f)]
        if not parcelstats_files:
            raise BidsError(f"No element tables found for analysis '{analysis_filter}'")

    # Group files by output type (only sub- is stripped; ses-/label- are preserved)
    # Example: sub-CAS001_ses-01_label-acuteinfarct_atlas-schaefer2018_..._parcelstats.tsv
    # Output type: ses-01_label-acuteinfarct_atlas-schaefer2018_..._parcelstats
    file_groups: dict[str, list[tuple[Path, dict[str, str]]]] = {}

    for tsv_file in parcelstats_files:
        filename = tsv_file.name

        # Parse BIDS entities from filename
        entities = _parse_bids_filename(filename)

        # Extract the output type (everything after participant/session/label entities)
        # This is the part that should be consistent across subjects
        output_type = _extract_output_type(filename)

        if output_type not in file_groups:
            file_groups[output_type] = []

        file_groups[output_type].append((tsv_file, entities))

    # Create group-level TSV for each output type
    created_files: dict[str, Path] = {}
    subjects_per_type: dict[str, set[str]] = {}

    for output_type, files_with_entities in tqdm(
        file_groups.items(),
        desc="Collecting output types",
        unit="type",
        disable=not progress,
    ):
        # Build output filename
        group_filename = f"group_{output_type}.tsv"
        group_path = output_dir / group_filename

        if group_path.exists() and not overwrite:
            continue

        # Collect data from all subjects
        rows = []
        skipped_files = []
        for tsv_file, entities in tqdm(
            files_with_entities,
            desc=f"  Reading {output_type}",
            unit="file",
            leave=False,
            disable=not progress,
        ):
            try:
                df = pd.read_csv(tsv_file, sep="\t")

                # Pivot the data: element -> value becomes columns
                if "element" in df.columns and "value" in df.columns:
                    # Create a row dict with metadata + per-element values
                    row_data = {
                        "participant_id": entities.get("sub", "unknown"),
                    }
                    if "ses" in entities:
                        row_data["session_id"] = entities["ses"]
                    if "label" in entities:
                        row_data["label"] = entities["label"]

                    # Add all element values as columns
                    for _, element_row in df.iterrows():
                        element_name = element_row["element"]
                        row_data[element_name] = element_row["value"]

                    rows.append(row_data)
                else:
                    skipped_files.append(f"{tsv_file.name} (missing 'element'/'value' columns)")
            except Exception as e:
                warnings.warn(f"Failed to read {tsv_file}: {e}", stacklevel=2)
                continue

        if not rows:
            # Provide more context about why no valid data
            if skipped_files:
                warnings.warn(
                    f"No valid data for '{output_type}': "
                    f"{len(skipped_files)} file(s) skipped due to incompatible format. "
                    f"Files need 'element' and 'value' columns.",
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    f"No valid data for '{output_type}': all files were empty or failed to parse.",
                    stacklevel=2,
                )
            continue

        # Create group DataFrame
        group_df = pd.DataFrame(rows)

        # Sort by participant_id, then session_id if present
        sort_cols = ["participant_id"]
        if "session_id" in group_df.columns:
            sort_cols.append("session_id")
        group_df = group_df.sort_values(sort_cols).reset_index(drop=True)

        # Save group TSV
        group_df.to_csv(group_path, sep="\t", index=False)

        # Create sidecar JSON
        sidecar_path = group_path.with_suffix(".json")
        sidecar = {
            "Description": f"Group-level aggregation of {output_type}",
            "Sources": [str(f.relative_to(derivatives_dir)) for f, _ in files_with_entities],
            "NumberOfSubjects": len(rows),
            "Columns": {
                "participant_id": "Subject identifier",
            },
        }
        if "session_id" in group_df.columns:
            sidecar["Columns"]["session_id"] = "Session identifier"
        if "label" in group_df.columns:
            sidecar["Columns"]["label"] = "Mask label (e.g., lesion type)"

        # Add element columns description
        element_cols = [
            c for c in group_df.columns if c not in ["participant_id", "session_id", "label"]
        ]
        if element_cols:
            sidecar["Columns"]["<element_name>"] = "Value for each element (parcel/target)"
            sidecar["NumberOfElements"] = len(element_cols)

        with open(sidecar_path, "w") as f:
            json.dump(sidecar, f, indent=2)

        created_files[output_type] = group_path
        # The sub-* directory name, not participant_id: it is what the user
        # sees on disk and what `collect --list` prints, so the two agree.
        subjects_per_type[output_type] = {
            name for name in (subject_dir_name(path) for path, _ in files_with_entities) if name
        }

    _warn_on_uneven_coverage(subjects_per_type)
    return created_files


def subject_dir_name(path: Path) -> str | None:
    """The ``sub-*`` directory a derivative file sits under, or None.

    Walks up rather than indexing a fixed number of levels: a sessioned tree
    puts the file at ``sub-X/ses-Y/anat/`` and a plain one at ``sub-X/anat/``,
    so counting parents silently reports zero subjects for whichever layout
    it was not written for.
    """
    for parent in path.parents:
        if parent.name.startswith("sub-"):
            return parent.name
    return None


def format_collect_overview(
    derivatives_dir: str | Path,
    matched_files: set[Path],
) -> str:
    """What ``lacuna collect --list`` prints: one row per output type.

    Deliberately built from the SAME file scan the real run uses rather than
    from the statistics discovery, so the preview can never disagree with
    what collecting would actually write.
    """
    derivatives_dir = Path(derivatives_dir)
    by_type: dict[str, set[str]] = {}
    for path in matched_files:
        subject = subject_dir_name(path)
        if subject is None:
            continue
        by_type.setdefault(_extract_output_type(path.name), set()).add(subject)

    if not by_type:
        return (
            f"No collectable element tables found in {derivatives_dir}.\n"
            "Expected '*_parcelstats.tsv' or '*_profile.tsv' under sub-*/ directories."
        )

    complete = set().union(*by_type.values())
    header = ["output type", "subjects", "group table"]
    rows = [
        [
            output_type,
            f"{len(subjects)}" + ("" if subjects == complete else "  (!)"),
            f"group_{output_type}.tsv",
        ]
        for output_type, subjects in sorted(by_type.items())
    ]
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]

    def fmt(row):
        return "  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    lines = [f"Collectable output types in {derivatives_dir}:", "", fmt(header)]
    lines += [fmt(r) for r in rows]

    short = {t: sorted(complete - subs) for t, subs in by_type.items() if subs != complete}
    if short:
        lines += ["", f"(!) fewer than the {len(complete)} subject(s) seen across the tree:"]
        for output_type, missing in sorted(short.items()):
            shown = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
            lines.append(f"  {output_type} is missing {len(missing)}: {shown}")

    return "\n".join(lines)


def _warn_on_uneven_coverage(subjects_per_type: dict[str, set[str]]) -> None:
    """Warn when some output types cover fewer subjects than others.

    Group tables are written per output type, so a subject missing ONE
    output silently yields a short table for it while its siblings are
    complete -- and the shortfall is invisible until a design file with the
    full cohort meets it downstream. Names the missing subjects so the gap
    is actionable rather than merely reported.
    """
    if len(subjects_per_type) < 2:
        return
    complete = set().union(*subjects_per_type.values())
    short = {
        output_type: sorted(complete - subjects)
        for output_type, subjects in subjects_per_type.items()
        if subjects != complete
    }
    if not short:
        return
    logger.warning(
        "%d of %d output type(s) cover fewer than the %d subject(s) seen across the "
        "tree. Their group tables are correspondingly short:",
        len(short),
        len(subjects_per_type),
        len(complete),
    )
    for output_type, missing in sorted(short.items()):
        shown = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
        logger.warning("  %s is missing %d subject(s): %s", output_type, len(missing), shown)


def _parse_bids_filename(filename: str) -> dict[str, str]:
    """
    Parse BIDS entities from a filename.

    Parameters
    ----------
    filename : str
        BIDS filename (e.g., sub-001_ses-01_label-lesion_atlas-X_parcelstats.tsv)

    Returns
    -------
    dict[str, str]
        Dictionary of entity key-value pairs.
    """
    entities = {}

    # Remove extension
    name = filename
    for ext in [".tsv", ".json", ".nii.gz", ".nii"]:
        if name.endswith(ext):
            name = name[: -len(ext)]
            break

    # Parse key-value pairs
    parts = name.split("_")
    for part in parts:
        if "-" in part:
            key, value = part.split("-", 1)
            entities[key] = value

    return entities


def _extract_output_type(filename: str) -> str:
    """
    Extract the output type from a parcelstats filename.

    Removes subject-specific entities (sub-) to get the consistent
    output type that should match across subjects. Session and label
    entities are preserved so that each distinct output (e.g., different
    sessions or lesion labels) is aggregated into its own group file.

    Parameters
    ----------
    filename : str
        BIDS filename

    Returns
    -------
    str
        Output type string (e.g., ses-01_label-lesion_atlas-schaefer_parcelstats)
    """
    # Remove extension
    name = filename
    for ext in [".tsv", ".json"]:
        if name.endswith(ext):
            name = name[: -len(ext)]
            break

    # Split into parts and filter out subject-specific entities
    parts = name.split("_")
    output_parts = []

    for part in parts:
        # Skip only subject identifier
        if part.startswith("sub-"):
            continue
        output_parts.append(part)

    return "_".join(output_parts)
