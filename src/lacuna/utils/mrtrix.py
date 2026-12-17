"""
MRtrix3 command wrappers for tractography-based network mapping.

Provides Python wrappers around MRtrix3 commands (tckedit, tckmap, mrcalc)
for filtering tractograms by masks and computing disconnection maps.
"""

import os
import shutil
import subprocess
from pathlib import Path

import nibabel as nib

from lacuna.utils.cache import get_temp_dir, make_temp_file


class MRtrixError(Exception):
    """Raised when MRtrix3 commands fail or are not available."""

    pass


def _get_nthreads_args(n_jobs: int | None) -> list[str]:
    """
    Convert Python n_jobs convention to MRtrix3 -nthreads arguments.

    MRtrix3 behavior:
    - Omit -nthreads: Use all available CPUs (default)
    - -nthreads 0: Disable multi-threading
    - -nthreads N (N > 0): Use N threads

    Python convention (joblib-style):
    - n_jobs = None or -1: Use all available CPUs
    - n_jobs = 0: Invalid (we treat as "all CPUs")
    - n_jobs > 0: Use that many threads

    Parameters
    ----------
    n_jobs : int or None
        Number of threads in Python convention (-1 or None = all CPUs)

    Returns
    -------
    list[str]
        Arguments to append to MRtrix3 command. Empty list for "use all CPUs".
    """
    if n_jobs is None or n_jobs == -1 or n_jobs == 0:
        # Let MRtrix3 use its default (all available CPUs)
        return []
    elif n_jobs > 0:
        return ["-nthreads", str(n_jobs)]
    else:
        # Negative values other than -1 are invalid, use default
        return []


def check_mrtrix_available() -> bool:
    """
    Check if MRtrix3 commands are available in the system PATH.

    Returns
    -------
    bool
        True if all required MRtrix3 commands are available

    Raises
    ------
    MRtrixError
        If MRtrix3 is not installed or commands are not in PATH

    Examples
    --------
    >>> from lacuna.utils.mrtrix import check_mrtrix_available
    >>> try:
    ...     check_mrtrix_available()
    ...     print("MRtrix3 is available")
    ... except MRtrixError as e:
    ...     print(f"MRtrix3 not available: {e}")
    """
    required_commands = ["tckedit", "tckmap", "mrcalc"]

    missing_commands = []
    for cmd in required_commands:
        if shutil.which(cmd) is None:
            missing_commands.append(cmd)

    if missing_commands:
        raise MRtrixError(
            f"MRtrix3 commands not found in PATH: {', '.join(missing_commands)}\n"
            f"Please install MRtrix3: https://www.mrtrix.org/download/"
        )

    return True


def run_mrtrix_command(
    command: list[str], check: bool = True, capture_output: bool = False, verbose: bool = False
) -> subprocess.CompletedProcess:
    """
    Execute an MRtrix3 command with proper error handling.

    Parameters
    ----------
    command : list of str
        Command and arguments to execute
    check : bool, default=True
        If True, raises subprocess.CalledProcessError on non-zero exit
    capture_output : bool, default=False
        If True, captures stdout and stderr
    verbose : bool, default=True
        If True, prints the command being executed and allows output to display.
        If False, suppresses both command printing and MRtrix3 output.

    Returns
    -------
    subprocess.CompletedProcess
        Result of command execution

    Raises
    ------
    MRtrixError
        If command execution fails
    """
    if verbose:
        print(f"   Executing: {' '.join(command)}", flush=True)

    # When verbose=False, capture output to suppress it
    should_capture = capture_output or not verbose

    try:
        result = subprocess.run(
            command, check=check, capture_output=should_capture, text=True, encoding="utf-8"
        )
        return result
    except FileNotFoundError as e:
        raise MRtrixError(
            f"MRtrix3 command '{command[0]}' not found. "
            f"Please install MRtrix3: https://www.mrtrix.org/download/"
        ) from e
    except subprocess.CalledProcessError as e:
        raise MRtrixError(f"MRtrix3 command failed: {' '.join(command)}\n{e.stderr}") from e


def filter_tractogram_by_mask(
    tractogram_path: str | Path,
    mask: str | Path | nib.Nifti1Image,
    output_path: str | Path | None = None,
    n_jobs: int = 1,
    force: bool = False,
    verbose: bool = False,
) -> Path:
    """
    Filter a whole-brain tractogram to streamlines passing through a mask.

    Uses MRtrix3's tckedit with -include to extract only streamlines that
    intersect with the mask region.

    Parameters
    ----------
    tractogram_path : str or Path
        Path to whole-brain tractogram (.tck file)
    mask : str, Path, or nibabel.Nifti1Image
        Binary mask image or path to NIfTI file
    output_path : str, Path, or None
        Output path for filtered tractogram. If None, creates temp file.
    n_jobs : int, default=1
        Number of threads for MRtrix3 to use
    force : bool, default=False
        Overwrite existing output file
    verbose : bool, default=True
        If True, prints MRtrix3 commands being executed

    Returns
    -------
    Path
        Path to filtered tractogram file

    Raises
    ------
    MRtrixError
        If MRtrix3 command fails
    FileNotFoundError
        If input files don't exist

    Examples
    --------
    >>> from lacuna.utils.mrtrix import filter_tractogram_by_mask
    >>> filtered_tck = filter_tractogram_by_mask(
    ...     tractogram_path="whole_brain.tck",
    ...     mask="roi_mask.nii.gz",
    ...     output_path="filtered_streamlines.tck",
    ...     n_jobs=8
    ... )

    Notes
    -----
    - Input tractogram must be in same coordinate space as mask (typically MNI152)
    - Output is a .tck file containing only streamlines passing through mask
    - For large tractograms, this operation can be slow (minutes to hours)
    """
    tractogram_path = Path(tractogram_path)
    if not tractogram_path.exists():
        raise FileNotFoundError(f"Tractogram file not found: {tractogram_path}")

    # Handle mask - save to temp file if needed
    mask_path = None
    temp_mask_file = None

    if isinstance(mask, (str, Path)):
        mask_path = Path(mask)
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")
    elif isinstance(mask, nib.Nifti1Image):
        # Save to temporary file
        temp_mask_file = make_temp_file(suffix=".nii.gz", delete=False)
        mask_path = Path(temp_mask_file.name)
        nib.save(mask, mask_path)
    else:
        raise TypeError(f"mask must be str, Path, or nibabel.Nifti1Image, got {type(mask)}")

    # Determine output path. Use a fresh temp DIRECTORY and a not-yet-created
    # file inside it (rather than make_temp_file, which creates the file) so the
    # "already exists" guard below and MRtrix's own overwrite check don't trip on
    # our own auto-generated output.
    if output_path is None:
        output_path = get_temp_dir(prefix="tckedit_") / "output.tck"
    else:
        output_path = Path(output_path)

    # Check if output exists and force flag
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {output_path}\nUse force=True to overwrite"
        )

    try:
        # Build tckedit command
        cmd = [
            "tckedit",
            str(tractogram_path),
            str(output_path),
            "-include",
            str(mask_path),
        ]
        cmd.extend(_get_nthreads_args(n_jobs))

        if force:
            cmd.append("-force")

        # Execute
        run_mrtrix_command(cmd, verbose=verbose)

        return output_path

    finally:
        # Clean up temporary mask file if created
        if temp_mask_file is not None:
            try:
                os.unlink(mask_path)
            except Exception:
                pass


def compute_weighted_tdi_map(
    tractogram_path: str | Path,
    template: str | Path | nib.Nifti1Image,
    weights_path: str | Path,
    output_path: str | Path,
    n_jobs: int | None = None,
    force: bool = False,
    verbose: bool = False,
) -> Path:
    """Weighted track-density map: ``tckmap -tck_weights_in``.

    Like :func:`compute_tdi_map`, but each streamline contributes its weight
    from *weights_path* (a text file, one value per streamline in tractogram
    order) instead of a count of 1. Used for the ntp structural network maps,
    where the weight is a target's z-scored endpoint-product value.

    Parameters
    ----------
    tractogram_path : str or Path
        Path to tractogram (.tck file).
    template : str, Path, or nibabel.Nifti1Image
        Template image defining the output grid.
    weights_path : str or Path
        Text file with one weight per streamline, in tractogram order.
    output_path : str or Path
        Output NIfTI path.
    n_jobs : int or None, default None
        Threads for MRtrix3 (None/-1 = all CPUs).
    force : bool, default False
        Overwrite an existing output file.
    verbose : bool, default False
        Print the MRtrix3 command being executed.
    """
    tractogram_path = Path(tractogram_path)
    if not tractogram_path.exists():
        raise FileNotFoundError(f"Tractogram file not found: {tractogram_path}")
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")
    output_path = Path(output_path)
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {output_path}\nUse force=True to overwrite"
        )

    temp_template_file = None
    if isinstance(template, (str, Path)):
        template_path = Path(template)
        if not template_path.exists():
            raise FileNotFoundError(f"Template not found: {template_path}")
    elif isinstance(template, nib.Nifti1Image):
        temp_template_file = make_temp_file(suffix=".nii.gz", delete=False)
        template_path = Path(temp_template_file.name)
        nib.save(template, template_path)
    else:
        raise TypeError(f"template must be str, Path, or nibabel.Nifti1Image, got {type(template)}")

    try:
        cmd = [
            "tckmap",
            "-contrast",
            "tdi",
            "-tck_weights_in",
            str(weights_path),
            "-template",
            str(template_path),
            str(tractogram_path),
            str(output_path),
        ]
        cmd.extend(_get_nthreads_args(n_jobs))
        if force:
            cmd.append("-force")
        run_mrtrix_command(cmd, verbose=verbose)
        return output_path
    finally:
        if temp_template_file is not None:
            try:
                os.unlink(template_path)
            except Exception:
                pass


def compute_tdi_map(
    tractogram_path: str | Path,
    template: str | Path | nib.Nifti1Image,
    output_path: str | Path | None = None,
    n_jobs: int = 1,
    force: bool = False,
    verbose: bool = False,
) -> Path:
    """
    Compute Track Density Image (TDI) from a tractogram.

    Uses MRtrix3's tckmap to create a voxel-wise count of streamline endpoints
    or trajectories passing through each voxel.

    Parameters
    ----------
    tractogram_path : str or Path
        Path to tractogram (.tck file)
    template : str, Path, or nibabel.Nifti1Image
        Template image defining output grid, or path to NIfTI file
    output_path : str, Path, or None
        Output path for TDI map. If None, creates temp file.
    n_jobs : int, default=1
        Number of threads for MRtrix3 to use
    force : bool, default=False
        Overwrite existing output file
    verbose : bool, default=True
        If True, prints MRtrix3 commands being executed

    Returns
    -------
    Path
        Path to TDI map file

    Raises
    ------
    MRtrixError
        If MRtrix3 command fails
    FileNotFoundError
        If input files don't exist

    Examples
    --------
    >>> from lacuna.utils.mrtrix import compute_tdi_map
    >>> tdi = compute_tdi_map(
    ...     tractogram_path="filtered_streamlines.tck",
    ...     template="MNI152_T1_2mm.nii.gz",
    ...     output_path="tdi_map.nii.gz",
    ...     n_jobs=8
    ... )

    Notes
    -----
    - Template defines the output grid resolution and FOV
    - Uses -contrast tdi for standard track density imaging
    """
    tractogram_path = Path(tractogram_path)
    if not tractogram_path.exists():
        raise FileNotFoundError(f"Tractogram file not found: {tractogram_path}")

    # Handle template - save to temp file if needed
    template_path = None
    temp_template_file = None

    if isinstance(template, (str, Path)):
        template_path = Path(template)
        if not template_path.exists():
            raise FileNotFoundError(f"Template not found: {template_path}")
    elif isinstance(template, nib.Nifti1Image):
        # Save to temporary file
        temp_template_file = make_temp_file(suffix=".nii.gz", delete=False)
        template_path = Path(temp_template_file.name)
        nib.save(template, template_path)
    else:
        raise TypeError(f"template must be str, Path, or nibabel.Nifti1Image, got {type(template)}")

    # Determine output path
    if output_path is None:
        output_path = get_temp_dir(prefix="tckmap_") / "output.nii.gz"
    else:
        output_path = Path(output_path)

    # Check if output exists and force flag
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {output_path}\nUse force=True to overwrite"
        )

    try:
        # Build tckmap command
        cmd = [
            "tckmap",
            "-contrast",
            "tdi",
            "-template",
            str(template_path),
            str(tractogram_path),
            str(output_path),
        ]
        cmd.extend(_get_nthreads_args(n_jobs))

        if force:
            cmd.append("-force")

        # Execute
        run_mrtrix_command(cmd, verbose=verbose)

        return output_path

    finally:
        # Clean up temporary template file if created
        if temp_template_file is not None:
            try:
                os.unlink(template_path)
            except Exception:
                pass


def compute_disconnection_map(
    mask_tdi: str | Path | nib.Nifti1Image,
    whole_brain_tdi: str | Path | nib.Nifti1Image,
    output_path: str | Path | None = None,
    force: bool = False,
    verbose: bool = False,
) -> Path:
    """
    Compute disconnection map as ratio of mask TDI to whole-brain TDI.

    Uses MRtrix3's mrcalc to divide mask TDI by whole-brain TDI, producing
    a voxel-wise disconnection probability map.

    Parameters
    ----------
    mask_tdi : str, Path, or nibabel.Nifti1Image
        TDI from mask-filtered tractogram
    whole_brain_tdi : str, Path, or nibabel.Nifti1Image
        TDI from whole-brain tractogram (reference)
    output_path : str, Path, or None
        Output path for disconnection map. If None, creates temp file.
    force : bool, default=False
        Overwrite existing output file
    verbose : bool, default=True
        If True, prints MRtrix3 commands being executed

    Returns
    -------
    Path
        Path to disconnection map file

    Raises
    ------
    MRtrixError
        If MRtrix3 command fails
    FileNotFoundError
        If input files don't exist

    Examples
    --------
    >>> from lacuna.utils.mrtrix import compute_disconnection_map
    >>> disconn_map = compute_disconnection_map(
    ...     mask_tdi="mask_tdi.nii.gz",
    ...     whole_brain_tdi="whole_brain_tdi.nii.gz",
    ...     output_path="disconnection_map.nii.gz"
    ... )

    Notes
    -----
    - Values range from 0 (no disconnection) to 1 (complete disconnection)
    - The output is limited to white matter regions where the tractogram has streamlines
    - Voxels with zero whole-brain TDI (outside white matter) are set to 0
    """
    # Handle mask TDI input
    mask_tdi_path = None
    temp_mask_file = None

    if isinstance(mask_tdi, (str, Path)):
        mask_tdi_path = Path(mask_tdi)
        if not mask_tdi_path.exists():
            raise FileNotFoundError(f"Mask TDI not found: {mask_tdi_path}")
    elif isinstance(mask_tdi, nib.Nifti1Image):
        temp_mask_file = make_temp_file(suffix=".nii.gz", delete=False)
        mask_tdi_path = Path(temp_mask_file.name)
        nib.save(mask_tdi, mask_tdi_path)
    else:
        raise TypeError(f"mask_tdi must be str, Path, or nibabel.Nifti1Image, got {type(mask_tdi)}")

    # Handle whole-brain TDI input
    wb_tdi_path = None
    temp_wb_file = None

    if isinstance(whole_brain_tdi, (str, Path)):
        wb_tdi_path = Path(whole_brain_tdi)
        if not wb_tdi_path.exists():
            raise FileNotFoundError(f"Whole-brain TDI not found: {wb_tdi_path}")
    elif isinstance(whole_brain_tdi, nib.Nifti1Image):
        temp_wb_file = make_temp_file(suffix=".nii.gz", delete=False)
        wb_tdi_path = Path(temp_wb_file.name)
        nib.save(whole_brain_tdi, wb_tdi_path)
    else:
        raise TypeError(
            f"whole_brain_tdi must be str, Path, or nibabel.Nifti1Image, got {type(whole_brain_tdi)}"
        )

    # Determine output path
    if output_path is None:
        output_path = get_temp_dir(prefix="mrcalc_") / "output.nii.gz"
    else:
        output_path = Path(output_path)

    # Check if output exists and force flag
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {output_path}\nUse force=True to overwrite"
        )

    try:
        # Build mrcalc command
        cmd = [
            "mrcalc",
            str(mask_tdi_path),
            str(wb_tdi_path),
            "-divide",
            str(output_path),
        ]

        if force:
            cmd.append("-force")

        # Execute
        run_mrtrix_command(cmd, verbose=verbose)

        return output_path

    finally:
        # Clean up temporary files if created
        for temp_file, temp_path in [
            (temp_mask_file, mask_tdi_path),
            (temp_wb_file, wb_tdi_path),
        ]:
            if temp_file is not None:
                try:
                    os.unlink(temp_path)
                except Exception:
                    pass


def compute_whole_brain_tdi(
    tractogram_path: str | Path,
    output_1mm: str | Path | None = None,
    output_2mm: str | Path | None = None,
    n_jobs: int = 1,
    force: bool = False,
) -> dict[str, Path | None]:
    """
    Compute whole-brain Track Density Images (TDI) at 1mm and/or 2mm MNI resolution.

    Convenience function that computes TDI maps from a whole-brain tractogram
    using bundled MNI152 templates at different resolutions. This generates the
    reference connectivity maps needed for disconnection analysis.

    Parameters
    ----------
    tractogram_path : str or Path
        Path to whole-brain tractogram (.tck file)
    output_1mm : str, Path, or None, optional
        Output path for 1mm TDI map. If None, 1mm TDI is not computed.
    output_2mm : str, Path, or None, optional
        Output path for 2mm TDI map. If None, 2mm TDI is not computed.
    n_jobs : int, default=1
        Number of threads for MRtrix3 to use
    force : bool, default=False
        Overwrite existing output files

    Returns
    -------
    dict
        Dictionary with keys "tdi_1mm" and "tdi_2mm" containing Path objects
        to the computed TDI maps, or None if not computed.

    Raises
    ------
    MRtrixError
        If MRtrix3 command fails
    FileNotFoundError
        If tractogram file doesn't exist
    ValueError
        If neither output_1mm nor output_2mm is specified

    Examples
    --------
    >>> from lacuna.utils.mrtrix import compute_whole_brain_tdi
    >>>
    >>> # Compute both resolutions
    >>> tdis = compute_whole_brain_tdi(
    ...     tractogram_path="whole_brain.tck",
    ...     output_1mm="tdi_1mm.nii.gz",
    ...     output_2mm="tdi_2mm.nii.gz",
    ...     n_jobs=8
    ... )
    >>> print(f"1mm TDI: {tdis['tdi_1mm']}")
    >>> print(f"2mm TDI: {tdis['tdi_2mm']}")
    >>>
    >>> # Compute only 2mm resolution
    >>> tdis = compute_whole_brain_tdi(
    ...     tractogram_path="whole_brain.tck",
    ...     output_2mm="tdi_2mm.nii.gz",
    ...     n_jobs=8
    ... )

    Notes
    -----
    - Uses bundled FSL MNI152 T1 templates (1mm: 182×218×182, 2mm: 91×109×91)
    - Processing time scales with tractogram size (typically 5-30 minutes)
    - Output files can be large (hundreds of MB for dense tractograms)
    - These TDI maps serve as reference connectivity for disconnection analysis

    See Also
    --------
    compute_tdi_map : Lower-level function for custom TDI computation
    StructuralNetworkMapping : Analysis that uses whole-brain TDI as reference
    """
    from lacuna.assets.templates import load_template

    if output_1mm is None and output_2mm is None:
        raise ValueError("At least one of output_1mm or output_2mm must be specified")

    tractogram_path = Path(tractogram_path)
    if not tractogram_path.exists():
        raise FileNotFoundError(f"Tractogram file not found: {tractogram_path}")

    results = {"tdi_1mm": None, "tdi_2mm": None}

    # Compute 1mm TDI if requested
    if output_1mm is not None:
        print("Computing 1mm whole-brain TDI...")
        template_1mm = load_template("MNI152NLin2009cAsym_res-1")
        output_1mm_path = Path(output_1mm)

        if output_1mm_path.exists() and not force:
            print(f"✓ 1mm TDI already exists: {output_1mm_path}")
            results["tdi_1mm"] = output_1mm_path
        else:
            tdi_1mm_path = compute_tdi_map(
                tractogram_path=tractogram_path,
                template=template_1mm,
                output_path=output_1mm_path,
                n_jobs=n_jobs,
                force=force,
            )
            results["tdi_1mm"] = tdi_1mm_path
            print(f"✓ 1mm TDI saved to: {tdi_1mm_path}")

    # Compute 2mm TDI if requested
    if output_2mm is not None:
        print("Computing 2mm whole-brain TDI...")
        template_2mm = load_template("MNI152NLin2009cAsym_res-2")
        output_2mm_path = Path(output_2mm)

        if output_2mm_path.exists() and not force:
            print(f"✓ 2mm TDI already exists: {output_2mm_path}")
            results["tdi_2mm"] = output_2mm_path
        else:
            tdi_2mm_path = compute_tdi_map(
                tractogram_path=tractogram_path,
                template=template_2mm,
                output_path=output_2mm_path,
                n_jobs=n_jobs,
                force=force,
            )
            results["tdi_2mm"] = tdi_2mm_path
            print(f"✓ 2mm TDI saved to: {tdi_2mm_path}")

    return results
