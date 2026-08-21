# Run command

The `lacuna run` command runs lesion network mapping analyses on derivative lesion mask datasets organized with BIDS-style naming conventions.

## Synopsis

```
lacuna run <analysis> <bids_dir> <output_dir> [options]
```

## Available Analyses

| Analysis | Alias | Description |
|----------|-------|-------------|
| `fd` | `focaldamage` | Lesion overlap with brain parcellations |
| `fnm` | `functionalnetworkmapping` | Voxel-level functional connectivity mapping |
| `afnm` | `acceleratedfunctionalnetworkmapping` | Accelerated parcel-level functional network mapping (M @ C) |
| `snm` | `structuralnetworkmapping` | White matter disconnection mapping |
| `ntf` | `neurotransmitterfingerprinting` | Relate lesions to reference-map sets (focal/structural/functional lenses) |

## Shared Options

All `lacuna run` subcommands share these options:

### Required arguments

| Argument | Description |
|----------|-------------|
| `bids_dir` | Root folder of dataset using BIDS-style naming (`sub-XXXXX` folders at top level), OR path to a single NIfTI mask file for quick analysis |
| `output_dir` | Output directory for derivatives |

### BIDS filtering options

| Option | Description |
|--------|-------------|
| `--participant-label LABEL [...]` | Subject IDs to process (without `sub-` prefix) |
| `--session-id SESSION [...]` | Session IDs to process (without `ses-` prefix) |
| `--pattern GLOB` | Glob pattern to filter mask files (e.g., `*label-WMH*`) |

### Mask space options

| Option | Description |
|--------|-------------|
| `--mask-space SPACE` | Coordinate space of input masks (e.g., `MNI152NLin6Asym`). Required if not detectable from filename or sidecar JSON. |

### Performance options

| Option | Description |
|--------|-------------|
| `--nprocs N` | Number of parallel processes (-1 for all CPUs, default: -1). Also used for MRtrix3 thread count in SNM. |
| `--batch-size N` | Number of masks to process together per batch. Use -1 for all masks at once (fastest). Lower values reduce peak memory. |
| `-w PATH`, `--tmp-dir PATH` | Temporary directory for intermediate files (**SNM only**; default: `$LACUNA_TMP_DIR` or `./tmp`) |

### Other options

| Option | Description |
|--------|-------------|
| `--overwrite` | Overwrite existing output files |
| `--on-empty {warn,skip,error}` | Handle empty / no-overlap masks: `warn` (default, zero-valued outputs), `skip`, or `error` |
| `--keep-intermediate` | Keep intermediate results in output |
| `-v`, `--verbose` | Increase verbosity (`-v`=INFO, `-vv`=DEBUG) |

---

## `lacuna run fd` — Focal Damage

Computes lesion overlap with brain parcellations (atlases). For each parcel, calculates the percentage of voxels overlapping with the lesion mask.

### FocalDamage options

| Option | Description |
|--------|-------------|
| `--parcel-atlases ATLAS [...]` | Atlas names to use. Use `lacuna info atlases` to list available atlases. |
| `--custom-parcellation NAME NIFTI LABELS SPACE` | Custom parcellation: a short name for output labelling, NIfTI file path, labels file path, and coordinate space (e.g., `MNI152NLin6Asym`). Can be specified multiple times. |

!!! note
    At least one of `--parcel-atlases` or `--custom-parcellation` must be provided.

### Examples

```bash
# Basic focal damage with one atlas
lacuna run fd /bids /output --parcel-atlases schaefer2018parcels100networks7

# Multiple atlases
lacuna run fd /bids /output \
    --parcel-atlases schaefer2018parcels400networks17 tian2020parcels32

# With custom parcellation
lacuna run fd /bids /output \
    --custom-parcellation MyAtlas /path/to/my_atlas.nii.gz /path/to/labels.txt MNI152NLin6Asym

# Mix bundled and custom atlases
lacuna run fd /bids /output \
    --parcel-atlases schaefer2018parcels100networks7 \
    --custom-parcellation MyAtlas /path/to/my_atlas.nii.gz /path/to/labels.txt MNI152NLin6Asym
```

---

## `lacuna run fnm` — Functional Network Mapping

Computes functional connectivity disruption using a normative functional connectome. Generates correlation, z-score, t-score, and p-value maps.

### FunctionalNetworkMapping options

| Option | Description |
|--------|-------------|
| `--connectome-path PATH` | **(required)** Path to HDF5 connectome file or directory of batch files (from `lacuna fetch gsp1000`) |
| `--method {boes,pini}` | Timeseries extraction method (default: `boes`). `boes` = mean timeseries across lesion voxels. `pini` = PCA-based selection of representative voxels. |
| `--pini-percentile N` | For PINI method: PC1 loading percentile threshold (default: 20) |
| `--no-p-map` | Disable p-value map computation (enabled by default) |
| `--fdr-alpha ALPHA` | FDR correction alpha (default: 0.05, use 0 to disable) |
| `--t-threshold VALUE` | Create binary mask for \|t\| > threshold |
| `--output-resolution {1,2}` | Output resolution in mm (default: match input) |
| `--no-return-input-space` | Keep outputs in connectome space (default: transform to input space) |

### Parcel aggregation options

| Option | Description |
|--------|-------------|
| `--parcel-atlases ATLAS [...]` | Aggregate FNM outputs to these atlases. Use `lacuna info atlases` to list. |
| `--custom-parcellation NAME NIFTI LABELS SPACE` | Custom parcellation for aggregation: a short name for output labelling, NIfTI file path, labels file path, and coordinate space. Can be specified multiple times. |

### Examples

```bash
# Basic functional network mapping
lacuna run fnm /bids /output \
    --connectome-path ~/.cache/lacuna/connectomes/gsp1000/processed/

# With PINI method and atlas aggregation
lacuna run fnm /bids /output \
    --connectome-path /data/gsp1000_batches \
    --method pini \
    --parcel-atlases schaefer2018parcels100networks7

# Specific participants with t-threshold
lacuna run fnm /bids /output \
    --connectome-path /data/gsp1000_batches \
    --participant-label 001 002 \
    --t-threshold 3.0
```

---

## `lacuna run afnm` — Accelerated Functional Network Mapping

Parcel-level functional lesion network mapping via matrix multiplication: `AFNMAP = M × C`, where `M` is the lesion-by-parcel weight matrix and `C` is a precomputed group-average parcel-level functional connectivity matrix (produced by `lacuna prepare afnm`). Runs in a fraction of the time of voxel-level FNM at the cost of parcel-resolution output.

### AcceleratedFunctionalNetworkMapping options

| Option | Description |
|--------|-------------|
| `--matrix-path PATH` | **(required)** Parcel-level group FC matrix TSV (from `lacuna prepare afnm`) |
| `--lesion-weighting {fractional,binary,voxel_count}` | How to build the lesion→parcel row vector `m` (default: `fractional`). `fractional` = `1/n_regions_touched`; `binary` = 0/1; `voxel_count` = fraction of parcel voxels covered. |
| `--parcel-atlases ATLAS` | Atlas name matching the parcellation used to build `--matrix-path`. Exactly one atlas required. |
| `--custom-parcellation NAME NIFTI LABELS SPACE` | Custom parcellation matching `--matrix-path`. |

### Examples

```bash
# Basic accelerated FNM run
lacuna run afnm /bids /output \
    --matrix-path /data/parcellated/GSP1000_schaefer400.tsv \
    --parcel-atlases schaefer2018parcels400networks17

# Binary lesion weighting
lacuna run afnm /bids /output \
    --matrix-path /data/parcellated/GSP1000_schaefer400.tsv \
    --parcel-atlases schaefer2018parcels400networks17 \
    --lesion-weighting binary
```

---

## `lacuna run snm` — Structural Network Mapping

Computes white matter disconnection using tractography. Generates disconnection maps showing regions affected by streamline interruption through lesioned tissue.

!!! warning "MRtrix3 required"
    This analysis requires MRtrix3 to be installed and in PATH.

### StructuralNetworkMapping options

| Option | Description |
|--------|-------------|
| `--connectome-path PATH` | **(required)** Path to `.tck` tractogram file (from `lacuna fetch dtor985`) |
| `--parcel-atlases NAME [...]` | Atlas(es) for disconnectivity/ROI outputs. Use `lacuna info atlases` to list. |
| `--custom-parcellation NAME NIFTI LABELS SPACE` | Custom parcellation: a short name for output labelling, NIfTI file path, labels file path, and coordinate space. Can be specified multiple times. |
| `--compute-disconnectivity-matrix` | Compute disconnectivity matrices (requires `--parcel-atlases` or `--custom-parcellation`) |
| `--compute-roi-disconnection` | Compute per-ROI disconnection values (requires `--parcel-atlases` or `--custom-parcellation`) |
| `--output-resolution {1,2}` | Output resolution in mm (default: 2) |
| `--no-cache-tdi` | Disable TDI caching (enabled by default) |
| `--no-return-input-space` | Keep outputs in connectome space (default: transform to input space) |
| `--show-mrtrix-output` | Display MRtrix3 command output |

### Examples

```bash
# Basic structural network mapping
lacuna run snm /bids /output \
    --connectome-path ~/.cache/lacuna/connectomes/dtor985/dtor985.tck

# With ROI disconnection and 4 threads
lacuna run snm /bids /output \
    --connectome-path /data/dtor985.tck \
    --parcel-atlases schaefer2018parcels100networks7 \
    --compute-roi-disconnection \
    --nprocs 4
```

---

## `lacuna run ntf` — Neurotransmitter Fingerprinting

Relates a lesion to the neurotransmitter atlas prepared under `--ntatlas-dir` through up to
three lenses: focal overlap, structural streamline endpoint-product weights, and
per-target temporal correlation against a normative connectome. Every target is scored
independently at every stage — no joint fit anywhere — following the univariate
recommendation of Lawn et al. (2026, bioRxiv 10.64898/2026.06.10.731385). The set and
its per-lens products must be prepared first with
[`lacuna prepare ntf`](04-prepare.md#lacuna-prepare-ntf).

!!! note "One atlas per `--ntatlas-dir`"
    This command is the neurotransmitter target: the directory it points at IS the
    prepared atlas (flat layout — provenance, target maps, and per-lens products at
    the top level), so there is nothing to select. A directory that is not a prepared
    atlas fails with the `lacuna fetch ntatlas` hint, and an atlas whose recorded
    domain is not `neurotransmitter` is refused — the command only works with
    neurotransmitter atlas data.

!!! warning "Cross-lens magnitude is not comparable"
    The three lenses agree on fingerprint *shape* (which targets rank high/low for a
    given lesion) but their *magnitudes* are not comparable: each lens's scale is set
    by a different mechanism (in-lesion map values; per-streamline weights z-scored
    across the tractogram; Fisher-z correlations across connectome subjects).
    Standardize each lens's fingerprint within lesion before combining lenses in
    downstream models. See
    [Validating the fingerprint analysis](../../explanation/04-fingerprint-validation.md#5-how-the-three-lenses-relate-and-the-magnitude-incomparability-warning)
    for measurements of how the lenses relate (note those numbers were taken under the
    earlier joint-fit/endpoint-mean pipeline).

### Fingerprint options

| Option | Description |
|--------|-------------|
| `--ntatlas-dir PATH` | **(required)** A `lacuna prepare ntf` output directory: the prepared atlas itself. |
| `--lenses LENS [...]` | Lenses to compute (`focal`, `structural`, `functional`). Default: auto-select from the products available under `--ntatlas-dir`. |
| `--structural-score {mean,share,both}` | Which structural aggregate(s) to emit. `mean` (the default): per-streamline mean weight over the interrupted streamlines — size-independent, *what kind* of streamlines were cut. `share`: disconnected-weight share — the fraction of the tractogram's total weight for the target carried by the interrupted streamlines (Koch's `Percent` analogue) — size-coupled, *how much* of the target's connectivity was cut. `both` writes one TSV per aggregate, distinguished by a `desc-` entity (`desc-mean`, `desc-share`). In each file the chosen aggregate is the primary `value` column (what `lacuna statistics` consumes), and both aggregates always appear as their own TSV columns. |
| `--functional-score {temporal,spatial,both}` | How the functional lens scores the lesion. `temporal` (the default): per connectome subject, correlate the lesion's seed timecourse with each target's stage-1 reference timeseries (needs `--func-connectome-path`; the connectome is streamed one subject at a time, peak memory well under 1 GB). `spatial`: read the prepared per-target functional network maps under the lesion — no connectome needed at run time; across 23 test lesions the spatial mean reproduced the temporal fingerprint at Spearman ≥ 0.96 (median ≈ 1.0). `both` emits one fingerprint per method (`desc-temporal` plus the spatial file(s) selected by `--spatial-score`). |
| `--spatial-score {mean,share,both}` | Aggregate the spatial functional method reports as the primary `value`. `mean` (the default): mean of the in-lesion network-map values — size-independent, the fingerprint shape. `share`: the fraction of that target's whole-map positive mass falling inside the lesion — comparable *across* targets (a raw sum carries each target's own map scale) and size-coupled, so a network-damage magnitude rather than a fingerprint shape (its rank agreement with the temporal fingerprint drops to ~0.73 for small lesions). This is the spatial counterpart of `--structural-score share`. Note the denominator: for functional network maps it is the target's positive-coupling footprint under the connectome used at prepare time, **not** a receptor pool, so a different connectome changes the number. `both` writes one `desc-spatialmean` and one `desc-spatialshare` file. Every spatial file carries both aggregates as `mean`/`share` TSV columns, plus `share_left`/`share_right` — the same fraction normalized *within* each hemisphere (world x < 0 and x > 0; midline voxels count in neither). Hemisphere denominators are within-hemisphere on purpose: the maps are not left-right symmetric, so a whole-map denominator would make a left lesion score lower than an identical right one purely because that target carries less mass on the left. The cost is that `share_left` + `share_right` does not sum to `share`. A lesion that does not reach a hemisphere scores `0.0` there; `NaN` means only that the target has no mass in that hemisphere. Only meaningful together with `--functional-score spatial`/`both`. |

Both functional fingerprint files also carry an `overlap` scalar in their sidecar JSON: the mean **effective number of co-present NT networks** under the lesion, read from the `lens-functional_desc-overlap_map.nii.gz` written by `lacuna prepare ntf --func-connectome-path`. It runs from 1 (the lesion sits where one network dominates) to the target count (all networks equally present), and is a *placement* statistic rather than a fingerprint — the 22-target profile is normalized within lesion and so cannot express it. Two caveats. Presence is the **positive** part of each target's mean voxel correlation; using `|r|` instead collapses the map's spread from sd 5.05 to 1.19 and it stops discriminating anything. And because the targets are heavily collinear (23 pairs at |r| ≥ 0.70 in the bundled atlas), near-duplicate targets count as separate systems, so read the value as a relative measure across lesions, not as a literal count of independent systems. If the atlas has no overlap map the score is omitted with a warning rather than failing the run.
| `--func-connectome-path PATH` | HDF5 functional connectome (file or batch directory) for the functional lens's temporal scoring. Must be the same connectome the functional product was prepared from. |
| `--struct-connectome-path PATH` | Structural connectome tractogram (`.tck`) for the structural lens. Must be the same tractogram the structural product was built from. |

### Performance options

| Option | Description |
|--------|-------------|
| `--nprocs N` | Number of parallel processes (-1 for all CPUs) |
| `--batch-size N` | Number of subjects to process before writing outputs (-1 for all). Lower values produce incremental output and reduce peak memory. |

### Examples

```bash
# Score the prepared set with its auto-selected lenses
lacuna run ntf /bids /output --ntatlas-dir /data/ntatlas_nt

# Focal lens only
lacuna run ntf /bids /output --ntatlas-dir /data/ntatlas_nt --lenses focal

# Structural lens, explicit tractogram
lacuna run ntf /bids /output --ntatlas-dir /data/ntatlas_nt \
    --lenses structural --struct-connectome-path /path/to/tractogram.tck

# All three lenses, both connectomes supplied
lacuna run ntf /bids /output --ntatlas-dir /data/ntatlas_nt \
    --func-connectome-path ~/.cache/lacuna/gsp1000/ \
    --struct-connectome-path ~/.cache/lacuna/dtor985/dtor985.tck \
    --lenses focal structural functional
```

## Input Requirements

### Expected directory structure

```
my_study/
├── dataset_description.json
├── sub-001/
│   └── ses-01/
│       └── anat/
│           └── sub-001_ses-01_space-MNI152NLin6Asym_mask.nii.gz
└── sub-002/
    └── ses-01/
        └── anat/
            └── sub-002_ses-01_space-MNI152NLin6Asym_mask.nii.gz
```

### Required files

| File | Description |
|------|-------------|
| `dataset_description.json` | Dataset metadata (BIDS-style) |
| `*_mask.nii.gz` | Binary mask in MNI space |

## Environment Variables

| Variable | Description |
|----------|-------------|
| `LACUNA_TMP_DIR` | Custom temporary directory (default: `./tmp`) |

