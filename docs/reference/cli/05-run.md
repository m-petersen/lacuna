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
| `ntp` | `neurotransmitterprofiling` | Relate lesions to reference-map sets (focal/structural/functional lenses) |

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

## `lacuna run ntp` — Neurotransmitter Profiling

Relates a lesion to the neurotransmitter atlas prepared under `--ntatlas-dir` through up to
three lenses: focal overlap, structural streamline endpoint-product weights, and the
per-target functional network maps built at prepare time. Every target is scored
independently at every stage — no joint fit anywhere — following the univariate
recommendation of Lawn et al. (2026, bioRxiv 10.64898/2026.06.10.731385). The set and
its per-lens products must be prepared first with
[`lacuna prepare ntp`](04-prepare.md#lacuna-prepare-ntp).

!!! note "Two sources in one atlas: PET and mRNA"
    The bundled atlas holds two reference-map sources side by side: `pet/` (22
    receptor/transporter PET maps) and `mrna/` (Allen Human Brain Atlas expression of
    the matching neurotransmitter genes). `--source` picks which to profile against
    (`pet` by default, `mrna`, or `both`). A custom set saved flat (its
    `provenance.json` at the top of `--ntatlas-dir`) is used as-is. A directory that is
    not a prepared atlas fails with the `lacuna fetch ntatlas` hint, and a set whose
    recorded domain is not `neurotransmitter` is refused.

!!! warning "Cross-lens magnitude is not comparable"
    The three lenses agree on profile *shape* (which targets rank high/low for a
    given lesion) but their *magnitudes* are not comparable: each lens's scale is set
    by a different mechanism (in-lesion map values; per-streamline weights z-scored
    across the tractogram; Fisher-z correlations across connectome subjects).
    Standardize each lens's profile within lesion before combining lenses in
    downstream models. See
    [Validating the profile analysis](../../explanation/04-profiling-validation.md#5-how-the-three-lenses-relate-and-the-magnitude-incomparability-warning)
    for measurements of how the lenses relate (note those numbers were taken under the
    earlier joint-fit/endpoint-mean pipeline).

### Profiling options

| Option | Description |
|--------|-------------|
| `--ntatlas-dir PATH` | **(required)** The prepared atlas (from `lacuna fetch ntatlas`, products from `lacuna prepare ntp`). |
| `--source {pet,mrna,both}` | Reference-map source to profile against (default: `pet`). `both` writes one set of profiles per source, told apart by a `source-` entity (`method-ntp_source-pet_lens-…`, `method-ntp_source-mrna_lens-…`). |
| `--lenses LENS [...]` | Lenses to compute (`focal`, `structural`, `functional`). Default: auto-select from the products available under `--ntatlas-dir`. |
| `--structural-score {mean,share,shareleft,shareright,shareinter,diversity,all}` | Structural aggregate to write. `mean` (default): the per-streamline mean weight over the interrupted streamlines — size-independent, *what kind* of streamlines were cut. `share`: the fraction of the tractogram's total weight for the target carried by them (Koch's `Percent` analogue) — size-coupled, *how much* of the target's connectivity was cut. `shareleft`/`shareright`/`shareinter`: the share restricted to streamlines with both endpoints in one hemisphere, or one in each (16.8% of dTOR985 is interhemispheric). `diversity`: see below. `all` writes every aggregate. |
| `--functional-score {mean,share,shareleft,shareright,diversity,all}` | Functional aggregate to write. The lens reads the prepared per-target functional network maps under the lesion, so **no connectome is needed at run time**. `mean` (default): the in-lesion mean — size-independent, the profile shape. `share`: the fraction of the target's whole-map positive mass inside the lesion — size-coupled; its denominator is the target's positive-coupling footprint under the connectome used at **prepare** time, not a receptor pool. `shareleft`/`shareright`: the same fraction normalized within each hemisphere. `diversity`: see below. `all` writes every aggregate. |
| `--focal-score {mean,share,shareleft,shareright,diversity,all}` | Focal aggregate to write. `mean` (default): the in-lesion mean of the **pattern** — size-independent, the profile shape. `share`: the fraction of the target's total **density** inside the lesion — size-coupled, and on tracer maps literally the fraction of that target's binding the lesion covers. It needs a set whose densities are recoverable. `shareleft`/`shareright`: the same fraction normalized within each hemisphere. `diversity`: see below. `all` writes every aggregate. |
| `--normalize-targets {none,demean,zscore}` | Normalize each subject's profile across its targets, for every lens. `demean` subtracts the subject's mean over targets; `zscore` also divides by their standard deviation. Both drop the overall magnitude (which mostly tracks lesion size) and keep the shape. Default: `none`. The mode is not part of the filename, so write runs that differ only in it to different output directories. |
| `--struct-connectome-path PATH` | Structural connectome tractogram (`.tck`) for the structural lens. Must be the same tractogram the structural product was built from. |

Each aggregate is its own `element`/`value` file, named by a `desc-` entity: `source-<source>_lens-<lens>_desc-<aggregate>_profile.tsv` (no `source-` entity for a flat custom set). `mean` is the size-independent profile shape; the shares are size-coupled damage magnitudes.

`diversity` is a one-row table holding the mean **effective number of co-present targets** under the lesion, read from the lens's diversity map (`lens-<lens>_desc-diversity_map.nii.gz`; the focal and functional maps ship with `lacuna fetch ntatlas`, the structural one is written by `lacuna prepare ntp --struct-connectome-path`). It runs from 1 (one target dominates) to the target count (all equally present). It is a *placement* statistic with no target axis, so it is kept in its own file and never joins the profile's tested vector. Presence is the **positive** part of each map. Because the targets are heavily collinear (23 pairs at |r| ≥ 0.70 in the bundled PET maps), read it as a relative measure across lesions, not a literal count of independent systems. The focal diversity correlates r = +0.56 with a gray-matter prior, so about a third of it is how much gray matter the lesion covers. A missing diversity map omits the score with a warning.

### Performance options

| Option | Description |
|--------|-------------|
| `--nprocs N` | Number of parallel processes (-1 for all CPUs) |
| `--batch-size N` | Number of subjects to process before writing outputs (-1 for all). Lower values produce incremental output and reduce peak memory. |

### Examples

```bash
# Score the prepared set with its auto-selected lenses
lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas

# Focal lens only
lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas --lenses focal

# PET and mRNA profiles side by side
lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas --source both

# Structural lens, explicit tractogram
lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas \
    --lenses structural --struct-connectome-path /path/to/tractogram.tck

# All three lenses. Only the structural lens needs an input at run time --
# the functional lens reads the network maps written by 'lacuna prepare ntp'.
lacuna run ntp /bids /output --ntatlas-dir /data/ntatlas \
    --struct-connectome-path ~/.cache/lacuna/dtor985/dtor985.tck \
    --lenses focal structural functional \
    --focal-score all --functional-score all --structural-score all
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

