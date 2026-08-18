# Prepare command

The `lacuna prepare` command precomputes the non-subject-specific data product a
given analysis consumes. Targets are named after the analysis they prepare for
(mirroring `lacuna run`). There are two targets:

| Target | Produces | Consumed by |
|--------|----------|-------------|
| `afnm` | A parcel-level N×N connectivity matrix | `--matrix-path` in [`lacuna run afnm`](05-run.md#lacuna-run-afnm-accelerated-functional-network-mapping) |
| `ntf` | A normalized neurotransmitter atlas and its per-lens products | `--ntatlas-dir` in [`lacuna run ntf`](05-run.md#lacuna-run-ntf-neurotransmitter-fingerprinting) |

## Synopsis

```
lacuna prepare afnm --connectome-path <PATH> \
                    (--parcel-atlases <ATLAS> [...] | --custom-parcellation ...) \
                    --output <DIR> [options]

lacuna prepare ntf [--reference-maps <SOURCE>] --ntatlas-dir <DIR> [options]
```

## `lacuna prepare afnm`

Given a voxelwise functional connectome (HDF5, the same format as
[`lacuna run fnm`](05-run.md)) and a parcellation, `lacuna prepare afnm` produces a
connectivity matrix — a TSV with parcel labels as row/column index plus
a JSON sidecar describing provenance. Build it once per parcellation and reuse it
for all subjects in `lacuna run afnm`.

### Required arguments

| Argument | Description |
|----------|-------------|
| `--connectome-path PATH` | Voxelwise functional connectome: HDF5 file or directory. |
| `--output DIR` | Output directory for the connectivity matrix TSV + JSON sidecar. |

### Parcellation selection

At least one of these must be supplied. Each atlas produces its own output file.

| Option | Description |
|--------|-------------|
| `--parcel-atlases ATLAS [...]` | Bundled atlas name(s). Use `lacuna info atlases` to list. |
| `--custom-parcellation NAME NIFTI LABELS SPACE` | Custom parcellation: short name for output labelling, NIfTI path, labels file, coordinate space. Repeat for multiple. |

### Example

```bash
lacuna prepare afnm \
    --connectome-path ~/.cache/lacuna/connectomes/gsp1000/processed/ \
    --parcel-atlases schaefer2018parcels400networks17 \
    --output /data/parcellated/
```

### Output

Two connectivity matrices per atlas — the group-average Pearson r (`desc-fcgroupr`)
and its Fisher-z transform (`desc-fcgroupz`) — each a TSV plus a JSON sidecar:

```
method-parcellate_atlas-schaefer2018parcels400networks17_desc-fcgroupr_connmatrix.tsv
method-parcellate_atlas-schaefer2018parcels400networks17_desc-fcgroupz_connmatrix.tsv
```

The TSV uses parcel labels as both row index and column headers; the JSON sidecar
records the source connectome, atlas, and shape. `lacuna run afnm` consumes the
`fcgroupz` matrix via `--matrix-path`.

## `lacuna prepare ntf`

Builds a named reference-map atlas — a bundled collection (e.g. the neurotransmitter
PET collection), a directory of NIfTI maps, or a ROI table painted onto a
parcellation — normalizes it, and optionally precomputes the per-lens products
[`lacuna run ntf`](05-run.md#lacuna-run-ntf-neurotransmitter-fingerprinting) consumes: a
functional stage-1 reference-timeseries product (`--func-connectome-path`) and a
structural per-streamline endpoint-value product (`--struct-connectome-path`). The `--ntatlas-dir` directory
**is** the atlas (flat layout, one atlas per invocation); `lacuna run ntf` consumes it
via `--ntatlas-dir`.

### Required arguments

| Argument | Description |
|----------|-------------|
| `--reference-maps SOURCE` | The atlas source: a bundled collection name (e.g. `nt`), a directory of NIfTI maps, or a ROI-table `*.tsv` (requires `--parcellation`). **Optional when `--ntatlas-dir` already holds a prepared atlas** (e.g. from [`lacuna fetch ntatlas`](03-fetch.md)) — the invocation then just adds products to it. The atlas name (bundled name / directory basename / table stem, or `--atlas-name` if given) becomes the `refmap-<name>` entity in `lacuna run ntf` output filenames and must be a plain alphanumeric slug. |
| `--ntatlas-dir DIR` | The atlas directory — the same one `lacuna run ntf` consumes. Written flat: provenance, target maps, products, and network maps at the top level. Created when building from `--reference-maps`; must already be a prepared atlas when only adding products. |

### Optional inputs

| Option | Description |
|--------|-------------|
| `--atlas-name NAME` | Explicit name for the atlas built from `--reference-maps` (build mode only). Overrides the default name — required when that default isn't a plain alphanumeric slug. |
| `--func-connectome-path PATH` | Whole-brain functional connectome (voxelwise HDF5 file or directory, from `lacuna fetch gsp1000`). When given, builds the stage-1 reference timeseries product. |
| `--struct-connectome-path PATH` | Structural connectome tractogram (`.tck`, from `lacuna fetch dtor985`). When given, builds the per-streamline endpoint-value product. |

### Parcellation selection

Required if the `--reference-maps` source is a `*.tsv` table.

| Option | Description |
|--------|-------------|
| `--parcellation NAME` \| `NIFTI LABELS SPACE [...]` | A single bundled atlas name (e.g. `schaefer2018parcels400networks17`), or three values `NIFTI LABELS SPACE` for a custom parcellation. |
| `--space SPACE` | Coordinate space of a directory reference-map source. Required when it cannot be detected from a shared `space-<X>` filename entity across every map in the directory. |

### Other options

| Option | Description |
|--------|-------------|
| `--normalize DOMAIN` | Normalization domain of the atlas (default: `common-support`). `common-support` z-scores each map over the intersection of all maps' nonzero supports (the domain the stage-1 correlation operates on); `own-support` z-scores each map over its own nonzero voxels; `none` leaves values as provided. Pass `none` for a ROI table whose values were already summarized from normalized maps — re-normalizing those over the parcellation footprint re-references every target. See [Validating the fingerprint analysis](../../explanation/04-fingerprint-validation.md#4-normalization-domain-and-why-common-support-is-the-default) for why `common-support` is the default. |
| `--overwrite` | Overwrite an existing atlas/products instead of skipping them. |
| `-v`, `--verbose` | Increase verbosity (`-v`=INFO, `-vv`=DEBUG). |

### Examples

```bash
# Add products to an atlas fetched with `lacuna fetch ntatlas`
lacuna prepare ntf --ntatlas-dir /data/ntatlas_nt/ \
    --func-connectome-path ~/.cache/lacuna/gsp1000/ \
    --struct-connectome-path ~/.cache/lacuna/dtor985/dtor985.tck

# Build the bundled atlas AND its products in one call
lacuna prepare ntf \
    --reference-maps nt \
    --func-connectome-path ~/.cache/lacuna/gsp1000/ \
    --struct-connectome-path ~/.cache/lacuna/dtor985/dtor985.tck \
    --ntatlas-dir /data/ntatlas_nt/

# A custom ROI-table atlas goes into its own directory
lacuna prepare ntf \
    --reference-maps expression.tsv \
    --parcellation schaefer2018parcels400networks17 \
    --ntatlas-dir /data/ntatlas_expression/
```

### Output

```
/data/ntatlas_nt/
├── provenance.json           # schema version, domain, space, targets, normalize (+ its
│                             #   per-target mean/SD), source
├── <target>.nii.gz           # one normalized NIfTI per target
├── functional_timeseries.h5  # stage-1 reference timeseries product (if --func-connectome-path given)
├── structural_endpoints.h5   # per-streamline endpoint-value product (if --struct-connectome-path given)
├── target-<target>_lens-functional_networkmap.nii.gz  # per target, with --func-connectome-path
└── target-<target>_lens-structural_networkmap.nii.gz  # per target, with --struct-connectome-path + MRtrix3
```

The **network maps** are prepare-only, interpretive volumes — `lacuna run ntf` never
reads them. The functional one is each voxel's temporal correlation with the target's
stage-1 reference timeseries, averaged across connectome subjects, on the connectome
grid. The structural one is a weighted track-density map (`tckmap -tck_weights_in`)
using the target's per-streamline endpoint-product weights, on the atlas's grid; it
requires MRtrix3 and is skipped with a warning when MRtrix3 is not installed.

**Measured cost** (bundled 22-target `nt` set; full GSP1000, 1000 subjects / 96 GB;
full dTOR985, 11.8M streamlines / 12.5 GB): atlas build ~2 s; functional product +
network maps ~23 min; structural product + network maps ~23 min (`tckmap` re-reads
the tractogram once per target); **~47 min total, ~11.3 GB peak RAM**. This runs once
per reference set × connectome/tractogram — never per subject.

The structural product stores the **raw** (pre-normalization) reference value at *each* of a
streamline's two endpoints, together with the atlas's per-target normalization parameters, so
the endpoint combination rule is a run-time choice rather than something baked in at prepare
time (multiplying two z-scores, for instance, would rank a streamline between two
receptor-poor regions like one between two rich regions). It is therefore about twice the
size of a product storing one combined number per streamline.

`lacuna run ntf` consumes the atlas directory via `--ntatlas-dir` (one atlas per
directory, see [`lacuna run ntf`](05-run.md)).

## See also

- [`lacuna run afnm`](05-run.md#lacuna-run-afnm-accelerated-functional-network-mapping) — consumes the matrix via `--matrix-path`
- [`lacuna run ntf`](05-run.md#lacuna-run-ntf-neurotransmitter-fingerprinting) — consumes the atlas via `--ntatlas-dir`
- [Validating the fingerprint analysis](../../explanation/04-fingerprint-validation.md) — the experiments behind the `ntf` defaults
