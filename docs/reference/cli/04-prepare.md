# Prepare command

The `lacuna prepare` command precomputes the non-subject-specific data product a
given analysis consumes. Targets are named after the analysis they prepare for
(mirroring `lacuna run`). There are two targets:

| Target | Produces | Consumed by |
|--------|----------|-------------|
| `afnm` | A parcel-level N×N connectivity matrix | `--matrix-path` in [`lacuna run afnm`](05-run.md#lacuna-run-afnm-accelerated-functional-network-mapping) |
| `ntp` | A normalized neurotransmitter atlas and its per-lens products | `--ntatlas-dir` in [`lacuna run ntp`](05-run.md#lacuna-run-ntp-neurotransmitter-profiling) |

## Synopsis

```
lacuna prepare afnm --connectome-path <PATH> \
                    (--parcel-atlases <ATLAS> [...] | --custom-parcellation ...) \
                    --output <DIR> [options]

lacuna prepare ntp --ntatlas-dir <DIR> [options]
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

## `lacuna prepare ntp`

Precomputes the per-lens products
[`lacuna run ntp`](05-run.md#lacuna-run-ntp-neurotransmitter-profiling) consumes,
into a neurotransmitter atlas: a structural per-streamline endpoint-value product
(`--struct-connectome-path`) and a functional stage-1 reference-timeseries product
(`--func-connectome-path`). The atlas from [`lacuna fetch ntatlas`](03-fetch.md)
already carries the functional products, so it only needs the structural one, built
from the tractogram you will run with. The products are built for every source present under
`--ntatlas-dir` (`pet/`, `mrna/`) unless `--source` names one; a custom set saved flat
is prepared in place. `lacuna run ntp` consumes the same directory via the same flag.

This command only works with neurotransmitter atlas data: it has no atlas-building
mode, and an atlas whose recorded domain is not `neurotransmitter` is refused (by
`run ntp` too). The reference-map machinery underneath is domain-agnostic — e.g.
transcriptomic ROI tables are supported at the library level — and other domains
will surface as their own analysis targets, not through `ntp`.

### Required arguments

| Argument | Description |
|----------|-------------|
| `--ntatlas-dir DIR` | A prepared atlas directory (from `lacuna fetch ntatlas`). Each source's products and network maps are written into that source's directory, next to its `provenance.json` and target maps. |

### Optional inputs

At least one is required — with neither, there is nothing to prepare.

| Option | Description |
|--------|-------------|
| `--func-connectome-path PATH` | Whole-brain functional connectome (voxelwise HDF5 file or directory, from `lacuna fetch gsp1000`). When given, builds the stage-1 reference timeseries product. |
| `--struct-connectome-path PATH` | Structural connectome tractogram (`.tck`, from `lacuna fetch dtor985`). When given, builds the per-streamline endpoint-value product. |

### Other options

| Option | Description |
|--------|-------------|
| `--source {pet,mrna,both}` | Prepare one source only (default: every source present). |
| `--overwrite` | Overwrite existing products instead of skipping them. |
| `-v`, `--verbose` | Increase verbosity (`-v`=INFO, `-vv`=DEBUG). |

### Examples

```bash
lacuna fetch ntatlas --output-dir /data/ntatlas/

# the fetched atlas has the functional products; add the structural one
lacuna prepare ntp --ntatlas-dir /data/ntatlas/ \
    --struct-connectome-path ~/.cache/lacuna/connectomes/dtor985_10pct/dtor985_10pct.tck
```

### Output

```
/data/ntatlas/
├── pet/                          # one directory per source (pet, mrna), each laid out as:
│   ├── provenance.json           # schema version, domain, space, targets, normalize (+ its
│   │                             #   per-target mean/SD), source
│   ├── <target>.nii.gz           # one normalized NIfTI per target
│   ├── functional_timeseries.h5  # stage-1 reference timeseries product (if --func-connectome-path given)
│   ├── structural_endpoints.h5   # per-streamline endpoint-value product (if --struct-connectome-path given)
│   ├── target-<target>_lens-functional_networkmap.nii.gz  # per target, with --func-connectome-path
│   ├── target-<target>_lens-structural_networkmap.nii.gz  # per target, with --struct-connectome-path + MRtrix3
│   └── report.html               # atlas report (see below)
└── mrna/
```

Every invocation ends with a self-contained **atlas report** (`report.html`): one row
per target showing the NT map, the functional network map, and the structural network
map side by side, grouped by NT system (targets alphabetical within each system);
panels whose product is not built yet show a placeholder with the command that would
build them. Open it with `lacuna view <ntatlas-dir>/pet` or straight from disk.

`lacuna prepare ntp` is **idempotent**: each product, and the report, is skipped with
a note when it already exists (pass `--overwrite` to rebuild) — re-running a fully
prepared atlas computes nothing.

The **network maps** are prepare-only, interpretive volumes — `lacuna run ntp` never
reads them. The functional one is each voxel's temporal correlation with the target's
stage-1 reference timeseries, averaged across connectome subjects, on the connectome
grid. The structural one is a weighted track-density map (`tckmap -tck_weights_in`)
using the target's per-streamline endpoint-product weights, on the atlas's grid; it
requires MRtrix3 and is skipped with a warning when MRtrix3 is not installed.

**Measured cost** (bundled 22-target `nt` set; full GSP1000, 1000 subjects / 96 GB;
full dTOR985, 11.8M streamlines / 12.5 GB): atlas build ~2 s; functional product +
network maps ~23 min; structural product + network maps ~23 min (`tckmap` re-reads
the tractogram once per target); **~47 min total, ~11.3 GB peak RAM**. This runs once
per atlas × connectome/tractogram — never per subject.

The structural product stores the **raw** (pre-normalization) reference value at *each* of a
streamline's two endpoints, together with the atlas's per-target normalization parameters, so
the endpoint combination rule is a run-time choice rather than something baked in at prepare
time (multiplying two z-scores, for instance, would rank a streamline between two
receptor-poor regions like one between two rich regions). It is therefore about twice the
size of a product storing one combined number per streamline.

`lacuna run ntp` consumes the atlas directory via `--ntatlas-dir` and picks a source
with `--source` (see [`lacuna run ntp`](05-run.md)).

## See also

- [`lacuna run afnm`](05-run.md#lacuna-run-afnm-accelerated-functional-network-mapping) — consumes the matrix via `--matrix-path`
- [`lacuna run ntp`](05-run.md#lacuna-run-ntp-neurotransmitter-profiling) — consumes the atlas via `--ntatlas-dir`
- [Validating the profile analysis](../../explanation/04-profiling-validation.md) — the experiments behind the `ntp` defaults
