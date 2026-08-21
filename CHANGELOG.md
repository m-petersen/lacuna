# Changelog

All notable changes to Lacuna are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While Lacuna is in alpha, minor releases may include breaking changes.

## [Unreleased]

### Added

- **`lacuna fetch mrna`**: transcriptomic reference data. Downloads the
  AHBA gene-expression tables curated by NiSpace, pinned to one upstream
  commit and SHA-256 verified, and paints a gene-set collection into a
  whole-brain reference set that the fingerprint lenses can score against.
  Cortex and subcortex come from two NiSpace parcellations combined into
  one 432-parcel space (Schaefer 400 / 7 networks plus Tian S2), painted
  with NiSpace's own parcellation images so the table columns and the
  parcel labels agree by construction. Where the two atlases both claim a
  voxel — 1,076 of them — subcortex takes precedence, and the count is
  logged.

  Targets are gene SETS, not individual genes: `--collection` takes any
  NiSpace collection (cell types, SynGO, cortical layers, chromosomes,
  GO terms, and the weighted variants), and the target axis is capped at
  300 sets, since a fingerprint is something read off a radar rather than
  an enrichment analysis.

  Each set is painted TWICE, because the lenses need different things. The
  *pattern* — each gene z-scored across parcels, then averaged — is read by
  the focal and functional lenses; per-gene standardization is what stops a
  set's profile being dominated by whichever of its genes happen to vary
  most, since per-gene SD spans a 16-fold range in the AHBA data. The
  *density* — the mean of the raw values, non-negative — is read by the
  structural lens, which multiplies the values at a streamline's two
  endpoints and would otherwise score a streamline joining two
  target-poor regions like one joining two rich regions. Neither profile
  can be derived from the other, so a reference set now carries both.

  Parcels with no AHBA donor coverage stay unpainted rather than being
  given a fabricated value, and score as absent rather than as zero.

- **Your own gene sets**: `lacuna fetch mrna --collection-file` accepts a
  NiSpace-format JSON collection, a weighted `set,map,weight` table, or —
  simplest — a plain list with one gene symbol per line and `#` comments,
  which becomes a single set named after the file. Genes absent from the
  expression table are reported by name at warning level, since NiSpace
  keeps only genes passing a donor-to-donor stability filter and a
  hand-written list can lose many of them silently.

- **Bundled `nt-genes` collection**: lacuna's 22 neurotransmitter PET
  targets mapped onto their genes, so a neurotransmitter fingerprint and a
  transcriptomic one share one axis set and overlay on a single radar. Six
  targets (5HT1b, 5HT6, 5HTT, DAT, VAChT, NET) have no gene in the AHBA
  table, having failed the stability filter — the known weakness for
  monoamine transporters. They remain as axes and score NaN, so the two
  fingerprints stay comparable.

- **`lacuna statistics`**: group-level permutation statistics on lacuna
  outputs via MRtrix3 — `mrclusterstats` for voxel maps (FNM/SNM),
  `vectorstats` for parcel data (FD/AFNM) — with feature discovery
  (`lacuna statistics <dir>`), design-TSV-driven subject selection,
  MRtrix-ready scaffold directories (`--prepare-only`), and parcel
  results annotated with region names. Features are addressed by the
  *measure* being tested (`tmap`, `damagepct`, the ntf lens), with the
  atlas it lives on as a qualifier flag (`--atlas`), needed only when
  one measure exists on several atlases. Fingerprints have no such
  qualifier: one ntf run covers one reference-map set.
- **`lacuna run ntf --normalize-targets`**: normalize each subject's
  fingerprint across its targets before writing it — `demean` subtracts
  that subject's mean over targets, `zscore` also divides by their
  standard deviation. Both drop the overall magnitude of the
  fingerprint, which mostly tracks lesion size, leaving its shape: which
  targets stand out relative to the subject's own profile. Applies to
  every lens, moves the `value`/`mean`/`share`/`sumpos` columns together
  while leaving `t`/`sd`/`se` and the counts in their own units, and is
  recorded in the sidecar and provenance. Default `none`.
- **`lacuna report`**: HTML reports from lacuna outputs — per-subject
  pages, a cohort index, and group pages for statistics runs; static
  figures via nilearn (slice mosaics, matrix heatmaps) and HTML region
  tables, interactive volume and streamline viewing via embedded
  niivue; `--bundle` produces single-file shareable reports. No extra
  install required — reports work out of the box.
- **`lacuna run ntf` (fingerprinting)**: relate lesions to named reference-map
  sets (bundled neurotransmitter PET collection, custom NIfTI directories, or
  ROI tables painted onto a parcellation) through three lenses — focal
  overlap, structural streamline endpoints, and functional temporal
  regression against the normative connectome — with `lacuna prepare ntf`
  precomputing the per-lens products and full statistics/report/collect/check
  integration. Cohort runs read the connectome and the tractogram once for
  the whole batch rather than once per lesion.

- **`lacuna run tf` (transcriptomic fingerprinting)**: the same three-lens
  fingerprinting as `ntf`, scored against gene-set expression instead of PET
  maps — `--mrna-dir` points at a directory `lacuna fetch mrna` produced, the
  way `--ntatlas-dir` points at a neurotransmitter atlas. `lacuna prepare tf`
  precomputes the same per-lens products. Its outputs are ordinary fingerprint
  files, so `lacuna statistics`, `lacuna collect` and `lacuna report` pick them
  up with no new tooling — the same feature discovery and the same vectorstats
  scaffolds that already served `ntf` now hand a gene set's name to every row
  of a group-statistics result. Radar axes are ordered alphabetically, since
  gene sets carry no grouping analogous to `ntf`'s neurotransmitter systems,
  which keep their system-ordered axes and colouring.

### Fixed

- **ROI painting no longer rejects a region with no data.** A region whose
  value was missing was treated as malformed input and refused, which
  contradicted the documented behaviour that unpainted regions are exactly
  zero. Missing regions are now left as background — which the scoring
  layer already excludes — while genuinely non-numeric values still raise,
  and now name the offending region.

- **Bundled dataset metadata is included in built wheels.** The
  neurotransmitter collection's `collection.json` matched neither the
  package-data globs nor `MANIFEST.in`, so `lacuna fetch ntatlas` failed on
  any install that was not an editable checkout.

- **Report figure filenames are now namespaced per pipeline.** A report
  covering both `ntf` and `tf` results for the same subject used to have one
  pipeline's radar/facet images overwrite the other's, since both wrote to
  the same filename. Images are now named after the pipeline that produced
  them, so a report with both survives intact.


## [0.1.0] - 2026-06-12

First public alpha release.

### Added

- **Analyses**: focal damage, functional lesion network mapping (original and accelerated) structural  lesion network mapping.
- **Command-line interface**: `tutorial`,
  `bidsify`, `fetch`, `run`, `check`, `collect`, `prepare`, and `info`.
- **Python API**: `SubjectData`, `Pipeline`, `analyze`, and `batch_process`.
- **Normative connectome fetching** for GSP1000 (functional), dTOR985 and
  HCP1065 (structural) from DOI-backed public sources.
- **Automatic spatial alignment** between supported MNI spaces via nonlinear warps downloaded on first use.
- **Bundled atlases** Schaefer / Tian variants.
- **Batch processing** across cohorts with sequential and vectorized
  strategies.
- **Provenance tracking** and asset envelopes for reproducible outputs.
- **Docker image** bundling MRtrix3 for reproducible runs.

[Unreleased]: https://github.com/m-petersen/lacuna/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/m-petersen/lacuna/releases/tag/v0.1.0
