# Changelog

All notable changes to Lacuna are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While Lacuna is in alpha, minor releases may include breaking changes.

## [Unreleased]

### Added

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
