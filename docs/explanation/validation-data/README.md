# Fingerprint validation experiments — raw results

These are the unedited results files from six validation experiments run against
real data (a 23-lesion cohort and a 100-lesion synthetic set, the GSP1000 functional
connectome, the dTOR-985 10% tractogram, the bundled 22-map NT reference set, and the
NiSpace AHBA mRNA set) on branch `013-fingerprint`. They are
kept here verbatim as the audit trail — not linked from the site nav — for the curated
explanation at [Validating the fingerprint analysis](../04-fingerprint-validation.md),
which extracts and cites the numbers these files contain.

| file | experiment |
|---|---|
| `nt-collinearity.md` | Collinearity of the bundled 22-map NT set; joint vs. marginal regression under simulated signal. |
| `roi-vs-voxel-v1.md` | **Superseded — see `roi-vs-voxel-v2.md`.** First ROI-vs-voxel ingestion comparison. Its headline conclusions (granularity curve, per-target bias catalogue, "coverage beats granularity") were later found to be dominated by a re-referencing artifact, not by resolution loss. Kept for the record, not as current guidance. |
| `roi-vs-voxel-v2.md` | The correction: isolates re-referencing from resolution loss, identifies the normalization-domain bug, and establishes `common-support` normalization + voxel-count weighting as the fix. |
| `roi-native-vs-voxel.md` | Follow-up under the corrected normalization: ROI-native (no painting) vs voxel-native fingerprints, per lens, with and without footprint weighting. |
| `lens-comparison.md` | Cross-lens comparison (focal/structural/functional) at fixed voxel-native ingestion: agreement, shared vs. unique variance, and the magnitude anti-correlation. |
| `pet-vs-mrna-fingerprints.md` | Cross-modality validation: do `ntf` (PET tracer) and `tf` (AHBA mRNA) fingerprints of the same lesion agree? 100 synthetic GM spheres, matched-vs-permuted-pairings test, plus the map-level ceiling that explains where the agreement comes from and which targets fail. |
| `correlation_matrix.tsv` | The full 22×22 target-by-target Pearson correlation matrix of the bundled NT set over the stage-1 mask — the raw table behind `nt-collinearity.md`'s worst-pair list. |

Do not read `roi-vs-voxel-v1.md` in isolation and re-derive its per-target bias table or
its "coverage beats granularity" recommendation — both are superseded by
`roi-vs-voxel-v2.md`.
