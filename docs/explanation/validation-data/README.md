# Fingerprint validation experiments — raw results

These are the unedited `RESULTS.md` files from six validation experiments run against
real data (23-lesion cohort, 100-subject GSP1000 connectome subsample, dTOR-985 10%
tractogram, the bundled 22-map NT reference set) on branch `013-fingerprint`. They are
kept here verbatim as the audit trail — not linked from the site nav — for the curated
explanation at [Validating the fingerprint analysis](../04-fingerprint-validation.md),
which extracts and cites the numbers these files contain.

One exception to the shared setup: `stage2-estimator-headtohead.md` uses the **full
1000-subject** GSP1000 connectome and a single real lesion (tutorial `sub-01`) rather
than the 100-subject subsample and 23-lesion cohort the other five share.

| file | experiment |
|---|---|
| `nt-collinearity.md` | Collinearity of the bundled 22-map NT set; joint vs. marginal regression under simulated signal. |
| `roi-vs-voxel-v1.md` | **Superseded — see `roi-vs-voxel-v2.md`.** First ROI-vs-voxel ingestion comparison. Its headline conclusions (granularity curve, per-target bias catalogue, "coverage beats granularity") were later found to be dominated by a re-referencing artifact, not by resolution loss. Kept for the record, not as current guidance. |
| `roi-vs-voxel-v2.md` | The correction: isolates re-referencing from resolution loss, identifies the normalization-domain bug, and establishes `common-support` normalization + voxel-count weighting as the fix. |
| `roi-native-vs-voxel.md` | Follow-up under the corrected normalization: ROI-native (no painting) vs voxel-native fingerprints, per lens, with and without footprint weighting. |
| `stage2-estimator-headtohead.md` | Joint (`013-fingerprint`) vs marginal (`010-nt-mapping`) stage-2 estimator on identical real inputs, full 1000-subject connectome; first measurement of the **stage-2 temporal** design's condition number and VIF; planted-signal ground truth on real stage-1 timeseries (§3 only is synthetic). |
| `lens-comparison.md` | Cross-lens comparison (focal/structural/functional) at fixed voxel-native ingestion: agreement, shared vs. unique variance, and the magnitude anti-correlation. |
| `correlation_matrix.tsv` | The full 22×22 target-by-target Pearson correlation matrix of the bundled NT set over the stage-1 mask — the raw table behind `nt-collinearity.md`'s worst-pair list. |

Do not read `roi-vs-voxel-v1.md` in isolation and re-derive its per-target bias table or
its "coverage beats granularity" recommendation — both are superseded by
`roi-vs-voxel-v2.md`.
