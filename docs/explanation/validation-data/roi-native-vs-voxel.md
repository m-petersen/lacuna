# ROI-native (no painting anywhere) vs voxel-native fingerprints

**Question.** If a user's reference data exists only as a `parcels x targets` table -- and
we never reconstruct a voxel reference map at all, but instead bring the *lesion*, the
*streamlines* and the *BOLD* to the parcel level -- how close is the resulting fingerprint
to the voxel-native one?

Run 2026-08-15 on branch `013-fingerprint` at commit `1429074`. **Nothing in the repo was
modified or committed.** Artefacts in `/tmp/roi_native_vs_voxel/`. The v1
(`/tmp/roi_vs_voxel/`) and v2 (`/tmp/roi_vs_voxel_v2/`) caches were reused bit-for-bit:
the same 23 lesions, the same 100-subject connectome subsample, the same 1,182,000-streamline
tractogram, the same three parcellations, the same 22 NT targets.

---

## 1. Setup

### 1.1 Reference truth

**VOXEL** = the voxel-native arm under **common-support** normalization -- the new default in
`lacuna.reference.normalization` (`DEFAULT_NORMALIZE = "common-support"`, landed in `d15d148`).
This is v2's `voxcz` set: each of the 22 PET maps z-scored using the mean/SD of the
intersection of all 22 nonzero supports (96,961 voxels at 2 mm).

### 1.2 The parcel table

`R[p, t]` = mean of the **common-support-normalized** map `t` over parcel `p` intersected
with map `t`'s own support (`/tmp/roi_vs_voxel_v2/parc/<p>/roi_table_commonz.tsv`, built in
v2). Normalization is therefore held **exactly** fixed between the arms: the only difference
is voxel-level vs parcel-level computation. A table cell that is empty (parcel with no
overlap with that target's support) is treated as missing data, matching the painted route's
"zeros are background" convention. Empty cells: 1/8,800 (p400), 30/22,000 (p1000),
1/9,988 (p454ST).

Parcellations, nearest-neighbour resampled to the shared 2 mm grid:
`schaefer2018parcels400networks17` (**p400**), `schaefer2018parcels1000networks17`
(**p1000**), `schaefer2018tian2020parcels454networks17` (**p454ST**).

### 1.3 Arms

| arm | focal | structural | functional |
|---|---|---|---|
| **ROI-NATIVE-WEIGHTED** | `w_p` = lesion voxel count in parcel `p`; `fp_t = Σ w_p R[p,t] / Σ w_p` | endpoints of intersecting streamlines -> parcels; per-streamline value = mean of its two endpoint parcels' values; mean across streamlines | v2 **PARCEL-WEIGHTED**: stage-1 as WLS with `y` = parcel-mean BOLD, `X` = `R`, weights = parcel voxel counts |
| **ROI-NATIVE-UNWEIGHTED** | unweighted mean of `R[p,t]` over parcels containing >= 1 lesion voxel | unweighted mean of `R[p,t]` over the **distinct** parcels touched by any endpoint | v2 **PARCEL-UNWEIGHTED**: same stage-1, unweighted OLS |
| *WEIGHTED-ZEROFILL* (diagnostic, structural only) | - | as WEIGHTED, but endpoints landing outside every parcel contribute value 0 instead of being dropped -- this is exactly what the painted route does | - |
| *PAINTED* (reference point) | the ROI table painted onto the parcellation, then the ordinary voxel pipeline (v2 arm 3b, `cz<p>`) | same | same |

No voxel reference map is constructed in any WEIGHTED/UNWEIGHTED arm.

**Functional arms are reused unchanged from v2** and are legitimately "no painting": the
stage-1 fit runs on `(n_parcels x n_targets)` regressors against parcel-mean BOLD. They were
fit under own-support z, but the functional lens is provably invariant to a per-target
affine change; verified here numerically (§3).

`sub-02` (cerebellar) has zero overlap with every parcellation, so its focal fingerprint is
all-NaN in every ROI arm. Focal n = 22, structural/functional n = 23. Unchanged from v1/v2.

**Reproduction check.** The PAINTED columns below reproduce v2 §2.7's matched
arm-3b-vs-`voxcz` numbers exactly (focal 0.919 / 0.932 / 0.919; structural 0.916 / 0.922 /
0.914), so this run is on the same footing as the prior ones.

---

## 2. Per-lens results

Median Spearman across lesions against the VOXEL arm, and top-1 target agreement.

### 2.1 FOCAL (n = 22)

| parcellation | WEIGHTED rho | WEIGHTED top-1 | UNWEIGHTED rho | UNWEIGHTED top-1 | (painted rho / top-1) |
|---|---|---|---|---|---|
| p400   | **0.919** [0.735-0.949] | **68%** | 0.908 [0.668-0.943] | 55% | 0.919 / 68% |
| p1000  | **0.932** [0.782-0.969] | **68%** | 0.910 [0.760-0.941] | 55% | 0.932 / 68% |
| p454ST | **0.919** [0.747-0.949] | **68%** | 0.908 [0.695-0.943] | 55% | 0.919 / 68% |

### 2.2 STRUCTURAL (n = 23)

| parcellation | WEIGHTED rho | WEIGHTED top-1 | UNWEIGHTED rho | UNWEIGHTED top-1 | (painted rho / top-1) |
|---|---|---|---|---|---|
| p400   | **0.910** [0.884-0.938] | **74%** | 0.711 [0.538-0.851] | 57% | 0.916 / 74% |
| p1000  | **0.921** [0.887-0.931] | **70%** | 0.737 [0.565-0.874] | 57% | 0.922 / 70% |
| p454ST | **0.916** [0.863-0.936] | **74%** | 0.604 [0.496-0.724] | 39% | 0.914 / 74% |

### 2.3 FUNCTIONAL (n = 23)

| parcellation | WEIGHTED rho | WEIGHTED top-1 | UNWEIGHTED rho | UNWEIGHTED top-1 | (painted rho / top-1) |
|---|---|---|---|---|---|
| p400   | **0.689** [0.530-0.779] | 43% | 0.705 [0.553-0.772] | 43% | 0.689 / 43% |
| p1000  | **0.737** [0.573-0.803] | 43% | 0.689 [0.574-0.779] | 43% | 0.737 / 43% |
| p454ST | **0.828** [0.746-0.864] | 48% | 0.841 [0.744-0.863] | 48% | 0.828 / 48% |

Pearson and top-3 overlap in `agreement_summary.tsv`; per lesion in
`per_lesion_agreement.tsv`.

### 2.4 Identification (does an ROI fingerprint match its own lesion's voxel fingerprint?)

hit@1 against the whole cohort; chance ~ 4%.

| lens | p400 W / U | p1000 W / U | p454ST W / U |
|---|---|---|---|
| focal | **73%** / 64% | **82%** / 73% | **73%** / 64% |
| structural | **78%** / 22% | **83%** / 30% | **91%** / 22% |
| functional | **78%** / 74% | **78%** / 74% | **91%** / 87% |

### 2.5 Per-target bias

Shape bias = per-lesion, each 22-vector re-standardized before differencing, averaged over
lesions. `mu` = the target's mean voxel-arm z inside the cortical footprint.

| lens | arm (p1000) | mean abs shape bias | corr(shape bias, mu) |
|---|---|---|---|
| focal | WEIGHTED | 0.244 | +0.91 |
| focal | UNWEIGHTED | 0.259 | +0.91 |
| structural | WEIGHTED | 0.232 | +0.13 |
| structural | UNWEIGHTED | 0.341 | +0.60 |
| functional | WEIGHTED | 0.205 | -0.56 |
| functional | UNWEIGHTED | 0.196 | -0.57 |

With normalization held fixed the bias is small and its sign is the **opposite** of the v1
re-referencing signature (which was `corr = -0.97`). What remains is the blurring term:

- **focal**, WEIGHTED/p1000, most suppressed: `5HTT` -0.48, `5HT4` -0.39, `VAChT` -0.33,
  `D23` -0.32. Most inflated: `NMDA` +0.67, `GABAa5` +0.41, `KOR` +0.33, `M1` +0.30.
  This is exactly the reverse of the v1 list, confirming v2's conclusion that the v1
  per-target catalogue was a re-referencing artefact and must not be carried forward.
- **structural**, WEIGHTED/p1000: `A4B2` -0.62, `DAT` -0.41 vs `CB1` +0.53, `GABAa5` +0.47.
  Essentially uncorrelated with `mu` (+0.13) -- there is no systematic cortical/subcortical
  tilt left at all.
- **functional**: `M1` -0.50, `mGluR5` -0.41 vs `A4B2` +0.41, `NMDA` +0.37; `corr = -0.56`,
  unchanged from v2 (the functional loss has a different mechanism, see §4).

---

## 3. The equivalence verification

**Prediction:** ROI-NATIVE-WEIGHTED focal should be *identical* to painted focal, because
`score_focal` takes the mean of the painted map over the nonzero lesion voxels, and a painted
map is constant within a parcel -- so that mean *is* `Σ n_p R[p,t] / Σ n_p`.

**Result: it holds exactly.**

| lens | comparison | max abs diff |
|---|---|---|
| focal | ROI-NATIVE-WEIGHTED (float64 table) vs painted, p400 / p1000 / p454ST | 4.52e-08 / 5.65e-08 / 4.52e-08 |
| focal | ROI-NATIVE-WEIGHTED (**float32** table) vs painted, all three | **0.00e+00** |
| structural | WEIGHTED-ZEROFILL vs painted, as stored | 6.81e-05 / 7.72e-05 / 8.79e-05 |
| structural | WEIGHTED-ZEROFILL vs painted, painted mean **recomputed in float64** | 2.29e-08 / 1.36e-08 / 2.29e-08 |
| functional | PARCEL-WEIGHTED vs painted (own-support z) | 1.99e-15 / 1.89e-15 / 2.66e-15 |
| functional | painted common-z vs painted own-z (z-domain invariance) | 1.33e-15 / 5.55e-16 / 2.00e-15 |
| functional | VOXEL common-z vs VOXEL own-z | 6.66e-16 |

The focal residual is **entirely** float32 map storage: rounding the parcel table to float32 --
the precision `build_set_from_roi_table` writes the painted NIfTIs at -- makes the two arms
bit-identical (`0.00e+00`, all three parcellations). Confirmed as predicted; nothing to
investigate.

The structural residual has a **second, smaller** source worth flagging:
`Fingerprint._structural_result` does `prod.endpoint_values[ids].mean(axis=0)` on a
**float32** array. Recomputing that same mean in float64 from the same stored rows drops the
disagreement from 6.8e-05 to 2.3e-08, and the as-stored residual grows with streamline count
(`corr(diff, sqrt(n)) = 0.55-0.65`). At 43k intersecting streamlines the accumulated float32
error reaches ~1e-4 in fingerprint units -- harmless for ranking, but a free fix
(`.mean(axis=0, dtype=np.float64)`).

The last three rows justify reusing v2's functional parcel arms under common-support
normalization: the functional lens is invariant to the z-domain to 1e-15, so the
PARCEL-WEIGHTED / PARCEL-UNWEIGHTED numbers are the same whichever domain the table came from.

### 3.1 One genuine ROI-native/painted divergence: out-of-parcellation endpoints

A median lesion's intersecting streamlines put **25% of their endpoints outside the
parcellation entirely** (`structural_parcel_coverage.tsv`). The painted route scores those
endpoints as **0**, which under common-support z-scoring is not "missing" but "exactly the
common-support mean". True ROI-native has no value there and drops them. This is a real
difference in raw units (max abs diff **0.83** in fingerprint units), yet it barely moves the
metrics: 0.910 vs 0.916 (p400), 0.921 vs 0.922 (p1000), 0.916 vs 0.914 (p454ST).

Reason: the fraction of dropped endpoints is (nearly) the same for every target, so
zero-filling shrinks the whole 22-vector toward zero by a common factor -- a
rank-preserving transformation. So the choice is safe, but it is a choice, and the ROI-native
(drop) convention is the defensible one.

---

## 4. Weighted vs unweighted, head to head

| lens | parcellation | rho(W, U) | max abs diff | delta rho (U-W) | delta top-1 (U-W) | delta hit@1 (U-W) |
|---|---|---|---|---|---|---|
| focal | p400 | 0.982 | 0.67 | -0.011 | **-13.6 pp** | -9.1 pp |
| focal | p1000 | 0.975 | 0.56 | -0.022 | **-13.6 pp** | -9.1 pp |
| focal | p454ST | 0.982 | 1.28 | -0.011 | **-13.6 pp** | -9.1 pp |
| structural | p400 | 0.829 | 1.19 | **-0.199** | -17.4 pp | **-56.5 pp** |
| structural | p1000 | 0.875 | 1.29 | **-0.184** | -13.0 pp | **-52.2 pp** |
| structural | p454ST | 0.700 | 1.18 | **-0.313** | **-34.8 pp** | **-69.6 pp** |
| functional | p400 | 0.974 | 0.34 | +0.016 | 0 pp | -4.3 pp |
| functional | p1000 | 0.966 | 0.35 | -0.047 | 0 pp | -4.3 pp |
| functional | p454ST | 0.919 | 0.50 | +0.012 | 0 pp | -4.3 pp |

**Weighting matters, and it matters very differently per lens.**

- **functional**: does not matter (v2's conclusion, unchanged). Weighted is still the right
  choice because it *is* voxel-space OLS exactly.
- **focal**: costs ~0.02 Spearman but a consistent **-14 pp of top-1** and -9 pp of
  identification. Small lesions in this cohort touch 3-40 parcels, mostly with very uneven
  voxel counts, so ignoring the counts lets a parcel clipped by one lesion voxel count as
  much as the parcel the lesion sits in.
- **structural**: **catastrophic.** Median Spearman drops 0.60-0.74 (from 0.91-0.92) and
  identification collapses from 78-91% to **22-30%** -- barely above the point where the
  fingerprint stops being lesion-specific at all. The mechanism is visible in
  `structural_parcel_coverage.tsv`: a median lesion's streamlines touch **107 / 400**,
  **167 / 1000**, **113 / 454** distinct parcels. Taking the unweighted mean over that many
  parcels throws away the *distribution* of endpoints, which is the entire signal, and
  returns something close to the atlas-wide mean for every lesion. Note this is worst at
  **p454ST** (rho 0.604, hit@1 22%): adding subcortex adds parcels that a few endpoints
  touch and that then carry the same weight as heavily-hit cortical ones.

---

## 5. Verdict

### (1) How well does a no-painting ROI-native fingerprint reproduce the voxel-native one?

With normalization held fixed and voxel-count/streamline-count weighting:

| lens | best rho vs voxel | top-1 | identification | plain reading |
|---|---|---|---|---|
| **focal** | **0.93** (p1000) | 68% | 82% | Very good. Profile shape essentially preserved; the single strongest target is right 2 times in 3. |
| **structural** | **0.92** (p1000) | 70-74% | 78-91% | Equally good, and remarkably insensitive to granularity (0.910-0.921 across all three atlases). |
| **functional** | **0.83** (p454ST), 0.74 (p1000) | 43-48% | 78-91% | The **weakest** lens, and the only one where ROI-native is materially lossy. |

The focal and structural lenses lose only **0.07-0.08 Spearman** to going fully ROI-native.
The functional lens loses **0.17-0.31**, and its top-1 accuracy is roughly half the other
two lenses'. That ordering is the exact **reverse** of v1's headline (structural worst,
functional middling), because v1's ordering was driven by the re-referencing bug that v2
identified and that the new `normalization` default fixes.

**Why the functional lens is now the worst.** It is the only lens whose loss is *not*
re-referencing (v2 measured that share at exactly 0%), so it never benefited from the fix.
Its loss is genuine resolution loss inside stage-1: parcel-averaging the 22 regressors
removes the voxel-level detail that made them separable, and the joint 22-target fit
partitions variance competitively -- so collapsing the design's rank redistributes betas
across targets in a way a plain mean (focal, structural) never does.

### (2) Does weighting matter?

**Yes -- and much more than the painted-vs-ROI-native question does.**

- **structural: use streamline/endpoint counts, always.** Unweighted costs 0.18-0.31
  Spearman and drops identification from ~85% to ~25%. This is the single largest effect
  in the run.
- **focal: use voxel counts.** Cheap insurance: +14 pp top-1, +9 pp identification.
- **functional: irrelevant to the answer, but use voxel-count weights anyway** -- weighted
  parcel WLS *is* voxel-space OLS to machine epsilon (v2 §2.5), so it needs no separate
  justification and the unweighted variant is a different estimator with no upside.

### (3) Is ROI-native materially different from the painted route we already measured?

**No -- it is the same computation, and now proved so.** For the focal lens,
ROI-NATIVE-WEIGHTED and painted are **bit-identical** once the table is stored at the
painted maps' float32 precision (max abs diff 0.00e+00). For the structural lens they agree
to 2.3e-08 once the only substantive convention (out-of-parcellation endpoints: drop vs
zero-fill) is matched, and even *unmatched* the metrics differ by <= 0.006 Spearman. For the
functional lens, parcel WLS ≡ painted voxel OLS at 2e-15.

So there is no accuracy argument for painting. Painting is a compatibility mechanism, not an
information-preserving step, and skipping it costs nothing. **Practically: the ROI-native
route is strictly preferable** -- it is the same answer, it avoids materialising 22 full
voxel volumes, and it removes the `score_focal`-excludes-zeros / painted-background-is-zero
coupling that makes the zero-fill convention implicit rather than chosen.

The one thing skipping painting does *not* fix: `sub-02` (cerebellar, 0 voxels in every
parcellation) still yields 22 NaNs from the focal lens. Coverage failure is a property of
the parcellation, not of the ingestion route.

### (4) Practical guidance: reference data that is inherently regional (e.g. transcriptomics)

If your maps only ever exist as a `regions x targets` table -- AHBA/Allen transcriptomics,
cell-type deconvolutions, any published regional summary -- here is what to expect,
**provided the table's values were normalized over a domain consistent with everything else
in the analysis** (see caveat below):

| lens | expected agreement with voxel-native | usable for | not usable for |
|---|---|---|---|
| **focal** | rho ~ 0.92-0.93, top-1 ~ 68% | ranking the profile; comparing lesions; "which systems dominate" | naming the single strongest target with confidence |
| **structural** | rho ~ 0.91-0.92, top-1 ~ 70-74% | same, and it is *insensitive to atlas granularity* | same |
| **functional** | rho ~ 0.74 (cortex-only) to 0.83 (cortex+subcortex), top-1 ~ 43-48% | profile-level comparison only | any per-target claim |

Concrete rules:

1. **Weight by the lesion's actual footprint in each parcel** (voxel counts for focal,
   endpoint counts for structural). Never take a plain mean over touched parcels -- for the
   structural lens that alone destroys most of the signal.
2. **Granularity barely matters** for focal and structural once weighting is right
   (0.910 -> 0.921 going 400 -> 1000 parcels, structural; 0.919 -> 0.932, focal). Do not
   chase a finer atlas; it is not the binding constraint.
3. **Coverage does matter, but only for the functional lens** (0.737 at 1000 cortex-only
   parcels vs 0.828 at 454 cortex+subcortex), because stage-1 actually regresses over the
   subcortical voxels. For focal and structural, p400, p1000 and p454ST are within 0.02 of
   each other. This confirms v2's correction of v1's "coverage beats granularity" claim and
   sharpens it: coverage beats granularity **only in the functional lens**.
4. **The functional lens is where a regional-only reference costs you.** If the scientific
   claim rests on the functional lens naming a target, a regional table is not adequate
   evidence -- expect the top target to be wrong more than half the time.
5. **Normalize the table over a domain you control, and record it.** Everything above holds
   because the parcel table was derived from maps already normalized over the set's common
   support. A regional table that arrives pre-normalized over its own atlas footprint
   re-introduces exactly the re-referencing error v2 quantified (rho 0.77/0.57, top-1
   ~35%). This is the `normalize="none"` case that `lacuna.reference.normalization` documents,
   and it is the user's job to know which one they have. Comparing two sets normalized over
   different domains in one run should hard-fail.
6. Expect the residual bias to be a **blurring** bias, not a coverage bias: spatially
   high-frequency targets (`NMDA`, `5HT4`, `A4B2`) are the ones a piecewise-constant table
   represents worst, and their fingerprint values move most.

---

## 6. Artefacts

| file | contents |
|---|---|
| `roi_native.py` | builds the ROI-native focal and structural arms (weighted / unweighted / zero-fill) |
| `analyze.py` | all agreement, bias, identification and head-to-head metrics |
| `precision_check.py` | the weighted ≡ painted verification and the parcel-coverage diagnostics |
| `focal_roinative_raw.json`, `structural_roinative_raw.json` | raw 22-value fingerprints per lesion per arm |
| `agreement_summary.tsv`, `per_lesion_agreement.tsv` | Spearman / Pearson / top-1 / top-3 |
| `identification.tsv`, `weighted_vs_unweighted.tsv` | identification and the W-vs-U head-to-head |
| `per_target_bias.tsv`, `bias_correlation.tsv` | raw and shape-centred per-target bias |
| `equivalence.json`, `precision_check.json` | the numerical equivalence results |
| `structural_parcel_coverage.tsv` | streamlines, distinct parcels touched, endpoints outside the atlas, per lesion |
| `streamline_counts.json` | intersecting streamlines per lesion |

Reused unchanged: `/tmp/roi_vs_voxel/` (lesions, parcellations, connectome subsample,
tractogram) and `/tmp/roi_vs_voxel_v2/` (`voxcz` set, `roi_table_commonz.tsv`, the painted
`cz<p>` arms, the functional parcel-space arms, `stage1_v2.npz`).
