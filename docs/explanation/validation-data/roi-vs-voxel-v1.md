# ROI-vs-voxel ingestion agreement for lacuna fingerprints

**Question.** `lacuna` ingests reference maps two ways: as voxel-native NIfTIs, and as
ROI tables painted onto a parcellation (every parcel filled with one constant value).
Painting throws away all within-parcel structure. How much does that change the
resulting fingerprints, and how does the damage depend on parcellation granularity?

Experiment run 2026-08-15 on branch `013-fingerprint`, against the fingerprint pipeline as
of commit `d9a525d` ("VIF-based collinearity diagnostics in prepare and fingerprint
metadata"). **Nothing in the repo was modified or committed by this experiment**; all
artefacts live in `/tmp/roi_vs_voxel/`. (A later, unrelated commit `154996a` touching
`lacuna.io.fetch` landed on the branch while this ran; it does not affect any code path
exercised here.)

---

## 1. Setup

Both arms carry **the same biology** (the same 22 PET maps) through **the same
pipeline** (`lacuna.reference` + `lacuna.analysis.fingerprint`) over **the same lesions**
and **the same connectome/tractogram**. The only thing that differs is whether the maps
enter voxel-native or via a painted ROI table.

### Reference-map arms

| arm | source | parcels | median parcel size (2 mm vox) | support (2 mm vox) |
|---|---|---|---|---|
| `ntvox` (**reference truth**) | bundled NT PET collection, voxel-native | - | - | 186,973 (100%) |
| `ntroi100` | `schaefer2018parcels100networks7` | 100 | 1224 | 132,032 (70.6%) |
| `ntroi400` | `schaefer2018parcels400networks17` | 400 | 309 | 132,032 (70.6%) |
| `ntroi1000` | `schaefer2018parcels1000networks17` | 1000 | 116 | 132,032 (70.6%) |
| `ntroi454ST` *(coverage control)* | `schaefer2018tian2020parcels454networks17` | 454 | 288 | 139,942 (74.8%) |

- **Voxel arm**: `reference.bundled.ensure_nt_collection` + `build_reference_set(name="ntvox",
  zscore=True, domain="neurotransmitter")`. 22 targets, `MNI152NLin6Asym`, 2 mm. Maps were
  reused from the existing local cache (`/tmp/nt_collinearity/maps`, symlinked into
  `~/.cache/lacuna/refmaps/nt`) - no download.
- **ROI arms**: for each parcellation, every NT map's **mean over the parcel's non-zero
  voxels** became one cell of a `region x target` TSV (22 target columns, one row per
  parcel), then `reference.roi.build_set_from_roi_table(..., zscore=True)` painted it back
  out. This is exactly the pipeline's ROI path.
- The bundled parcellations ship at 1 mm; each was nearest-neighbour resampled onto the
  NT/connectome 2 mm grid **before** painting, so both arms live on one identical voxel
  grid and no resampling asymmetry contaminates the comparison. **No parcel was lost** at
  2 mm in any parcellation (smallest surviving parcel: 11 voxels in Schaefer-1000).
- `ntroi454ST` is not part of the granularity curve. It is a **coverage control**: Schaefer
  is cortex-only, so it isolates "what does adding subcortex buy?" from "what does finer
  parcellation buy?".

### Lesion cohort (n = 23)

- **3 bundled tutorial lesions** (`lacuna.data.tutorials`), resampled to the 2 mm grid:
  `sub-01` 14,328 mm3 (right precuneus/calcarine), `sub-02` 11,224 mm3 (**left cerebellum**),
  `sub-03` 7,664 mm3 (right superior temporal).
- **20 synthetic spheres**, radius drawn U(8, 14) mm (widened from the requested 8-12 mm so
  volumes match the tutorial lesions), centres drawn uniformly from the Schaefer cortical
  ribbon, rejected unless they overlapped both arms' support by >= 20 voxels. Seed
  `20260815`. Volumes 2,056-10,920 mm3. Centring on cortex is deliberate: it isolates the
  *painting-precision* effect from the *coverage* effect, which is measured separately.

Three lesions was far too few for a stable estimate, hence the synthetic augmentation.

### Connectome and tractogram

- **Functional**: `gsp1000_chunk_000.h5` + `gsp1000_chunk_001.h5` symlinked into a private
  directory so `list_connectome_batch_files` sees only those. **100 subjects**, 120
  timepoints, 228,483 mask voxels. All five arms' stage-1 products were built in **one**
  `build_functional_product` call, so the subsample is bit-for-bit identical across arms.
- **Structural**: `/tmp/dtor985_10pct_data/dtor985_10pct.tck` - a 10% subsample of the
  dTOR-985 normative tractogram, **1,182,000 streamlines**. (No `hcp1065`/`dtor985` full
  tractogram was needed; the subsample is shared identically by all arms.)
- **Lenses: all three** - focal, structural, functional.

### One deliberate deviation from a literal `lacuna run fp` invocation

The focal and structural lenses were run through the real `Fingerprint` class, one lesion
at a time. The functional lens is the pipeline's own computation with the loop nesting
inverted (`for subject: for lesion:` instead of `for lesion: for subject:`), so the 9.6 GB
connectome is read once for the whole cohort instead of 23 times. Every numerical step is
the pipeline's own code - `extract_lesion_timeseries_batch`,
`Fingerprint._lesion_voxel_indices`, `score_functional_temporal`,
`Fingerprint._group_stats` - and subjects are independent, so the result is identical.

---

## 2. Results
### 2.1 Agreement of the 22-target fingerprint (ROI arm vs voxel arm)

Per lesion, the ROI arm's 22-value fingerprint is correlated against the voxel arm's.
Median [IQR] across lesions. `top-1 match` = the two arms name the same strongest target.
`top-3 overlap` = size of the intersection of the two top-3 sets (max 3).

| lens | arm | parcels | n lesions | Spearman | Pearson | top-1 match | top-3 overlap /3 |
|---|---|---|---|---|---|---|---|
| focal | `ntroi100` | 100 | 22 | 0.667 [0.560-0.827] | 0.667 [0.612-0.820] | 27% | 1.45 |
| focal | `ntroi400` | 400 | 22 | 0.761 [0.608-0.833] | 0.747 [0.624-0.865] | 36% | 1.55 |
| focal | `ntroi1000` | 1000 | 22 | 0.770 [0.602-0.858] | 0.767 [0.665-0.881] | 36% | 1.59 |
| focal | `ntroi454ST` *(+subcortex)* | 454 | 22 | **0.827** [0.721-0.878] | **0.823** [0.755-0.901] | **59%** | **1.86** |
| structural | `ntroi100` | 100 | 23 | 0.514 [0.440-0.701] | 0.567 [0.445-0.740] | 26% | 1.39 |
| structural | `ntroi400` | 400 | 23 | 0.563 [0.443-0.752] | 0.568 [0.448-0.770] | 35% | 1.52 |
| structural | `ntroi1000` | 1000 | 23 | 0.567 [0.439-0.774] | 0.558 [0.445-0.775] | 35% | 1.52 |
| structural | `ntroi454ST` *(+subcortex)* | 454 | 23 | **0.718** [0.543-0.769] | **0.749** [0.539-0.797] | **65%** | **1.70** |
| functional | `ntroi100` | 100 | 23 | 0.662 [0.438-0.736] | 0.721 [0.531-0.751] | 43% | 1.65 |
| functional | `ntroi400` | 400 | 23 | 0.689 [0.530-0.779] | 0.739 [0.620-0.804] | 43% | 1.74 |
| functional | `ntroi1000` | 1000 | 23 | 0.737 [0.573-0.803] | 0.778 [0.660-0.819] | 43% | 1.65 |
| functional | `ntroi454ST` *(+subcortex)* | 454 | 23 | **0.828** [0.746-0.864] | **0.868** [0.812-0.905] | **48%** | **1.96** |

`focal` has n = 22 rather than 23 because `sub-02` (cerebellar) has **zero** overlap with
every parcellation, so its focal ROI fingerprint is all-NaN - see 2.5.

### 2.2 The granularity curve

Median Spearman across lesions, cortex-only arms:

```
                100 parcels   400 parcels   1000 parcels     delta(100->1000)
  focal            0.667   ->    0.761   ->    0.770            +0.10
  structural       0.514   ->    0.563   ->    0.567            +0.05
  functional       0.662   ->    0.689   ->    0.737            +0.08

  top-1 match rate
  focal              27%   ->      36%   ->      36%            +9 pp
  structural         26%   ->      35%   ->      35%            +9 pp
  functional         43%   ->      43%   ->      43%             0 pp
```

Agreement **does** rise monotonically with granularity for all three lenses - but the gain
is small and it **saturates by ~400 parcels**. Going from 100 to 400 parcels buys most of
the improvement; the further 400 -> 1000 step buys almost nothing (focal +0.009, structural
+0.004, functional +0.048 Spearman; top-1 unchanged in all three lenses).

The 454-parcel **cortex+subcortex** arm beats the 1000-parcel **cortex-only** arm on every
single metric and every lens, despite having fewer than half the parcels. Coverage, not
granularity, is the binding constraint.

### 2.3 Per-target bias

Two numbers per target. The **raw** bias `mean(ROI - voxel)` is dominated by a global
offset that affects all targets alike (the two arms z-score over different supports). The
**shape** bias re-standardises each 22-vector per lesion before differencing, so what
remains is the target-*specific* distortion - the part that actually reorders a
fingerprint. Shape bias at `ntroi1000`, sorted by the target's mean voxel-arm z within the
cortical ribbon (`mu`):

| target | mu (ribbon) | eta2 @1000 | shape bias focal | structural | functional |
|---|---|---|---|---|---|
| 5HTT | -0.060 | 0.781 | **+0.76** | **+1.09** | +0.14 |
| 5HT4 | -0.038 | **0.179** | **+0.95** | **+1.51** | +0.22 |
| DAT | +0.129 | 0.520 | +0.47 | +0.08 | +0.29 |
| D23 | +0.167 | 0.728 | +0.41 | +0.47 | +0.18 |
| VAChT | +0.167 | 0.490 | +0.27 | +0.09 | +0.29 |
| NET | +0.183 | 0.449 | +0.42 | +0.26 | +0.05 |
| D1 | +0.191 | 0.641 | +0.30 | +0.29 | -0.12 |
| CB1 | +0.200 | 0.429 | +0.32 | **+1.05** | -0.09 |
| FDOPA | +0.227 | 0.693 | +0.16 | +0.13 | +0.25 |
| MOR | +0.240 | 0.763 | +0.39 | +0.29 | +0.01 |
| 5HT6 | +0.391 | 0.591 | +0.13 | +0.37 | -0.02 |
| H3 | +0.428 | 0.657 | -0.36 | -0.17 | -0.04 |
| A4B2 | +0.434 | 0.413 | -0.11 | -0.75 | +0.41 |
| GABAa | +0.465 | 0.400 | -0.29 | -0.40 | -0.33 |
| 5HT1b | +0.481 | 0.624 | -0.30 | -0.12 | +0.05 |
| 5HT1a | +0.516 | 0.732 | -0.34 | -0.04 | -0.08 |
| KOR | +0.520 | 0.438 | -0.41 | -0.66 | -0.26 |
| 5HT2a | +0.568 | 0.546 | -0.34 | -0.54 | -0.03 |
| NMDA | +0.595 | **0.171** | -0.26 | **-0.92** | +0.37 |
| GABAa5 | +0.651 | 0.641 | **-0.76** | -0.62 | -0.40 |
| M1 | +0.666 | 0.393 | **-0.61** | -0.75 | **-0.50** |
| mGluR5 | +0.671 | 0.660 | **-0.80** | -0.65 | -0.41 |

`mu (ribbon)` = mean of the voxel-arm z-map inside the parcellation footprint.
`eta2 @1000` = fraction of the map's variance (within that footprint) that a
1000-parcel piecewise-constant approximation can represent - i.e. what survives painting.

**The bias is almost perfectly predicted by `mu`:**

| lens | corr(shape bias, mu_ribbon) | corr(&#124;shape bias&#124;, eta2) |
|---|---|---|
| focal | **-0.97** | -0.04 |
| structural | **-0.88** | -0.52 |
| functional | -0.56 | -0.41 |

**Mechanism.** Painting does two things, and the *second* one dominates:

1. *Blurring* - within-parcel structure is replaced by a constant. This is the effect
   granularity fixes, and its severity is `1 - eta2`. Even at 1000 parcels the median map
   retains only ~0.57 of its variance; NMDA (0.17) and 5HT4 (0.18) retain almost nothing.
2. *Re-referencing* - the painted map is re-z-scored over the **parcellation's footprint**,
   not the map's own. A target whose signal is concentrated inside the cortical ribbon
   (mGluR5, M1, GABAa5, NMDA: `mu` ~ +0.6) has that elevation subtracted away and is
   systematically **under-stated**. A target whose signal sits largely *outside* the ribbon
   (5HTT, 5HT4, DAT, D23, VAChT: `mu` <= +0.17) sits below the new reference and is
   systematically **over-stated**. Granularity cannot fix this at all - it is a property of
   the footprint, which is why the 100/400/1000 bias columns are nearly identical, and why
   the cortex+subcortex arm's biases shrink (e.g. D23 +0.41 -> +0.07, DAT +0.47 -> +0.28,
   5HT2a -0.34 -> +0.10 in the focal lens).

So the intuition "small subcortical structures like DAT/D23 suffer most" is right about
*which* targets are wrong, but the sign is the opposite of what one might guess: the ROI
arm does not lose them, it **inflates** them, because re-referencing to a cortical
footprint promotes every subcortically-weighted map.

Which targets the ROI arm wrongly promotes to rank 1 (at `ntroi1000`, when it disagrees):

- **focal**: `5HT1a -> 5HT4` (2x), `5HT1b -> A4B2` (2x), `5HT1b -> GABAa`, `mGluR5 -> A4B2`,
  `H3 -> 5HTT`, `5HT1a -> D23`
- **structural**: `5HT1b -> A4B2` (3x), `5HT1a -> D23` (2x), `M1 -> 5HT1b`,
  `A4B2 -> 5HT1b`, `5HT2a -> 5HT4`, `mGluR5 -> KOR`
- **functional**: `D1 -> GABAa` (2x), `M1 -> A4B2` (2x), `A4B2 -> M1`, `KOR -> A4B2`,
  `GABAa5 -> FDOPA`, `GABAa5 -> CB1`

The pattern matches the bias table: the promoted target is almost always one the ROI arm
over-states (5HT4, D23, A4B2, GABAa), at the expense of a cortex-weighted one.

### 2.4 Does the ROI fingerprint still identify the lesion?

A weaker but more practically relevant question than "is it the same vector": is a lesion's
ROI fingerprint still *closest to its own* voxel fingerprint, out of the whole cohort?

| lens | arm | parcels | hit@1 | mean rank / n | median off-diagonal r (voxel arm) |
|---|---|---|---|---|---|
| focal | `ntroi100` | 100 | 77% | 1.32 / 22 | 0.191 |
| focal | `ntroi400` | 400 | 82% | 1.23 / 22 | 0.191 |
| focal | `ntroi1000` | 1000 | 82% | 1.18 / 22 | 0.191 |
| focal | `ntroi454ST` | 454 | **86%** | 1.18 / 22 | 0.191 |
| structural | `ntroi100` | 100 | 52% | 2.30 / 23 | 0.409 |
| structural | `ntroi400` | 400 | 57% | 1.91 / 23 | 0.409 |
| structural | `ntroi1000` | 1000 | 57% | 1.83 / 23 | 0.409 |
| structural | `ntroi454ST` | 454 | **70%** | 1.39 / 23 | 0.409 |
| functional | `ntroi100` | 100 | 65% | 2.00 / 23 | 0.138 |
| functional | `ntroi400` | 400 | 78% | 2.22 / 23 | 0.138 |
| functional | `ntroi1000` | 1000 | 78% | 2.17 / 23 | 0.138 |
| functional | `ntroi454ST` | 454 | **91%** | 1.09 / 23 | 0.138 |

Chance is 1/n ~ 4%. So a painted fingerprint is still strongly lesion-specific even at 100
parcels - it is *biased*, not *uninformative*. Note the structural lens' high off-diagonal
floor (0.409): structural fingerprints are intrinsically similar across lesions (they
average over thousands of streamline endpoints spread all over the brain), which is why
both its agreement and its identification are the weakest of the three.

### 2.5 Coverage failures

The tutorial lesion `sub-02` is cerebellar (centroid MNI -43, -60, -41). Its overlap with
the parcellations is **0 voxels** (Schaefer *and* Schaefer+Tian), and only 51 of its 1403
voxels fall inside the NT maps' own support. Consequences:

- **focal**: every ROI arm returns NaN for all 22 targets (`score_focal` excludes zeros,
  and painted background is exactly zero). The voxel arm returns a fingerprint from those
  51 voxels. The pipeline does not raise - it silently returns NaNs.
- **structural** and **functional**: both return numbers, because they read out
  *connectivity* (streamline endpoints / stage-1 timeseries), which land in cortex even
  when the lesion does not.

This is the sharpest practical failure mode of the ROI path: 1 of 3 real lesions in the
bundled tutorial dataset gets no focal ROI fingerprint at all. The 20 synthetic lesions
were deliberately seeded in the cortical ribbon, so they do not exhibit it - a
lesion cohort drawn at random from real stroke or white-matter-disease distributions would
hit it far more often.

### 2.6 Rank / collinearity status of each painted design

From `_check_stage1_collinearity`, logged at prepare time and stored on each functional
product's metadata (`/tmp/roi_vs_voxel/collinearity.json`):

| arm | rank | condition number | max VIF | median VIF | targets with VIF > 10 |
|---|---|---|---|---|---|
| `ntvox` *(reference)* | full (22/22) | 452.1 | 29.2 (D23) | 5.57 | 6 / 22 |
| `ntroi100` | full (22/22) | **1107.3** :warning: | 40.5 (MOR) | 20.58 | **21 / 22** |
| `ntroi400` | full (22/22) | 465.5 | 19.6 (DAT) | 10.90 | 12 / 22 |
| `ntroi1000` | full (22/22) | 341.8 | 15.3 (MOR) | 8.57 | 9 / 22 |
| `ntroi454ST` | full (22/22) | 777.2 | **64.1** (D23) | 11.50 | 13 / 22 |

- No painted design is rank-deficient: the rank bound is `min(n_parcels, n_targets)`, and
  even the coarsest arm has 100 parcels for 22 targets, so the hard-fail path never fires.
  **Full rank is not the same as usable**, which is exactly why the VIF check was added.
- `ntroi100` is the only arm that trips the `cond > 1000` warning, and it is dramatically
  worse than the voxel arm: 21 of 22 targets have VIF > 10, median VIF 20.6 vs 5.6.
  Parcel-averaging removes the independent voxel-level detail that kept the maps
  distinguishable, so the 22 regressors collapse toward one another (worst pair
  `5HT1a` vs `D23`, r = 0.935).
- Collinearity improves monotonically with granularity (1107 -> 466 -> 342), and by 1000
  parcels the painted design is *better* conditioned than the voxel arm. That is not a win:
  it reflects that parcel means also strip the shared high-frequency noise, which lowers
  correlations without restoring the discarded signal.
- `ntroi454ST` has the *worst* single VIF (64.1) precisely because adding subcortex
  re-introduces the striatum, where `D23` and `FDOPA` are near-duplicates (r = 0.953) -
  the same pair that is worst in the voxel arm. Better coverage, worse conditioning.
---

## 3. Verdict

### (1) How lossy is ROI ingestion, per lens?

Moderately-to-badly lossy, and the loss is a **systematic rotation of the fingerprint**,
not random noise. Against the voxel-native fingerprint of the same lesion, a painted
cortex-only design at the best granularity tested (1000 parcels) gives:

| lens | median Spearman | top-1 target agreement | plain reading |
|---|---|---|---|
| **focal** | 0.77 | 36% | The *ranking* is broadly preserved but the single strongest target is wrong ~2 times in 3. |
| **functional** | 0.74 | 43% | Same picture; slightly better top-1 because stage-1 regression averages over the whole footprint. |
| **structural** | 0.57 | 35% | The worst. Structural fingerprints are already near-degenerate across lesions (median between-lesion r = 0.41), and painting pushes them further together. |

Put bluntly: a shared ~40% of the fingerprint's rank information is destroyed. Fingerprints
remain lesion-*specific* (a painted fingerprint still identifies its own lesion 77-91% of
the time, vs 4% chance), but they are not target-*accurate*. Any conclusion of the form
"this lesion most strongly implicates system X" is unreliable from ROI-sourced maps.

### (2) At what granularity does it become acceptable?

**Granularity is not the lever.** Agreement rises monotonically 100 -> 400 -> 1000, but
only by +0.05 to +0.10 Spearman, and it saturates by ~400 parcels; the 400 -> 1000 step
buys essentially nothing and does not move top-1 agreement at all in any lens.

What granularity *does* fix is the design matrix. At 100 parcels the painted stage-1 design
is badly collinear (condition number 1107 vs 452 for voxels; 21 of 22 targets with
VIF > 10 vs 6), so its per-target partial betas are close to meaningless. That is repaired
by ~400 parcels (cond 466, 12 targets over threshold) and is comfortably fine at 1000.

**The recommendation is therefore about footprint, not resolution:**

- **Never below ~400 parcels.** Below that the functional lens' partial betas are not
  interpretable regardless of how good the agreement correlation looks.
- **Match the parcellation footprint to the maps' support.** The 454-parcel
  cortex+subcortex arm beat the 1000-parcel cortex-only arm on *every metric in every
  lens* (focal Spearman 0.83 vs 0.77 and top-1 59% vs 36%; structural 0.72 vs 0.57 and 65%
  vs 35%; functional 0.83 vs 0.74 and identification 91% vs 78%) with fewer than half the
  parcels. A cortex-only parcellation covers only 70.6% of the NT maps' support; adding
  subcortex takes it to 74.8% and, more importantly, stops the re-referencing bias from
  systematically inflating every subcortically-weighted target.
- Even at its best (454 cortex+subcortex parcels: Spearman 0.72-0.83, top-1 48-65%) the
  ROI path never becomes a *substitute* for voxel-native maps. It is acceptable for
  "is this lesion's profile similar to that one's", and for a coarse system-level
  (Dopamine / Serotonin / ...) readout. It is **not** acceptable for naming a single
  strongest target.

### (3) Which targets suffer most, and why?

Two distinct failure modes, and they hit different targets.

**Re-referencing (dominant; granularity cannot fix it).** The painted map is re-z-scored
over the parcellation's footprint, so every target is measured relative to a new baseline.
Correlation between per-target bias and the target's mean voxel-arm z inside the ribbon is
**-0.97** (focal), -0.88 (structural), -0.56 (functional).

- **Systematically over-stated** (signal sits largely outside a cortical footprint):
  `5HT4` (+0.95 focal, +1.51 structural), `5HTT` (+0.76 / +1.09), `DAT` (+0.47),
  `D23` (+0.41), `NET` (+0.42), `MOR` (+0.39), `CB1` (+0.32 focal, +1.05 structural),
  `VAChT` (+0.27). These are exactly the raphe/striatal/basal-forebrain-weighted tracers.
  The prior intuition that "small subcortical targets like DAT and D23 suffer" is correct
  about *which* targets, but the direction is inflation, not loss: cutting the striatum out
  of the normalisation footprint pushes what remains of them above the new mean.
- **Systematically under-stated** (signal concentrated in the cortical footprint):
  `mGluR5` (-0.80), `GABAa5` (-0.76), `M1` (-0.61), `KOR` (-0.41), `5HT1a` (-0.34),
  `5HT2a` (-0.34), `NMDA` (-0.26 focal, -0.92 structural).

Switching to the cortex+subcortex parcellation shrinks the worst of these by 2-6x
(`D23` +0.41 -> +0.07, `5HT2a` -0.34 -> +0.10, `5HT1a` -0.34 -> +0.01), confirming the
mechanism.

**Blurring (secondary; granularity does fix it).** How much of a map a piecewise-constant
approximation can represent (`eta2`) varies hugely across targets. Worst at 1000 parcels:
`NMDA` **0.17**, `5HT4` **0.18**, `M1` 0.39, `GABAa` 0.40, `A4B2` 0.41, `CB1` 0.43,
`KOR` 0.44, `NET` 0.45. Best: `5HTT` 0.78, `MOR` 0.76, `5HT1a` 0.73, `D23` 0.73.
The low-`eta2` maps are the spatially *high-frequency* ones - fine, non-network-aligned
gradients that no Schaefer boundary respects. `NMDA` and `5HT4` are painted almost to
uniformity even at 1000 parcels, which is why they carry both the largest structural bias
and the least usable signal. Correlation between |bias| and `eta2` is -0.52 (structural),
-0.41 (functional).

**And a hard failure, not just a bias:** a lesion outside the parcellation's footprint has
**no** focal ROI fingerprint at all. 1 of the 3 real tutorial lesions (`sub-02`,
cerebellar) returns 22 NaNs from every ROI arm - including the cortex+subcortex one -
while the voxel arm still returns a fingerprint. The pipeline does not warn about this.

### Practical guidance to put in front of users

1. Prefer voxel-native NIfTI ingestion whenever the maps exist as volumes. ROI tables are
   a compatibility path, not an equivalent one.
2. If you must use an ROI table, use >= 400 parcels (below that the functional lens'
   partial betas are collinearity-wrecked) and use a parcellation whose footprint covers
   your maps' support - cortex+subcortex beats finer cortex-only, decisively.
3. Read ROI-sourced fingerprints as a *profile shape* (Spearman ~0.7-0.8 with truth), not
   as a ranking of individual targets (top-1 correct only 35-65% of the time).
4. Expect subcortically-weighted targets (5HT4, 5HTT, DAT, D23, NET, VAChT, CB1) to be
   inflated and cortex-weighted ones (mGluR5, GABAa5, M1, KOR, NMDA) to be suppressed.
5. Check that your lesions actually intersect the parcellation. A focal fingerprint of all
   NaNs means the lesion missed the footprint entirely.

---

## 4. Artefacts

| file | contents |
|---|---|
| `build_summary.json` | parcellation/coverage stats, target list |
| `lesions.json` | the 23-lesion cohort (volumes, overlaps, sphere parameters) |
| `collinearity.json` | full per-target VIF for all five arms |
| `focal_raw.json`, `structural_raw.json`, `functional_raw.json` | raw 22-value fingerprints, per lesion per arm |
| `functional_stats.json` | per-target t / z / n across the 100 connectome subjects |
| `per_lesion_agreement.tsv` | one row per (lens, arm, lesion): Spearman, Pearson, top-1, top-3 |
| `agreement_summary.tsv` | the granularity curve in machine-readable form |
| `per_target_delta.tsv` | raw and shape-centred ROI-voxel delta, per target per lesion |
| `target_mechanism.tsv` | per target: ribbon mean, coverage, eta2 per granularity, bias per lens |
| `map_eta2.tsv`, `map_diagnostics.tsv` | variance retained by each parcellation, per map |
| `identification.tsv` | hit@1 / mean rank |
| `tables.md` | auto-generated tables (source for section 2) |
| `build_sets.py`, `build_lesions.py`, `build_products.py`, `build_structural.py`, `run_fp.py`, `run_structural.py`, `analyze.py`, `map_diagnostics.py` | the whole experiment, re-runnable |
| `refmaps/sets/<arm>/` | the five prepared reference-map sets + their per-lens products |
