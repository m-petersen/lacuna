# Parcel-space regression, re-referencing, and the normalisation domain

**Follow-up to** `/tmp/roi_vs_voxel/RESULTS.md`. That experiment found that painting an ROI
table onto a parcellation cost ~0.2-0.4 Spearman of fingerprint agreement against the
voxel-native arm, and that the dominant error was a per-target bias correlating **r = -0.97**
with the target's mean cortical z -- i.e. *re-referencing* (re-z-scoring over the
parcellation footprint), not blurring.

This run asks three things:

1. Does doing the stage-1 regression in **parcel space** recover the voxel-native fingerprint?
2. How much of the v1 loss was **re-referencing** versus genuine **resolution** loss?
3. Does the **normalisation domain** -- which voxels a map is standardised over -- matter
   on its own, independent of any ROI/painting question?

Run 2026-08-15 on branch `013-fingerprint` at commit `154996a`. **Nothing in the repo was
modified or committed.** All artefacts live in `/tmp/roi_vs_voxel_v2/`; the v1 cache
(`ntvox` set, the 23-lesion cohort, the 100-subject connectome subsample, the v1 painted
sets and their functional/structural products) was reused bit-for-bit.

---

## 1. Setup

### 1.1 What the raw inputs actually are

Verified directly against the bundled NT PET collection
(`~/.cache/lacuna/refmaps/nt/target-*_desc-proc.nii.gz`):

- The maps ship **min-max scaled to [1e-6, 1]** (NiSpace `desc-proc`). They are **not**
  z-scored on disk.
- Each map's **nonzero support differs a lot**: 107,162 voxels (`5HT4`) to 201,360
  (`5HT1a`) at 2 mm. The **intersection of all 22 supports is 96,961 voxels**.
- `build_reference_set(zscore=True)` z-scores each map over **its own** nonzero support
  (`_zscore_excluding_zeros`), leaving zeros at zero. Verified: the v1 `ntvox` set is
  exactly the own-support z-score of these raw maps.
- The stage-1 regression, however, only ever runs on `_stage1_mask` = the **intersection**
  of the target maps' nonzero voxels (within the connectome mask).

So **lacuna's normalisation domain and its analysis domain disagree**, and the
normalisation domain is set per-map by an accident of each PET tracer's field of view.
That is a first-class variable in this experiment, not a footnote.

### 1.2 Arms

All arms carry the same 22 targets, the same 23 lesions, the same 100-subject connectome
subsample, and the same 1,182,000-streamline tractogram. Parcellations:
`schaefer2018parcels400networks17` (**p400**), `schaefer2018parcels1000networks17`
(**p1000**), `schaefer2018tian2020parcels454networks17` (**p454ST**), each
nearest-neighbour resampled to the shared 2 mm grid.

| # | arm | what it does |
|---|---|---|
| 1 | **VOXEL** (`vox`) | reference truth. Voxel-native, each map z-scored over its **own** support. |
| 2 | **PAINT-RZ** (`rz<p>`) | *current lacuna ROI path.* Parcel-mean the raw [0,1] maps -> paint -> **z-score over the parcellation footprint** (`build_set_from_roi_table(zscore=True)`). Reused from v1. |
| 3 | **PAINT-NORZ** (`nz<p>`) | Own-support z-score **first** (exactly as arm 1), then parcel-mean, then paint with `zscore=False`. Same resolution loss as arm 2, same normalisation domain as arm 1. |
| 3b | **PAINT-COMMONZ** (`cz<p>`) | z-score each map over the **common mask** (96,961 voxels) first, then parcel-mean, paint, no renormalisation. |
| 4 | **PARCEL-UNWEIGHTED** (`pu<p>`) | stage-1 in parcel space: y = parcel-mean BOLD, X = arm-3 parcel values, one observation per parcel, **unweighted** OLS. |
| 5 | **PARCEL-WEIGHTED** (`pw<p>`) | same, **WLS with weights = parcel voxel counts**. |
| - | `voxcz` | voxel-native, each map z-scored over the **common mask**. No painting. Used for the standalone normalisation-domain question and as arm 3b's matched reference. |

Arms 2, 3 and 3b are *exactly* per-target affine transforms of one another (all three are
affine functions of the same parcel means of the same raw maps), so they have identical
resolution and identical VIFs -- they differ **only** in reference level and scale.

Arms 4/5 restrict to arm 3's stage-1 mask, which is constant within a parcel, so the parcel
partition is exact. Parcel BOLD means are taken over parcel ∩ stage-1 mask.

| parcellation | stage-1 voxels | parcels kept | parcel voxels min / median / max |
|---|---|---|---|
| p400 | 130,648 | 399 | 56 / 308 / 898 |
| p1000 | 130,208 | 991 | 11 / 116 / 510 |
| p454ST | 138,558 | 453 | 42 / 285 / 898 |

Lenses: **all three** (focal, structural, functional). Arms 4/5 exist only for the
functional lens (the other two involve no regression).

**Reproduction check:** re-scoring the reused v1 arms with freshly extracted lesion seeds
reproduces v1's `beta_mean` to **exactly 0.00e+00** for `vox`, `rzp400`, `rzp1000`,
`rzp454ST`.

---

## 2. Results

### 2.1 Agreement with the voxel arm (median [IQR] Spearman across lesions)

| lens | parcellation | 2 PAINT-RZ | 3 PAINT-NORZ | 3b PAINT-COMMONZ | 4 PARCEL-UNWTD | 5 PARCEL-WTD |
|---|---|---|---|---|---|---|
| focal | p400 | 0.761 | **0.916** | 0.807 | - | - |
| focal | p1000 | 0.770 | **0.948** | 0.832 | - | - |
| focal | p454ST | 0.827 | **0.916** | 0.807 | - | - |
| structural | p400 | 0.563 | **0.958** | 0.741 | - | - |
| structural | p1000 | 0.567 | **0.964** | 0.729 | - | - |
| structural | p454ST | 0.718 | **0.966** | 0.735 | - | - |
| functional | p400 | 0.689 | 0.689 | 0.689 | 0.705 | 0.689 |
| functional | p1000 | 0.737 | 0.737 | 0.737 | 0.689 | 0.737 |
| functional | p454ST | 0.828 | 0.828 | 0.828 | 0.841 | 0.828 |

Top-1 target agreement, same layout:

| lens | parcellation | 2 PAINT-RZ | 3 PAINT-NORZ | 3b PAINT-COMMONZ | 4 PARCEL-UNWTD | 5 PARCEL-WTD |
|---|---|---|---|---|---|---|
| focal | p400 | 36% | **77%** | 73% | - | - |
| focal | p1000 | 36% | **77%** | 73% | - | - |
| focal | p454ST | 59% | **77%** | 73% | - | - |
| structural | p400 | 35% | **70%** | 65% | - | - |
| structural | p1000 | 35% | **78%** | 70% | - | - |
| structural | p454ST | 65% | **74%** | 65% | - | - |
| functional | p400 | 43% | 43% | 43% | 43% | 43% |
| functional | p1000 | 43% | 43% | 43% | 43% | 43% |
| functional | p454ST | 48% | 48% | 48% | 48% | 48% |

Full [IQR]s, Pearson, and top-3 overlap: `tables_v2.md` §1, `agreement_summary_v2.tsv`.

Three things jump out.

1. **Removing re-referencing recovers almost everything the focal and structural lenses
   lost.** focal 0.77 -> 0.95, structural 0.57 -> 0.96; top-1 36% -> 77% and 35% -> 78%.
2. **The functional lens is completely unaffected** -- arms 2, 3, 3b and 5 give *identical*
   numbers, not merely similar ones.
3. **Arm 5 is identical to arm 2/3 everywhere.** Parcel-space WLS is not a different method.

### 2.2 Decomposition: re-referencing vs resolution

`arm2 -> arm3` removes the footprint renormalisation at unchanged resolution, so it isolates
re-referencing. Whatever remains (`arm3 -> 1.0`) is genuine resolution loss.

| lens | parcellation | arm2 rho | arm3 rho | re-ref gain | residual resolution loss | **share of the v1 loss that was re-referencing** |
|---|---|---|---|---|---|---|
| focal | p400 | 0.761 | 0.916 | +0.155 | 0.084 | **65%** |
| focal | p1000 | 0.770 | 0.948 | +0.178 | 0.052 | **77%** |
| focal | p454ST | 0.827 | 0.916 | +0.089 | 0.084 | **51%** |
| structural | p400 | 0.563 | 0.958 | +0.395 | 0.042 | **90%** |
| structural | p1000 | 0.567 | 0.964 | +0.396 | 0.036 | **92%** |
| structural | p454ST | 0.718 | 0.966 | +0.248 | 0.034 | **88%** |
| functional | p400 | 0.689 | 0.689 | +0.000 | 0.311 | **0%** |
| functional | p1000 | 0.737 | 0.737 | +0.000 | 0.263 | **0%** |
| functional | p454ST | 0.828 | 0.828 | +0.000 | 0.172 | **0%** |

**Why the functional lens is exactly invariant.** Stage-1 column-demeans the design, so a
per-target affine change `X -> X*a + b` (a > 0) kills `b` and leaves
`beta -> beta/a`: a strictly positive per-target rescaling of the stage-1 timeseries. Then
`score_functional_temporal` standardises every reference timeseries to unit variance before
the joint fit, so the rescaling cancels exactly. Measured, not assumed:

- arm 2 vs arm 3 `beta_mean`, max abs diff **3.9e-07 / 1.5e-07 / 6.1e-07** (p400/p1000/p454ST)
  -- entirely the float32 storage precision of the v1 product.
- arm 3 vs arm 3b (z-domain change), max abs diff **5.6e-16 to 2.0e-15**.
- `vox` vs `voxcz`, max abs diff **6.7e-16**.

`score_focal` and `score_structural_endpoints` are plain means, with no such
standardisation, so the affine survives and reorders the profile. That is the whole
mechanism.

**A v1 conclusion that this overturns.** v1 concluded "coverage beats granularity", because
the 454-parcel cortex+subcortex arm beat the 1000-parcel cortex-only arm on every metric.
For the focal and structural lenses, that was **entirely a re-referencing artefact**.
Checked directly: `schaefer2018tian2020parcels454networks17` *is* Schaefer-400 plus 54
subcortical parcels -- all 400 region names are shared and **385/400 have a bit-identical
voxel footprint** at 2 mm. Once re-referencing is removed, arm 3 at p454ST and p400 give
literally the same focal fingerprint for every cortical lesion (0.916 both), and p1000 --
genuinely finer -- wins (0.948). What 454ST bought in v1 was a *better normalisation
footprint*, not better coverage.

For the **functional** lens the coverage advantage is real and survives: 0.828 (p454ST) vs
0.737 (p1000), because stage-1 actually regresses over subcortical voxels.

### 2.3 Per-target bias

| lens | parcellation | arm | corr(shape bias, mu) | mean abs shape bias |
|---|---|---|---|---|
| focal | p1000 | 2 PAINT-RZ | **-0.97** | 0.416 |
| focal | p1000 | 3 PAINT-NORZ | +0.88 | **0.140** |
| focal | p1000 | 3b PAINT-COMMONZ | -0.63 | 0.286 |
| structural | p1000 | 2 PAINT-RZ | **-0.88** | 0.511 |
| structural | p1000 | 3 PAINT-NORZ | +0.54 | **0.189** |
| structural | p1000 | 3b PAINT-COMMONZ | -0.56 | 0.417 |
| functional | p1000 | all of 2/3/3b/5 | -0.56 | 0.205 |
| functional | p1000 | 4 PARCEL-UNWTD | -0.57 | 0.196 |

`mu` = the target's mean voxel-arm z inside the parcellation footprint.

Arm 3 shrinks the mean absolute shape bias **3x** (focal 0.42 -> 0.14) and **2.7x**
(structural 0.51 -> 0.19). The residual correlation with `mu` *flips sign* to about +0.9
(focal): once the large negative re-referencing term is gone, what is left is a much
smaller blurring term that slightly **over**-states cortex-weighted targets. The v1
per-target story -- 5HT4/5HTT/DAT/D23 systematically inflated, mGluR5/GABAa5/M1
systematically suppressed -- was re-referencing and disappears with it (e.g. focal `5HT4`
+0.95 -> **-0.43**, `mGluR5` -0.80 -> **+0.16**). Full tables in `tables_v2.md` §3.

### 2.4 Does the weighting choice matter? (arm 4 vs arm 5)

At the **stage-1** level, materially: the two parcel-space designs give different
timeseries (Pearson r **0.950-0.972**, max abs diff up to 4.70 in raw beta units, i.e.
20-33% of full scale). At the **fingerprint** level, essentially not:

| parcellation | max abs diff in `beta_mean` (arm4 - arm5) | fingerprint scale | delta median Spearman vs truth | delta top-1 |
|---|---|---|---|---|
| p400 | 0.341 | ~1.36 | +0.016 | 0 pp |
| p1000 | 0.354 | ~1.12 | -0.048 | 0 pp |
| p454ST | 0.502 | ~1.30 | +0.013 | 0 pp |

Identification is marginally worse unweighted (74% vs 78% at p400/p1000; 87% vs 91% at
p454ST). The differences are within lesion-to-lesion noise and do not favour unweighted in
any consistent direction. **Weighted is the principled choice** -- it is exactly the
voxel-space estimator (§2.5), so it needs no separate justification.

### 2.5 Equivalence checks

| parcellation | comparison | max abs diff | max rel diff | Pearson r | max abs diff (fingerprint) |
|---|---|---|---|---|---|
| p400 | **arm5 (parcel WLS) vs arm3 (voxel OLS)** | 2.67e-14 | **1.44e-15** | 1.000000 | 2.00e-15 |
| p1000 | **arm5 (parcel WLS) vs arm3 (voxel OLS)** | 2.89e-14 | **1.91e-15** | 1.000000 | 1.89e-15 |
| p454ST | **arm5 (parcel WLS) vs arm3 (voxel OLS)** | 3.09e-14 | **2.73e-15** | 1.000000 | 2.67e-15 |
| p400 | arm4 (parcel OLS) vs arm5 | 4.70e+00 | 2.54e-01 | 0.972486 | 3.41e-01 |
| p1000 | arm4 (parcel OLS) vs arm5 | 3.23e+00 | 2.04e-01 | 0.966476 | 3.54e-01 |
| p454ST | arm4 (parcel OLS) vs arm5 | 3.73e+00 | 3.30e-01 | 0.950573 | 5.02e-01 |

**The predicted arm5 ≡ arm3 equivalence holds exactly** (relative difference at machine
epsilon). This is not a coincidence but an identity: for piecewise-constant regressors,

```
  Σ_v (y_v - x_p(v)·b)²  =  Σ_p Σ_{v∈p} (y_v - X_p·b)²
                         =  Σ_p [ within-parcel SS ]  +  Σ_p n_p (ȳ_p - X_p·b)²
```

and the first term does not depend on `b`. So voxel-space OLS on painted maps *is*
parcel-space WLS with voxel-count weights, with weighted centring for the intercept.

### 2.6 Voxel arm only: the normalisation domain

No painting, no parcellation. `voxcz` differs from `vox` **only** in which voxels each map
is standardised over: its own nonzero support (current lacuna) vs the intersection of all
22 supports (96,961 voxels -- the domain stage-1 actually regresses over).

| lens | n | Spearman | Pearson | top-1 match | top-3 /3 | corr(shape bias, mu) |
|---|---|---|---|---|---|---|
| focal | 23 | **0.855** [0.679-0.876] | 0.840 [0.707-0.893] | **61%** | 2.04 | **-0.85** |
| structural | 23 | **0.840** [0.781-0.891] | 0.853 [0.827-0.893] | **61%** | 2.13 | **-0.74** |
| functional | 23 | 1.000 [1.000-1.000] | 1.000 [1.000-1.000] | 100% | 3.00 | -0.35 |

**This is the largest single finding of the run.** Changing nothing but an internal
normalisation choice -- one the user never sees, never sets, and which is determined by
each PET tracer's field of view -- moves the focal fingerprint to Spearman 0.855 and
changes the single strongest target **39% of the time**. For comparison, painting onto a
1000-parcel atlas with normalisation held fixed (arm 3) costs *less*: 0.948 and 23%.

The bias signature is the same re-referencing one, `corr(shape bias, mu) = -0.85`, with the
same targets affected: `5HT4` +0.93, `5HTT` +0.89 (small-support maps, promoted) vs `NMDA`
-1.31, `GABAa5` -0.89, `M1` -0.73 (broad-support maps, suppressed). Per-target table in
`tables_v2.md` §5.

The functional lens is exactly invariant here too, for the reason given in §2.2.

### 2.7 Matched comparison: is common-mask z-scoring *better*?

Arm 3b measured against `vox` (§2.1) conflates two changes. The matched question is arm 3b
vs `voxcz` -- painting alone, under common-mask normalisation:

| lens | arm | reference | p400 | p1000 | p454ST |
|---|---|---|---|---|---|
| focal | 3 PAINT-NORZ | `vox` | 0.916 | **0.948** | 0.916 |
| focal | 3b PAINT-COMMONZ | `voxcz` | 0.919 | 0.932 | 0.919 |
| structural | 3 PAINT-NORZ | `vox` | 0.958 | **0.964** | 0.966 |
| structural | 3b PAINT-COMMONZ | `voxcz` | 0.916 | 0.922 | 0.914 |
| functional | either | matched | 0.689 | 0.737 | 0.828 |

**Common-mask z-scoring does not make painting more faithful** (focal a wash, structural
~0.04 worse). Its case is not fidelity-to-voxel -- it is *consistency*: it makes the
normalisation domain a single explicit set-level property instead of 22 different
per-map accidents, and it aligns it with the domain stage-1 already uses.

### 2.8 Collinearity, and a diagnostic caveat

| set | condition number | max VIF | targets with VIF > 10 |
|---|---|---|---|
| `ntvox` | 452.1 | 29.2 | 6 / 22 |
| `rzp400` / `nzp400` | 465.5 / **2164.6** | 19.6 / 19.6 | 12 / 12 |
| `rzp1000` / `nzp1000` | 341.8 / **1580.5** | 15.3 / 15.3 | 9 / 9 |
| `rzp454ST` / `nzp454ST` | 777.2 / **1099.7** | 64.1 / 64.1 | 13 / 13 |

Arms 2 and 3 are per-target affine transforms of one another, so they have **identical**
VIFs (VIF is correlation-based, hence scale-invariant) but wildly different condition
numbers -- the condition number of `XᵀX` is *not* scale-invariant, and here it swings by
4.6x for designs that are statistically the same. The `cond > 1000` warning in
`_check_stage1_collinearity` fires on all three arm-3 sets purely because their columns
have different variances, and would stop firing if the columns were rescaled. **The
condition-number check should be computed on standardised columns**, or dropped in favour
of the VIF check that was added alongside it.

### 2.9 Cost of the parcel-space fast path

Per-subject stage-1 solve only (the connectome read is unchanged and dominates wall time):

| parcellation | voxel-space OLS | parcel-space WLS | speedup |
|---|---|---|---|
| p400 | 912 ms | 161 ms | **5.7x** |
| p1000 | 855 ms | 383 ms | **2.2x** |
| p454ST | 866 ms | 172 ms | **5.0x** |

### 2.10 Unchanged failure mode

`sub-02` (cerebellar) still returns 22 NaNs from the focal lens in **every** painted arm,
including arm 3 and arm 3b. Zero overlap with any parcellation footprint is a coverage
failure that no normalisation fix addresses.

---

## 3. Verdict

### (a) Does parcel-space regression recover the voxel fingerprint better than painting?

**No -- and it cannot, because it is the same computation.** Parcel-space WLS with
voxel-count weights is *numerically identical* to voxel-space OLS on the painted maps
(relative difference 1.4e-15 to 2.7e-15; fingerprint betas agree to 2.7e-15). This is an
algebraic identity, not an empirical approximation. Parcel-space regression cannot recover
anything painting destroyed, because "the regression sees voxels" was never where the
information was lost -- it was lost when the parcel means were taken.

The unweighted variant (arm 4) is a genuinely different estimator and does change the
stage-1 timeseries (r ≈ 0.95-0.97), but its fingerprint lands in the same place: median
Spearman vs truth moves by -0.048 to +0.014, top-1 is identical in all six comparisons,
identification is 3-4 pp worse.

**What parcel space *is* good for is speed:** 2.2-5.7x on the stage-1 solve, exactly free,
because it computes the same answer.

### (b) How much of the v1 loss was re-referencing versus resolution?

| lens | share of the v1 painting loss attributable to re-referencing |
|---|---|
| **structural** | **88-92%** |
| **focal** | **51-77%** (77% at p1000) |
| **functional** | **0%** (exactly zero -- the lens is provably invariant) |

Concretely: with normalisation held fixed, painting onto 1000 parcels costs the focal lens
only 0.05 Spearman (0.948 vs 1.0) and the structural lens only 0.04 (0.964). v1's headline
numbers of 0.77 and 0.57 were dominated by an artefact of the ingestion code, not by
resolution.

Two corollaries:

- v1's "coverage beats granularity" recommendation (prefer 454 cortex+subcortex over 1000
  cortex-only) was, for the focal and structural lenses, **an artefact of the same bug**.
  The 454ST atlas *is* Schaefer-400 plus subcortex (385/400 parcels bit-identical), and
  once re-referencing is removed it performs identically to p400 while p1000 wins. The
  coverage advantage is real only for the **functional** lens (0.828 vs 0.737), where
  stage-1 genuinely regresses over subcortical voxels.
- v1's per-target bias table (5HT4/5HTT/DAT inflated, mGluR5/GABAa5/M1 suppressed) is a
  re-referencing catalogue and should not be carried forward as a property of ROI
  ingestion. It largely reverses under arm 3.

### (c) Does the weighting choice matter materially?

**No.** Use voxel-count weights anyway: it is the principled choice (it *is* voxel-space
OLS), it costs nothing, and it makes the fast path provably equivalent to the slow path
rather than approximately so.

### (d) Concrete recommendation for lacuna

**1. Yes -- stop re-z-scoring painted ROI tables over the parcellation footprint. This is
the single highest-value change identified here.** The current
`build_set_from_roi_table(zscore=True)` default costs 0.15-0.40 Spearman and 30-40
percentage points of top-1 accuracy on the focal and structural lenses, and buys nothing on
the functional lens. `lacuna` is unpublished, so flip it outright -- no shim, no deprecation
path.

The fix is not merely `zscore=False`, though: a bare `zscore=False` leaves an arbitrary-unit
table unnormalised, which is a different failure. The correct framing is that
**normalisation domain is a set-level property, and every ingestion path must use the same
one**. Concretely:

- Make the domain explicit on `ReferenceMapSet` (e.g. `normalization={"method": "zscore",
  "domain": "common_support"}`) and record it in set metadata.
- `build_set_from_roi_table` should normalise over *that* domain -- or, when the caller
  passes values already normalised by the voxel path (the common case: parcel-summarising
  an existing voxel set), not normalise at all. `zscore=False` is the right default for the
  latter; the parameter name should stop implying a boolean choice between "normalised" and
  "not".
- Hard-fail, or at minimum warn loudly, when sets with different normalisation domains are
  compared in one `Fingerprint` run. Two sets normalised over different footprints are not
  on a common scale, and the focal/structural lenses will silently mis-rank them.

**2. Fix the normalisation domain of the voxel path too -- this matters more than the ROI
question.** §2.6 is the headline: own-support vs common-mask z-scoring changes the focal
fingerprint by more than 1000-parcel painting does (Spearman 0.855 vs 0.948; top-1 wrong
39% of the time vs 23%), with the same `corr(bias, mu) = -0.85` signature. Today that
choice is invisible, unsettable, and determined by each PET tracer's field of view --
adding one map with a small support silently re-references every *other* map's fingerprint
relative to it. Standardising over the set's **common support** (the intersection of
nonzero supports, which is already what `_stage1_mask` computes and what stage-1 regresses
over) makes the normalisation domain match the analysis domain and makes it a property of
the set rather than of the tracer. **This is worth doing regardless of any ROI work.**

Note this does *not* change the functional lens at all (invariance proved and measured at
1e-16), so it is a pure improvement to the focal and structural lenses with no functional
regression risk.

**3. A parcel-space fast path is worth adding, but as an optimisation, not as a method.**
When a set is ROI-sourced (piecewise-constant over a known parcellation), stage-1 can be
done in parcel space with voxel-count weights for a 2.2-5.7x speedup on the solve, and the
result is bit-for-bit the same to machine epsilon. It must use voxel-count weights;
unweighted parcel regression is a *different* estimator and should not be offered as the
default. It should not be advertised as improving fidelity -- it does not.

**4. Compute the stage-1 condition number on standardised columns, or drop it.** §2.8: two
statistically identical designs (identical VIFs) differ 4.6x in condition number purely
because their columns were scaled differently, and the `cond > 1000` warning fires on the
*better* arm. The per-target VIF check added in `d9a525d` is the scale-invariant diagnostic
and is sufficient.

**5. Unchanged from v1:** a lesion that misses the parcellation footprint still gets 22
NaNs from the focal lens with no warning (`sub-02`, 1 of 3 real tutorial lesions). That is
a coverage bug, orthogonal to everything above, and still worth fixing.

---

## 4. Artefacts

| file | contents |
|---|---|
| `build_sets_v2.py` | arm-3 (PAINT-NORZ) sets + parcel design tables + voxel counts |
| `build_sets_v2b.py` | arm-3b (PAINT-COMMONZ) and `voxcz` sets; verifies the raw maps are [0,1] and that `ntvox` is their own-support z-score |
| `run_functional_v2.py` | one connectome pass: arm 3/4/5 stage-1 timeseries + lesion seeds |
| `score_functional_v2.py` | scores every functional arm; stage-1 and fingerprint equivalence checks |
| `run_focal_struct_v2.py`, `run_v2b.py` | focal + structural lenses; functional for the cz arms by exact affine transform |
| `analyze_v2.py`, `addendum_v2.py`, `bench_v2.py` | metrics, matched comparison, parcel-identity check, timing |
| `tables_v2.md`, `tables_v2_addendum.md` | all generated tables (source for §2) |
| `agreement_summary_v2.tsv`, `per_lesion_agreement_v2.tsv` | agreement, aggregated and per lesion |
| `per_target_delta_v2.tsv`, `bias_correlation_v2.tsv` | raw and shape-centred per-target bias |
| `identification_v2.tsv`, `matched_normalization_v2.tsv`, `voxel_zdomain_v2.tsv` | identification, matched arm-3b, voxel z-domain |
| `equivalence.json`, `zdomain_invariance.json` | the numerical equivalence/invariance results |
| `normalization.json` | per-target support size, own- and common-mask mean/sd, affine coefficients |
| `collinearity_v2.json`, `parcel_setup.json`, `bench.json` | VIF/condition number, parcel partition, timings |
| `stage1_v2.npz` | all stage-1 timeseries and lesion seed timeseries (100 subjects) |
| `refmaps/sets/` | the 7 new reference-map sets and their products |
