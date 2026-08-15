# Are the three fingerprint lenses redundant or complementary?

**Question.** `lacuna`'s fingerprint analysis reads a lesion through three lenses --
**focal** (mean reference value over in-lesion voxels), **structural** (mean of prepared
per-streamline endpoint values over the streamlines that intersect the lesion), and
**functional** (per connectome subject, the lesion seed timecourse regressed on the
subject's stage-1 reference timeseries, aggregated across subjects). They share one input
(the lesion mask) and one reference set (22 NT PET maps). Do they say the same thing by
three routes, or do they implicate different targets?

This is deliberately *not* the ROI-vs-voxel question of `/tmp/roi_vs_voxel/`,
`/tmp/roi_vs_voxel_v2/` and `/tmp/roi_native_vs_voxel/`. Ingestion is held fixed at the
voxel-native arm throughout; the only thing that varies is the lens.

Run 2026-08-15 on branch `013-fingerprint` at commit `649ac22`
("fix(fp): accumulate structural endpoint means in float64"). **Nothing in the repo was
modified or committed.** All artefacts live in `/tmp/lens_comparison/`.

---

## 1. Setup

Held fixed across all three lenses:

- **Reference set** -- the bundled 22-target NT PET collection, voxel-native, built with
  the *current* API and the *current* default normalization domain:
  `build_reference_set(~/.cache/lacuna/refmaps/nt, name="ntvox", domain="neurotransmitter",
  normalize="common-support")`. `MNI152NLin6Asym`, 2 mm.
  Reproduction check: this fresh set matches the cached v2 `voxcz` set (the same
  common-support z-score, built at commit `154996a`) to
  **max |diff| = 9.5e-07** across all 22 maps -- i.e. float32 storage rounding.
- **Lesions** -- the same 23-lesion cohort as the prior runs: 3 bundled tutorial lesions
  (`sub-01` 14,328 mm3 right precuneus/calcarine; `sub-02` 11,224 mm3 left cerebellum;
  `sub-03` 7,664 mm3 right superior temporal) plus 20 synthetic spheres (radius U(8,14) mm,
  centres on the Schaefer cortical ribbon, seed 20260815), volumes 2,056-14,328 mm3.
  Unlike the ROI arms, the voxel-native arm covers the cerebellum, so **all 23 lesions have
  a finite fingerprint in all three lenses** -- n = 23 everywhere below.
- **Tractogram** -- `/tmp/dtor985_10pct_data/dtor985_10pct.tck`, 1,182,000 streamlines
  (10% subsample of dTOR-985). Structural product rebuilt fresh at `649ac22` (11 s).
- **Connectome** -- the same 100-subject GSP1000 subsample, 120 timepoints,
  228,483 mask voxels.

### What was computed vs reused

| lens | provenance |
|---|---|
| focal | **computed fresh** at `649ac22` via the real `Fingerprint` class, one lesion at a time. Reproduces v2's `voxcz` focal arm to 2.5e-07. |
| structural | **computed fresh** at `649ac22`, same class, `tractogram_path` = the 1.18M-streamline tck. Differs from v2's pre-fix float32 arm by <= 8.4e-06 (median \|value\| 0.152), i.e. the float64 fix is numerically immaterial at this cohort size but the current code was used. |
| functional | **reused** from `/tmp/roi_vs_voxel_v2/` (`vox` arm; `beta_mean`, `t`, `z`, n = 100 subjects). Legitimate: the functional lens is provably invariant to a per-target affine change of the reference maps (stage-1 column-demeans the design and `score_functional_temporal` standardizes each reference timeseries to unit variance), and v2 verified `voxcz` vs `vox` numerically at **6.7e-16**. Re-running would have re-read 9.6 GB of connectome to reproduce identical numbers. |

Streamline intersection counts range from **43** (`syn-02`) to **35,495** (`syn-13`);
this turns out to matter (§5).

### Two scalings are reported throughout

Every lesion's fingerprint contains a large **generic** component: all three lenses are
ultimately averages of the same 22 PET maps, so every lesion partly inherits the maps' mean
cortical profile. Correlating raw fingerprints therefore over-states agreement. Each table
is given both **raw** and **cohort-demeaned** (each target's cohort mean subtracted per
lens, isolating the lesion-specific deviation). A **mismatched-lesion null** (lens A of
lesion *i* vs lens B of lesion *j != i*) quantifies exactly how much of the raw agreement
is generic.

---

## 2. Within-lesion agreement between lenses

For each lesion, its 22-target vector under lens A is correlated against its 22-target
vector under lens B. Median [IQR] across the 23 lesions. `top-1` = the two lenses name the
same strongest target. `top-3 overlap` = size of the intersection of the two top-3 sets
(max 3).

| scaling | pair | n | Spearman | Pearson | top-1 match | top-3 overlap /3 |
|---|---|---|---|---|---|---|
| raw | **focal ~ structural** | 23 | **0.793** [0.553-0.859] | 0.772 [0.539-0.892] | **43%** | **1.74** |
| raw | focal ~ functional | 23 | 0.649 [0.385-0.711] | 0.678 [0.468-0.731] | 35% | 1.30 |
| raw | structural ~ functional | 23 | 0.621 [0.447-0.683] | 0.705 [0.546-0.740] | 30% | 1.35 |
| cohort-demeaned | **focal ~ structural** | 23 | **0.761** [0.541-0.857] | 0.819 [0.578-0.863] | **52%** | **1.52** |
| cohort-demeaned | focal ~ functional | 23 | 0.622 [0.551-0.666] | 0.643 [0.581-0.737] | 43% | 1.48 |
| cohort-demeaned | structural ~ functional | 23 | 0.558 [0.456-0.688] | 0.662 [0.520-0.769] | 30% | 1.26 |

**Ordering is stable:** focal~structural > focal~functional > structural~functional, under
both scalings and under both correlation types.

### The agreement is lesion-specific, not generic

| scaling | pair | matched median rho | mismatched-lesion median rho | delta | AUC (matched > mismatched) |
|---|---|---|---|---|---|
| raw | focal ~ structural | 0.793 | 0.013 | +0.780 | 0.893 |
| raw | focal ~ functional | 0.649 | 0.014 | +0.635 | 0.930 |
| raw | structural ~ functional | 0.621 | 0.092 | +0.529 | 0.871 |
| cohort-demeaned | focal ~ structural | 0.761 | -0.051 | +0.812 | 0.932 |
| cohort-demeaned | focal ~ functional | 0.622 | -0.037 | +0.659 | 0.969 |
| cohort-demeaned | structural ~ functional | 0.558 | -0.037 | +0.595 | 0.932 |

The generic component is negligible (mismatched medians ~0), so the 0.56-0.79 agreement is
genuinely about *this lesion*. Identification confirms it: given lens A's fingerprint, does
its best match under lens B across the whole cohort turn out to be its own lesion?

| scaling | pair | hit@1 | chance |
|---|---|---|---|
| raw | focal ~ structural | 57% | 4.3% |
| raw | focal ~ functional | 52% | 4.3% |
| raw | structural ~ functional | 30% | 4.3% |
| cohort-demeaned | focal ~ structural | 61% | 4.3% |
| cohort-demeaned | focal ~ functional | 57% | 4.3% |
| cohort-demeaned | structural ~ functional | 43% | 4.3% |

Well above chance, far below 100%. That gap is the headline: the lenses are strongly
*related* but 39-70% of the time a lens's fingerprint is closer to a **different lesion's**
fingerprint under another lens than to its own.

---

## 3. Across-lesion agreement per target

For each of the 22 targets, its value is correlated **across the 23 lesions** between
lenses: does a lesion that scores high on 5HT1a focally also score high functionally?

Spearman; volume-residualised column from §5.

| target | fo~st | fo~fu | st~fu | fo~st (vol-resid) | fo~fu (vol-resid) | st~fu (vol-resid) |
|---|---|---|---|---|---|---|
| 5HT1a | 0.853 | **0.861** | **0.769** | 0.829 | 0.843 | 0.719 |
| 5HT1b | 0.670 | 0.759 | 0.515 | 0.625 | 0.797 | 0.544 |
| 5HT2a | 0.446 | 0.635 | 0.691 | 0.468 | 0.736 | 0.624 |
| 5HT4 | 0.830 | *0.201* | *0.279* | 0.825 | 0.164 | 0.272 |
| 5HT6 | 0.552 | 0.792 | 0.545 | 0.572 | 0.741 | 0.634 |
| 5HTT | 0.651 | 0.810 | 0.728 | 0.642 | 0.770 | 0.743 |
| A4B2 | 0.340 | 0.662 | 0.408 | 0.287 | 0.649 | 0.447 |
| CB1 | 0.537 | 0.572 | 0.383 | 0.566 | 0.593 | 0.427 |
| D1 | 0.477 | 0.647 | 0.290 | 0.470 | 0.689 | 0.291 |
| D23 | 0.853 | 0.616 | 0.535 | 0.794 | 0.664 | 0.495 |
| DAT | 0.593 | 0.600 | *0.165* | 0.599 | 0.534 | 0.176 |
| FDOPA | 0.370 | 0.418 | 0.263 | 0.262 | 0.466 | 0.276 |
| GABAa | 0.380 | 0.790 | 0.547 | 0.458 | 0.806 | 0.619 |
| GABAa5 | 0.451 | 0.446 | 0.373 | 0.511 | 0.519 | 0.309 |
| H3 | 0.694 | 0.798 | 0.711 | 0.724 | 0.824 | 0.642 |
| KOR | 0.476 | 0.728 | 0.594 | 0.597 | 0.627 | 0.599 |
| M1 | *0.350* | 0.818 | 0.502 | 0.423 | 0.867 | 0.487 |
| MOR | 0.763 | 0.609 | 0.454 | **0.871** | 0.564 | 0.564 |
| NET | 0.573 | 0.608 | 0.583 | 0.482 | 0.671 | 0.544 |
| **NMDA** | **-0.100** | **0.180** | **-0.129** | 0.001 | 0.209 | -0.142 |
| VAChT | 0.513 | 0.655 | 0.347 | 0.441 | 0.594 | 0.323 |
| mGluR5 | 0.609 | **0.908** | **0.774** | 0.666 | 0.920 | 0.781 |
| **median** | **0.544** | **0.651** | **0.508** | 0.569 | 0.667 | 0.520 |
| range | -0.10 - 0.85 | 0.18 - 0.91 | -0.13 - 0.77 | 0.00 - 0.87 | 0.16 - 0.92 | -0.14 - 0.78 |

Note the ordering **flips** relative to §2: across lesions, **focal~functional is the
strongest pair** (median 0.651) and structural~functional the weakest (0.508).

- **Agree everywhere:** `mGluR5`, `5HT1a`, `5HTT`, `H3` -- the spatially smoothest,
  highest-support maps with a strong, monotone cortical gradient. Any spatial averaging
  route recovers the same gradient.
- **Disagree everywhere:** `NMDA` (all three pairs ~0 or negative), `FDOPA`, `GABAa5`.
  These are the flattest/noisiest maps -- their across-lesion variance is close to
  measurement noise, so the three lenses' independent noise dominates.
- **Pair-specific dissociations** are the informative ones:
  - `5HT4` (0.830 focal~structural, but 0.20/0.28 against functional) -- a map whose
    *local* value is well recovered by any spatial average but whose *network* profile is
    unrelated. This is the signature of an anatomically-local vs functionally-distributed
    dissociation.
  - `M1` and `GABAa` (0.35/0.38 focal~structural, but 0.82/0.79 focal~functional) -- the
    opposite: what the lesion sits in predicts its temporal coupling well, but the far end
    of its tracts looks different. Endpoint density genuinely disagrees with both other
    lenses for these targets.
  - `DAT` (0.60/0.60 for both focal pairs, but 0.165 structural~functional).

---

## 4. Structure of the disagreement

### 4.1 Is any pair a monotone transform of another (i.e. redundant)?

No. If a pair were related by a monotone but nonlinear transform, Spearman would greatly
exceed Pearson. It does not:

| pair | median Spearman | median Pearson | median (rho - r) |
|---|---|---|---|
| focal ~ structural | 0.793 | 0.772 | -0.016 |
| focal ~ functional | 0.649 | 0.678 | -0.019 |
| structural ~ functional | 0.621 | 0.705 | **-0.056** |

The **paired** per-lesion difference (rho - r) has a negative median for all three pairs --
Spearman does not systematically exceed Pearson anywhere, and for structural~functional it
is 0.056 *below*. The disagreement is not a reparameterisation; it is scatter.

### 4.2 PCA of the 3 x 22 per-lesion fingerprint matrix

Per lesion, each lens's 22 values are z-scored and the 3 x 3 lens correlation matrix is
eigendecomposed (median across 23 lesions):

| component | raw | cohort-demeaned |
|---|---|---|
| PC1 | **81.4%** | 82.0% |
| PC2 | 15.3% | 15.5% |
| PC3 | 5.4% | 5.1% |

Pooling all 23 x 22 fingerprint values into one 506 x 3 matrix:

| component | raw | cohort-demeaned |
|---|---|---|
| PC1 | 72.0% | 73.5% |
| PC2 | 15.9% | 16.1% |
| PC3 | 12.1% | 10.4% |

So a substantial shared axis exists (**~72-81%**), but **PC2 and PC3 together carry
21-28%** of the variance and are not noise -- with 22 targets x 23 lesions the sampling
error on a 3 x 3 correlation matrix is far smaller than that.

**What PC2 is** (median loadings across lesions):

| component | focal | structural | functional |
|---|---|---|---|
| PC1 | +0.587 | +0.593 | +0.556 |
| PC2 | -0.399 | -0.349 | **+0.766** |

PC1 is the equal-weight consensus fingerprint. **PC2 is, unambiguously, "functional versus
the two anatomical lenses."** The 15-16% of variance that PC1 misses is the functional
lens dissenting from focal+structural, which behave as a bloc.

### 4.3 Unique information per lens

Pooled over all lesions with each fingerprint z-scored within lesion, each lens is
regressed on the other two:

| lens | R2 from the other two | r2 from focal | r2 from structural | r2 from functional | **unique** |
|---|---|---|---|---|---|
| focal | 0.517 | - | 0.459 | 0.362 | 48.3% |
| structural | 0.521 | 0.459 | - | 0.367 | 47.9% |
| **functional** | **0.435** | 0.362 | 0.367 | - | **56.5%** |

Partial correlations (pooled, controlling for the third lens):

| pair | r (pooled) | partial r given the third lens |
|---|---|---|
| focal ~ structural | 0.678 | **0.493** |
| focal ~ functional | 0.601 | 0.326 |
| structural ~ functional | 0.606 | 0.338 |

Every pair keeps a substantial partial correlation, so no lens is a mediator of the other
two -- but the functional lens is the least explainable from its siblings.

### 4.4 Does the functional lens's t/z carry different information from beta?

No. Within lesion, `beta_mean ~ t` median rho = **0.968**, `beta_mean ~ z` = 0.968, and
`t ~ z` = **1.000** (z is a monotone reparameterisation of t by construction). Correlating
focal/structural against the functional lens's `t` instead of `beta_mean` changes the
median agreement by <= 0.017 (focal 0.649 -> 0.666; structural 0.621 -> 0.613). The choice
of functional carrier is immaterial for lens comparison.

### 4.5 Do the lenses rank *lesions* similarly? (magnitude, not shape)

Using the fingerprint L2 norm per lesion:

| pair | rho of \|\|fp_A\|\| vs \|\|fp_B\|\| across lesions |
|---|---|
| focal ~ structural | +0.383 |
| **focal ~ functional** | **-0.555** |
| **structural ~ functional** | **-0.364** |
| functional \|\|t\|\| ~ focal | -0.372 |
| functional \|\|t\|\| ~ structural | -0.246 |
| functional \|\|z\|\| ~ functional \|\|beta\|\| | +0.884 |

This is the sharpest dissociation in the whole experiment. **Fingerprint *shape* agrees
across lenses (rho 0.56-0.79) while fingerprint *magnitude* is anti-correlated between the
functional lens and the two anatomical ones (rho -0.36 to -0.56).** A lesion with an
extreme focal/structural fingerprint tends to have a *muted* functional one, and vice
versa. Mechanistically this is expected and important: focal/structural magnitude is
largest for lesions sitting in an unusual, spatially concentrated part of the NT landscape
(so their voxel/endpoint averages are far from the map mean), whereas functional beta
magnitude is largest for lesions with a *clean, high-SNR seed timecourse* -- which is
driven by seed size and network centrality, not by NT extremity. Anything downstream that
uses "how strong is the fingerprint" as a covariate will get the opposite answer depending
on the lens.

---

## 5. Does lesion volume drive any of it?

**No -- and notably, not even the structural lens.** The concern was that the structural
lens takes a **mean over intersecting streamlines** while streamline counts vary by three
orders of magnitude (43 to 35,495) across a cohort with a 7x volume range.

Per-target correlation of the lens value with lesion volume across lesions:

| lens | median rho(value, volume) | median \|rho\| | min | max | # targets with \|rho\| > 0.5 |
|---|---|---|---|---|---|
| focal | +0.112 | 0.127 | -0.253 | +0.337 | **0 / 22** |
| **structural** | -0.069 | 0.141 | -0.278 | +0.348 | **0 / 22** |
| functional | +0.092 | 0.148 | -0.321 | +0.253 | **0 / 22** |

Not one of the 66 lens x target combinations reaches |rho| = 0.5 with volume. Consequently,
residualising volume and log-volume out of every lens value (across lesions, per target)
barely moves the across-lesion agreements -- medians go **0.544 -> 0.569** (fo~st),
**0.651 -> 0.667** (fo~fu), **0.508 -> 0.520** (st~fu). The full residualised table is
column 4-6 of §3. **The lens disagreement is not a volume artefact.**

Fingerprint *magnitude* is a different story:

| lens | rho(\|\|fp\|\|, volume) | rho(\|\|fp\|\|, n_streamlines) |
|---|---|---|
| focal | +0.051 | -0.278 |
| structural | -0.068 | **-0.317** |
| functional | +0.331 | **+0.478** |
| functional \|t\| | +0.408 | **+0.539** |

- The **structural** mean-over-streamlines convention does produce the predicted shrinkage:
  the more streamlines intersect, the more the endpoint mean regresses toward the map mean
  (rho = -0.317 with n_streamlines). The effect is on **scale**, not on **which target
  ranks first** -- which is why the per-target across-lesion correlations survive it. It is
  still a real convention artefact: `syn-11` (12,785 streamlines) has ||fp_struct|| = 0.46
  while `syn-13` (35,495 streamlines, but concentrated in one bundle) has 2.53.
- The **functional** lens shows the opposite, SNR-driven pattern: bigger, better-connected
  seeds -> larger betas and much larger t (rho = +0.54 with n_streamlines). This is the
  driver of the anti-correlated magnitudes in §4.5.

**Moderators of per-lesion lens agreement:**

| pair | rho(agreement, volume) | rho(agreement, n_streamlines) | worst lesion | best lesion |
|---|---|---|---|---|
| focal ~ structural | 0.046 | 0.202 | `syn-03` (0.065) | `syn-06` (0.983) |
| focal ~ functional | 0.330 | 0.271 | `syn-07` (0.251) | `sub-02` (0.849) |
| structural ~ functional | 0.130 | -0.084 | `syn-02` (0.021) | `syn-15` (0.924) |

The one clear failure mode is **`syn-02`, with only 43 intersecting streamlines**: its
structural fingerprint agrees with the functional one at rho = 0.02. Below a few hundred
streamlines the structural lens is estimating a 22-vector from a handful of endpoint pairs
and should be treated as unestimated.

---

## 6. Sanity: top-5 targets per lens, side by side

### `sub-01` -- tutorial, right precuneus/calcarine, 14,328 mm3, 15,738 streamlines

| rank | focal | structural | functional (beta) |
|---|---|---|---|
| 1 | 5HT1b 1.420 | GABAa 0.221 | D1 0.434 |
| 2 | GABAa 1.308 | 5HT1b 0.173 | 5HT1b 0.305 |
| 3 | 5HT2a 0.788 | 5HT2a 0.096 | 5HTT 0.284 |
| 4 | M1 0.560 | M1 0.057 | GABAa 0.268 |
| 5 | 5HTT 0.502 | 5HTT 0.047 | M1 0.248 |

Near-perfect qualitative agreement: focal and structural share the *same* five targets in
almost the same order (rho = 0.909); functional keeps four of the five and only promotes D1.
A coherent posterior-medial-cortex story -- GABAa/5HT1b/5HT2a-rich association cortex.

### `sub-02` -- tutorial, left cerebellum, 11,224 mm3, 12,127 streamlines

| rank | focal | structural | functional (beta) |
|---|---|---|---|
| 1 | A4B2 0.835 | 5HTT 0.005 | A4B2 0.251 |
| 2 | CB1 0.345 | A4B2 -0.013 | CB1 0.148 |
| 3 | FDOPA 0.076 | 5HT1b -0.081 | FDOPA 0.105 |
| 4 | VAChT -0.292 | DAT -0.104 | VAChT 0.102 |
| 5 | DAT -0.312 | 5HT4 -0.117 | MOR 0.081 |

The instructive case. **Focal and functional agree almost exactly** (rho = 0.849; identical
top-3, A4B2/CB1/FDOPA -- the correct cerebellar signature) while **structural collapses**
(rho = 0.359 vs focal). The reason is mechanistic, not a bug: the cerebellum's streamline
endpoints land largely in brainstem/thalamus and contralateral cerebellum, i.e. in
*different* NT territory from the lesion itself, and the structural values are all near
zero (max 0.005) -- the endpoint distribution is diffuse enough that the mean is
essentially the map mean. **The structural lens is not measuring "where the lesion is"; it
is measuring "where the lesion's tracts end", and for a cerebellar lesion those are not the
same place.** This is exactly the intended complementarity, and it is the single clearest
demonstration in this cohort that the lenses are not interchangeable.

### `sub-03` -- tutorial, right superior temporal, 7,664 mm3, 7,669 streamlines

| rank | focal | structural | functional (beta) |
|---|---|---|---|
| 1 | 5HT2a 0.910 | 5HT2a 0.569 | 5HT2a 0.659 |
| 2 | 5HT1a 0.770 | mGluR5 0.436 | mGluR5 0.622 |
| 3 | CB1 0.691 | M1 0.393 | M1 0.495 |
| 4 | mGluR5 0.652 | 5HT1a 0.392 | GABAa 0.495 |
| 5 | 5HT6 0.558 | GABAa 0.386 | D1 0.432 |

All three name **5HT2a** first. Structural and functional are nearly identical in rank
order (5HT2a/mGluR5/M1/...). A single consistent lateral-temporal serotonergic story,
delivered three ways -- the best-case scenario for the pipeline.

### `syn-13` -- synthetic, 5,912 mm3, 35,495 streamlines (densest bundle in the cohort)

| rank | focal | structural | functional (beta) |
|---|---|---|---|
| 1 | NET 0.850 | NET 0.545 | NET 0.588 |
| 2 | KOR 0.471 | VAChT 0.080 | A4B2 0.329 |
| 3 | VAChT 0.016 | KOR -0.010 | KOR 0.326 |
| 4 | A4B2 -0.090 | 5HTT -0.084 | VAChT 0.247 |
| 5 | H3 -0.271 | H3 -0.092 | NMDA 0.196 |

Unanimous on NET; the remaining ranks are a permutation of the same set.

### `syn-02` -- synthetic, 4,696 mm3, **43 streamlines** (structural-lens failure case)

| rank | focal | structural | functional (beta) |
|---|---|---|---|
| 1 | 5HTT 0.982 | DAT 0.221 | GABAa5 0.258 |
| 2 | H3 0.794 | 5HTT 0.190 | MOR 0.184 |
| 3 | GABAa5 0.649 | FDOPA 0.123 | H3 0.171 |
| 4 | FDOPA 0.391 | D1 0.075 | 5HTT 0.146 |
| 5 | MOR 0.253 | H3 0.065 | NMDA 0.097 |

Three different stories. With 43 streamlines the structural fingerprint is an estimate from
86 endpoints; it should not be trusted, and the pipeline currently reports it without
qualification (see §8).

**Overall qualitative verdict:** when a lesion sits in cortex with a bundle that stays in
cortex (`sub-01`, `sub-03`, `syn-13`), the three lenses tell one anatomical story with
minor re-ordering. When the lesion's tracts leave its own NT neighbourhood (`sub-02`,
cerebellum) or are barely sampled (`syn-02`), they tell different -- and individually
defensible -- stories.

---

## 7. Verdict

### (a) Redundant or complementary? Quantitatively: **complementary, with a large shared core.**

- Shared: **72-81% of fingerprint variance lies on one common axis** (per-lesion PCA PC1
  81.4%, pooled 72.0%). Within-lesion Spearman 0.56-0.79. Cross-lens identification is
  30-61% hit@1 against a 4.3% chance rate.
- Distinct: **each lens retains 48-57% variance unexplained by the other two**
  (focal 48.3%, structural 47.9%, **functional 56.5%**). PC2+PC3 hold 21-28%. Cross-lens
  identification never exceeds 61%, so **39-70% of lesions have their nearest cross-lens
  neighbour in another lesion**. Top-1 target agreement is only 30-52%: **for roughly half
  the lesions the three lenses would name a different single strongest target.**
- The disagreement is **not** a monotone reparameterisation: the paired per-lesion
  (Spearman - Pearson) difference has a negative median for all three pairs, so it is not
  removable by rescaling.

They are **not redundant**. Nor are they independent. They are three correlated views with
a substantial shared core and a real, non-noise disagreement.

### (b) Which pairs agree most/least, and why

1. **focal ~ structural is the most redundant pair** -- highest within-lesion agreement
   (rho 0.79 raw / 0.76 demeaned), highest top-1 (43-52%), highest cross-lens hit@1 (57-61%),
   highest partial correlation once the third lens is removed (0.493 vs 0.326/0.338). PC2
   loads them together (-0.40 / -0.35) against the functional lens (+0.77). Mechanistically
   this is expected: **both are unweighted spatial averages of the same static maps** --
   focal over lesion voxels, structural over the endpoint voxels of streamlines passing
   through those same voxels. Since a large share of streamlines that intersect a cortical
   lesion terminate near it (U-fibres, local association bundles), the two averaging
   footprints overlap heavily. They differ only where the tracts leave the lesion's own NT
   territory -- which is exactly `sub-02` (cerebellum, rho collapses to 0.359) and the
   `M1`/`GABAa` targets (fo~st 0.35/0.38).
2. **structural ~ functional is the least-agreeing pair** -- within-lesion 0.62/0.56, top-1
   30%, cross-lens hit@1 only 30-43%, per-target across-lesion median 0.508 with several
   near-zero targets (`DAT` 0.165, `NMDA` -0.129). These two lenses share *nothing* in
   their computation: one is a static endpoint-density average of structural streamlines,
   the other a subject-level temporal regression of BOLD. They inherit two different and
   only partially overlapping notions of "connected". They are also the two most
   estimation-noisy lenses (structural via streamline count, functional via 100-subject
   sampling), so their independent noise compounds.
3. **focal ~ functional flips depending on the question.** Within lesion (shape of one
   lesion's fingerprint) it is middling (0.65/0.62). But **across lesions, per target, it is
   the strongest pair** (median rho 0.651, vs 0.544 focal~structural and 0.508
   structural~functional), and it is the pair that survives volume residualisation best.
   Interpretation: a lesion's *local* NT composition predicts its *temporal coupling*
   profile well (functional connectivity is strongly spatially organised and NT gradients
   are smooth), whereas the endpoint-density lens introduces a genuinely different sampling
   of the brain. So **structural is the odd one out across lesions, and functional is the
   odd one out within a lesion.**

### (c) Does lesion volume drive any of it? **No.**

Zero of 66 lens x target combinations correlate with volume at |rho| > 0.5 (median |rho|
0.13-0.15 per lens). Residualising volume and log-volume changes the across-lesion
agreement medians by at most +0.025. The mean-over-streamlines convention *does* shrink the
structural fingerprint's **magnitude** as streamline count grows (rho = -0.317), and the
functional lens's magnitude *grows* with streamline count and volume (rho = +0.478 beta,
+0.539 for t) -- so **the two effects push in opposite directions and, combined, produce the
strongly anti-correlated magnitude ranking in §4.5 (focal~functional rho = -0.555).**
Shape is safe from volume; scale is not comparable across lenses.

### (d) Practical guidance

**If a user can run only one lens: run the functional lens** -- it carries the most
information the others cannot supply (56.5% unique vs 48% for either anatomical lens), it
is the sole loader on PC2 (the 15-16% axis the consensus misses), and it is robust to the
two failure modes that break the others (it is provably invariant to the reference-map
normalization domain, and it does not depend on streamline sampling). Caveats: it is by far
the most expensive (a full connectome pass) and its *magnitude* is SNR-driven, so use its
shape, not its norm.

**If the user wants the cheapest defensible answer: run focal.** It costs a masked mean, it
is the best single proxy for the consensus PC1 (it loads 0.587, essentially tied with the
others), and its top-1 target agrees with the structural lens in 43-52% of lesions and with
the functional lens in 35-43% -- i.e. focal alone recovers most of what structural would
have told you.

**Do not run structural alone.** It is the most redundant with focal (partial r 0.493 after
removing the functional lens -- the highest of any pair) *and* the most fragile
(`syn-02`, 43 streamlines, agrees with functional at rho = 0.02; `sub-02`'s cerebellar
fingerprint is uniformly near zero). Its value is as a *contrast* to focal -- the difference
"where the lesion is" vs "where its tracts end" is real and interpretable (§6, `sub-02`) --
not as a standalone readout.

**Does combining lenses add value downstream? Yes, and the gain is not marginal.**

- Concatenating the three 22-vectors gives ~2.5 effective dimensions of lens-space rather
  than 1 (pooled PCA 72 / 16 / 12%); every lens contributes ~48-57% unique variance; and
  every pairwise partial correlation controlling for the third lens stays at 0.33-0.49, so
  no lens is a redundant mediator.
- The best-value pair is **focal + functional**: cheapest possible anatomical lens plus the
  most-unique lens, and the pair with the largest orthogonal component in the magnitude
  domain (rho = -0.555, so their norms enter an outcome model as near-independent
  covariates). Adding structural on top buys the smallest increment (it is the pair member
  most predictable from the others).
- Concrete downstream warning: **do not average or sum fingerprints across lenses without
  per-lens standardisation.** Their magnitudes are on incomparable scales and rank lesions
  in *opposite* orders (§4.5). Z-score each lens's fingerprint within lesion before
  concatenating.

### (e) Two issues worth raising against the pipeline

1. **The structural lens reports an unqualified fingerprint at any streamline count.**
   `syn-02` (43 streamlines) produces a fully populated 22-vector indistinguishable in the
   output from `syn-13`'s (35,495 streamlines). `n_streamlines` *is* recorded in the
   `ParcelData` metadata, so the information is there -- but a low-count warning (or an SE
   per target from the across-streamline spread, which is free) would prevent the obvious
   misuse. The zero-streamline case is already handled (all-zeros, n = 0); the near-zero
   case is not.
2. **Cross-lens magnitude is not comparable and the API does not say so.** A user who
   concatenates `fingerprint_<set>_focal`, `_structural` and `_functional` into one feature
   vector gets features whose norms are anti-correlated across lesions. This deserves a
   sentence in the `Fingerprint` docstring.

---

## Files

| file | contents |
|---|---|
| `build_set.py`, `build_struct.py` | fresh `normalize="common-support"` voxel set + structural product; reproduction check vs cached `voxcz` |
| `run_focal_struct.py` | focal + structural via the real `Fingerprint` class at `649ac22` |
| `extract_functional.py` | functional arm reused from the v2 cache (with the invariance justification) |
| `analyze.py`, `addendum.py` | all analyses |
| `focal_raw.json`, `structural_raw.json`, `functional_raw.json`, `functional_stats.json` | the three fingerprints (+ t/z/p/n) per lesion |
| `structural_counts.json` | intersecting-streamline count per lesion |
| `within_lesion_summary.tsv`, `per_lesion_agreement.tsv` | §2 |
| `across_lesion_per_target.tsv`, `across_lesion_per_target_volresid.tsv` | §3, §5 |
| `pca_per_lesion.tsv`, `pc_loadings.tsv`, `incremental.tsv`, `partial.tsv`, `carrier.tsv` | §4 |
| `shrinkage.tsv`, `shrinkage_stat.json`, `moderators.tsv` | §5 |
| `summary.json`, `set_check.json` | all headline numbers, machine-readable |
