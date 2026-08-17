# `ntf` functional lens: MARGINAL (old, `010-nt-mapping`) vs JOINT (new, `013-fingerprint`) stage-2 estimator

Run **2026-08-17** on branch `013-fingerprint` at commit `fc5ada5`
("feat(ntf): store raw endpoint values for combination-rule flexibility").
**Nothing in the repo was modified or committed by this experiment**; all lacuna
machinery was called read-only. Artefacts lived in a scratch directory
(`estimator_headtohead/`, see the file list at the bottom) and are not preserved in
the repository — this file is the record.

Unlike the other five validation experiments on this branch, which use a **100-subject**
GSP1000 subsample and a 23-lesion cohort, this one runs on the **full 1000-subject**
GSP1000 connectome and a single real lesion (tutorial `sub-01`).

**What is real and what is synthetic.** Sections 0, 1 and 2 are entirely real data — the
real lesion, the real 1000-subject connectome, the real bundled 22-target stage-1
product. Section 3 (and only section 3) plants a **synthetic** seed timecourse on top of
the **real** stage-1 reference timeseries in order to create known ground truth; it is
labelled inline where it begins.

Head-to-head on **identical inputs**. Method contrast isolated from the cohort
confound that affected the two published radar plots.

- **Lesion**: sub-01 `acuteinfarct`, MNI152NLin6Asym. 1791 lesion voxels inside the
  GSP1000 connectome mask. The prepared mask at
  `/tmp/outputs_ntf/sub-01/ses-01/anat/sub-01_ses-01_label-acuteinfarct_space-MNI152NLin6Asym_mask.nii.gz`
  and the raw BIDS mask at `/tmp/tutorial_bids/sub-01/ses-01/anat/...` yield **identical**
  connectome voxel-index sets (verified, `identical=True`), so mask provenance is not a factor.
- **Connectome**: `/tmp/gsp1000_data/processed` — **all 1000 subjects** (20 chunks x 50).
  No subsetting was needed; the full pass took ~9 min (27 s/chunk).
- **Stage-1 reference timeseries**: `/tmp/refmaps/sets/nt/functional_timeseries.h5`,
  shape `(1000, 120, 22)`, `method=stage1_ols`, built 2026-08-17. Not rebuilt.
- **Same 1000 subjects, same seed timecourses, same stage-1 product for both estimators.**

Machinery reused from the repo (read-only, nothing modified):
`Fingerprint._lesion_voxel_indices`, `read_mask_info`, `list_connectome_batch_files`,
`read_batch_timeseries`, `subject_key`, `extract_lesion_timeseries_batch`,
`score_functional_temporal`, `load_functional_product`.

---

## 0. Validation of the joint reimplementation — EXACT

Recomputed joint estimator vs the shipped
`sub-01_ses-01_label-acuteinfarct_method-ntf_refmap-nt_lens-functional_desc-temporal_fingerprint.tsv`:

| quantity | max abs difference |
|---|---|
| beta_mean (22 targets) | **0.0** |
| t (22 targets) | **0.0** |

Bit-identical across all 22 targets and both statistics. The pipeline is reproduced
exactly, so every downstream number below is on the same footing.

---

## 1. Head-to-head table (n = 1000 connectome subjects)

`fp_marginal[j]` = mean over subjects of `arctanh(pearson(seed_s, ref_ts_s[:, j]))` (OLD).
`fp_joint[j]` = mean over subjects of the partial beta from the joint OLS (NEW).
Ranks are **signed**, rank 1 = most positive.

| target | fp_marginal | rank | fp_joint | rank | rank change | sign agreement |
|---|---|---|---|---|---|---|
| 5HTT | +0.7600 | 1 | +0.2853 | 4 | +3 | yes |
| GABAa | +0.7061 | 2 | +0.2864 | 3 | +1 | yes |
| NMDA | +0.2308 | 3 | -0.0639 | 16 | +13 | **FLIP** |
| GABAa5 | +0.1890 | 4 | -0.1050 | 18 | +14 | **FLIP** |
| 5HT6 | +0.1820 | 5 | +0.1089 | 7 | +2 | yes |
| D1 | +0.1743 | 6 | +0.4189 | 1 | -5 | yes |
| M1 | +0.1051 | 7 | +0.2400 | 5 | -2 | yes |
| A4B2 | +0.0240 | 8 | -0.0904 | 17 | +9 | **FLIP** |
| FDOPA | +0.0132 | 9 | +0.0249 | 13 | +4 | yes |
| 5HT1b | +0.0014 | 10 | +0.3260 | 2 | -8 | yes |
| mGluR5 | +0.0007 | 11 | +0.1971 | 6 | -5 | yes |
| NET | -0.0658 | 12 | +0.0637 | 10 | -2 | **FLIP** |
| D23 | -0.0955 | 13 | +0.0532 | 11 | -2 | **FLIP** |
| 5HT4 | -0.1414 | 14 | -0.0373 | 15 | +1 | yes |
| VAChT | -0.1993 | 15 | +0.0910 | 8 | -7 | **FLIP** |
| 5HT2a | -0.2399 | 16 | +0.0762 | 9 | -7 | **FLIP** |
| H3 | -0.2651 | 17 | +0.0001 | 14 | -3 | **FLIP** |
| KOR | -0.2823 | 18 | -0.1589 | 19 | +1 | yes |
| DAT | -0.2897 | 19 | +0.0332 | 12 | -7 | **FLIP** |
| CB1 | -0.3278 | 20 | -0.2100 | 21 | +1 | yes |
| 5HT1a | -0.5298 | 21 | -0.1666 | 20 | -1 | yes |
| MOR | -0.6710 | 22 | -0.2807 | 22 | +0 | yes |

### Agreement statistics

| statistic | value |
|---|---|
| Pearson r (signed values) | **0.6635** (p = 7.6e-4) |
| Spearman rho (signed values) | **0.5697** (p = 5.6e-3) |
| Pearson r (absolute magnitudes) | 0.3806 |
| Spearman rho (absolute magnitudes) | 0.4023 |
| **targets that change sign** | **9 / 22 (41%)** |
| targets moving > 5 rank positions (signed rank) | **7 / 22** |
| targets moving > 5 rank positions (magnitude rank) | 8 / 22 |
| largest single rank change | 14 (GABAa5: 4 -> 18) |
| top-1 target (signed) | marginal **5HTT** vs joint **D1** |
| top-1 target (by magnitude) | marginal **5HTT** vs joint **D1** |
| targets significant at Bonferroni 0.05/22 | marginal 22/22, joint 21/22 |

**The two estimators disagree substantially.** They share only ~44% of variance
(r² = 0.44), 41% of targets flip sign, and the headline "top hit" is a different
neurotransmitter. The published radar-plot difference is therefore **not** purely a
cohort artefact — the method change alone is enough to reshape the fingerprint.

---

## 2. Stage-2 design-matrix collinearity (previously unmeasured)

The project's existing `vif` / `condition_number` on the functional product
(`_check_stage1_collinearity` in `src/lacuna/refmaps/products.py`) describe the
**stage-1 voxel-space** design (22 maps x 96,961 common-support voxels). The
**stage-2** design — the 22 stage-1 reference *timeseries*, `120 x 22` per subject,
which is what the joint OLS actually inverts — was never measured. It is far worse.

Computed per connectome subject on the exact stage-2 design (column-standardized,
intercept excluded as it is orthogonal after centring), summarized over n = 1000:

| statistic | stage 2 (this measurement) | stage 1 (shipped metadata) | iid-Gaussian null (120x22, 1000 draws) |
|---|---|---|---|
| correlation-matrix condition number, mean | **2254.7** | 337.7 | 5.0 |
| condition number, median | 1999.5 | — | 5.0 |
| condition number, 5th–95th pct | 927.1 – 4473.2 | — | ~4–6 |
| condition number, min / max | 512.1 / 10177.8 | — | — |
| **max VIF, mean** | **107.13** | 29.20 | 1.38 |
| max VIF, median | 93.86 | — | 1.37 |
| max VIF, min / max | 24.43 / 514.02 | — | — |

The null column is the key calibration: sampling noise alone in a `120 x 22` design
produces condition number ~5 and max VIF ~1.4. The observed 2255 / 107 is **~450x and
~78x** the null. This is genuine collinearity, not small-sample noise.

Per-target stage-2 VIF (mean over subjects), against the shipped stage-1 VIF:

| target | stage-2 VIF (mean) | stage-2 VIF (median) | stage-1 VIF (shipped) |
|---|---|---|---|
| D23 | 81.7 | 71.1 | 29.20 |
| D1 | 80.1 | 69.0 | 18.45 |
| FDOPA | 78.0 | 67.5 | 27.25 |
| M1 | 62.8 | 55.5 | 10.72 |
| VAChT | 38.7 | 32.7 | 13.99 |
| MOR | 33.8 | 28.9 | 5.44 |
| GABAa | 32.2 | 27.1 | 7.12 |
| mGluR5 | 27.9 | 24.7 | 5.53 |
| 5HTT | 27.1 | 23.2 | 5.61 |
| KOR | 23.1 | 20.3 | 3.37 |
| 5HT6 | 21.5 | 18.3 | 7.29 |
| GABAa5 | 21.1 | 18.9 | 4.99 |
| A4B2 | 20.5 | 17.6 | 4.39 |
| 5HT2a | 18.3 | 15.7 | 10.41 |
| NET | 17.2 | 14.5 | 2.57 |
| NMDA | 14.4 | 12.9 | 2.30 |
| 5HT1a | 14.3 | 12.6 | 5.04 |
| H3 | 14.3 | 12.7 | 5.62 |
| DAT | 14.2 | 12.5 | 7.29 |
| 5HT1b | 12.5 | 11.2 | 5.08 |
| 5HT4 | 6.6 | 6.1 | 2.81 |
| CB1 | 6.6 | 5.8 | 2.21 |

**Every** target exceeds the conventional VIF > 10 threshold except 5HT4 and CB1
(both 6.6). Stage-2 VIF is uniformly higher than stage-1 VIF — roughly 2.8x on
average — so the stage-1 diagnostic the product currently stores **understates** the
collinearity the joint estimator actually faces. Which target carries the max VIF varies
by subject: D23 (284/1000 subjects), D1 (262), FDOPA (250), M1 (148), MOR (18), VAChT (16),
GABAa (14), rest <5. The dopaminergic block dominates in 80% of subjects.

### Worst-correlated target pairs

Stage 2 (mean over subjects of the per-subject correlation), top 6:

| pair | mean r | mean abs r |
|---|---|---|
| **KOR – VAChT** | **+0.661** | 0.661 |
| GABAa – MOR | -0.597 | 0.597 |
| 5HT1a – MOR | +0.585 | 0.585 |
| D1 – D23 | -0.563 | 0.563 |
| A4B2 – VAChT | -0.552 | 0.552 |
| KOR – NMDA | -0.537 | 0.537 |

Worst stage-2 pair: **KOR vs VAChT, mean r = +0.661**.
Mean |off-diagonal r|: stage 2 = 0.269, stage 1 = 0.351.

Stage 1 (voxel space, recomputed over the 96,961-voxel common support), top 5:

| pair | r |
|---|---|
| **D23 – FDOPA** | **+0.9456** (matches the quoted 0.946 — verified) |
| D23 – VAChT | +0.9193 |
| D1 – FDOPA | +0.9160 |
| FDOPA – VAChT | +0.8979 |
| D1 – D23 | +0.8941 |

**Important**: stage 1 does not transfer to stage 2 pairwise. D23–FDOPA is r = +0.946
in voxel space but only mean r = **-0.226** (mean |r| = 0.266, 5th–95th pct
-0.574 to +0.151) in stage-2 timeseries space — the stage-1 joint regression
partially decorrelates the pair, and can flip its sign. Yet the *multivariate*
conditioning gets worse (cond 338 -> 2255), because collinearity redistributes
into higher-order directions rather than disappearing. **Pairwise stage-1 correlation
is not a usable proxy for stage-2 conditioning.**

**What this predicts:** with condition number ~2255 and max VIF ~107, the two
estimators *should* diverge strongly — a marginal correlation and a partial beta
answer different questions, and the gap between them scales with collinearity. The
observed r = 0.66 / 9 sign flips is exactly what a design this ill-conditioned implies.
It does not by itself say which estimator is right; section 3 does.

---

## 3. Ground truth: planted-signal adjudication

**SYNTHETIC construct, clearly labelled.** For a chosen planted target `g`, for each
of the 1000 connectome subjects `s`, using that subject's **real** stage-1 reference
timeseries:

    seed_s = z(ref_ts_s[:, g]) + noise_scale * N(0, 1)

The true generative source is exactly one target, per subject. Both estimators are
then run across subjects exactly as in section 1. Only the seed is synthetic; the
22 reference timeseries are the real ones.

Planted targets: **FDOPA** and **D23** (the highly collinear dopaminergic group,
stage-1 r = 0.946), **CB1** (lowest stage-2 VIF, 6.6), **5HT1b** (mid-range).
Two SNRs: `noise_scale = 1.0` (mean r(seed, planted) ~= 0.71) and `3.0` (~= 0.32).
"Significant" = two-sided one-sample p < 0.05/22 (Bonferroni).

| planted | noise | estimator | top-1 | planted rank | **n significant / 22** | planted value | 2nd largest | ratio planted:2nd |
|---|---|---|---|---|---|---|---|---|
| FDOPA (Dopamine) | x1.0 | **JOINT** | FDOPA | 1 | **1** | +0.7217 | D23 +0.0181 | **39.8** |
| FDOPA | x1.0 | MARGINAL | FDOPA | 1 | **21** | +0.8925 | GABAa5 +0.4051 | 2.20 |
| FDOPA | x3.0 | **JOINT** | FDOPA | 1 | **1** | +0.3321 | D23 +0.0232 | **14.3** |
| FDOPA | x3.0 | MARGINAL | FDOPA | 1 | **20** | +0.3317 | GABAa5 +0.1728 | 1.92 |
| D23 (Dopamine) | x1.0 | **JOINT** | D23 | 1 | **1** | +0.7287 | D1 +0.0161 | **45.2** |
| D23 | x1.0 | MARGINAL | D23 | 1 | **21** | +0.8931 | D1 -0.4315 | 2.07 |
| D23 | x3.0 | **JOINT** | D23 | 1 | **1** | +0.3418 | D1 +0.0208 | **16.4** |
| D23 | x3.0 | MARGINAL | D23 | 1 | **20** | +0.3327 | D1 -0.1813 | 1.83 |
| CB1 (Endocannab.) | x1.0 | **JOINT** | CB1 | 1 | **1** | +0.7101 | D23 +0.0185 | **38.3** |
| CB1 | x1.0 | MARGINAL | CB1 | 1 | **21** | +0.8988 | 5HT6 -0.3217 | 2.79 |
| CB1 | x3.0 | **JOINT** | CB1 | 1 | **1** | +0.3208 | D23 +0.0236 | **13.6** |
| CB1 | x3.0 | MARGINAL | CB1 | 1 | **19** | +0.3400 | 5HT6 -0.1389 | 2.45 |
| 5HT1b (Serotonin) | x1.0 | **JOINT** | 5HT1b | 1 | **1** | +0.7059 | D23 +0.0191 | **37.0** |
| 5HT1b | x1.0 | MARGINAL | 5HT1b | 1 | **20** | +0.8932 | M1 -0.2583 | 3.46 |
| 5HT1b | x3.0 | **JOINT** | 5HT1b | 1 | **1** | +0.3124 | D23 +0.0240 | **13.0** |
| 5HT1b | x3.0 | MARGINAL | 5HT1b | 1 | **20** | +0.3327 | M1 -0.1096 | 3.04 |

Both estimators correctly rank the planted target **1st** in every condition. The
difference is **specificity**:

- **JOINT flags exactly 1 of 22 targets in all 8 conditions** — the planted one — and
  separates it from the runner-up by a factor of **13–45x**.
- **MARGINAL flags 19–21 of 22 targets in all 8 conditions**, with off-target values
  40–50% the size of the true one (ratio 1.8–3.5x). A reader of a marginal radar plot
  would conclude the lesion implicates most of the neurotransmitter panel when
  exactly one target generated the signal.

### Controls

**(a) Pure-noise null** (SYNTHETIC seed = white noise only, no planted source, n = 1000):

| estimator | n significant / 22 (Bonf) | max abs value |
|---|---|---|
| JOINT | **0** | 0.0205 |
| MARGINAL | **0** | 0.0050 |

Neither estimator has an inflated false-positive rate per se. The marginal's 19–21
flags in the planted conditions are therefore **not** an over-powered-n artefact.

**(b) Leakage mechanism.** For each planted target, correlating the 21 off-target
estimator values against each target's mean stage-2 correlation with the planted one:

| planted | MARGINAL off-target vs stage-2 r(planted, ·) | JOINT off-target vs stage-2 r(planted, ·) | max abs off-target: marginal / joint |
|---|---|---|---|
| FDOPA | **r = 1.000**, p = 4.2e-34 | r = -0.119, p = 0.61 | 0.405 / 0.018 |
| D23 | **r = 1.000**, p = 6.8e-32 | r = -0.469, p = 0.032 | 0.432 / 0.016 |
| CB1 | **r = 1.000**, p = 5.2e-35 | r = 0.002, p = 0.99 | 0.322 / 0.019 |
| 5HT1b | **r = 1.000**, p = 3.8e-34 | r = 0.154, p = 0.50 | 0.258 / 0.019 |

The marginal estimator's off-target signal is a **perfect linear function (r = 1.000)**
of stage-2 collinearity with the true source. It is pure leakage, with zero
independent information. The joint estimator's residual off-target values are
~20x smaller and essentially uncorrelated with that leakage axis.

Concrete example: plant FDOPA, and the marginal estimator reports GABAa5 = +0.405 —
because FDOPA and GABAa5 have stage-2 mean r = +0.529. Plant D23, and it reports
D1 = -0.432 — because D1 and D23 have stage-2 mean r = -0.563. Both are entirely
spurious.

### Verdict

**The joint (NEW, `013-fingerprint`) estimator is correct; the marginal (OLD,
`010-nt-mapping`) estimator is not usable on this 22-target set.** With a stage-2
condition number of ~2255 and max VIF ~107, marginal correlations cannot distinguish
a target that drives the lesion's timecourse from one that merely correlates with the
driver. Under known ground truth the marginal estimator flags 86–95% of the panel
when 4.5% (1/22) is the truth, and its errors are exactly predictable from the design's
collinearity structure (r = 1.000). The old radar plots' broader, more "systemic"
appearance is that leakage, not signal.

**Caveat on the joint estimator.** Being right about *which* target is the source does
not make its partial betas low-variance. With max VIF ~107, a partial beta's standard
error is inflated ~sqrt(107) ~= 10x relative to an orthogonal design. That inflation is
handled here by averaging over 1000 connectome subjects (which is why the ~10-subject
cohort in the old notebook was doubly problematic), but it means the joint estimator
needs a large connectome to be stable, and that individual betas within the
dopaminergic block (D1/D23/FDOPA, VIF 78–82) remain the least identifiable of the 22.

**Recommendation.** Consider storing the stage-2 diagnostics alongside the existing
stage-1 ones on the functional product — the stage-1 numbers currently on the product
(cond 338, max VIF 29.2) understate the design the joint fit actually inverts
(cond 2255, max VIF 107) by ~7x and ~4x respectively.

---

## Files

| file | contents |
|---|---|
| `extract_seeds.py` | seed timecourse extraction, 1000 subjects, via lacuna machinery |
| `stage2_design.py` | stage-2 condition number / VIF per subject |
| `stage2_design2.py` | stage-2 mean-abs pairwise r + stage-1 voxel-space r |
| `compare.py` | both estimators + validation vs shipped TSV |
| `planted.py` | planted-signal ground truth (4 targets x 2 SNRs) |
| `planted_controls.py` | pure-noise null + leakage-vs-collinearity |
| `seeds.npz`, `per_subject.npz`, `stage2_design.npz` | intermediates |
| `compare.json`, `stage2_design.json`, `stage2_design2.json`, `planted.json`, `planted_controls.json`, `null_design.json` | all numbers |

Environment: `/home/marvin/mount/hdd8tb/CSI_MVCI/lacuna/.venv/bin/python`, lacuna 0.1.1.dev75.
Nothing in the lacuna repo was modified.
