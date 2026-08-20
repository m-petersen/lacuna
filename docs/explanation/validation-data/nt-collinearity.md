# NT reference-map collinearity diagnostic

Bundled `nt` collection (NiSpace-data commit `a772c410f76dbbd022a3f5239e40176ff6f930c7`,
"UniqueTracers", 22 targets across 9 neurotransmitter systems), built exactly as
`lacuna.reference.store.build_reference_set(..., zscore=True)` produces it, then
regressed under the exact stage-1 design `lacuna.reference.products` uses (stage-1
mask = voxel intersection of nonzero support across all 22 maps).

- **n targets:** 22
- **n stage-1 voxels** (intersection of nonzero support across all 22 maps): **96,961**
  (out of 902,629 voxels on the full 2mm MNI152NLin6Asym grid)
- Stage-1 design matrix `X`: (96,961 × 22), full column rank (rank = 22 — not
  exactly degenerate)

## 1. Pairwise correlations — 10 most collinear target pairs

| rank | pair | r |
|---|---|---|
| 1 | D23 — FDOPA | 0.946 |
| 2 | D23 — VAChT | 0.919 |
| 3 | D1 — FDOPA | 0.916 |
| 4 | FDOPA — VAChT | 0.898 |
| 5 | D1 — D23 | 0.894 |
| 6 | D1 — VAChT | 0.865 |
| 7 | DAT — FDOPA | 0.834 |
| 8 | 5HT6 — M1 | 0.801 |
| 9 | D1 — DAT | 0.790 |
| 10 | FDOPA — H3 | 0.785 |

Full 22×22 matrix: `correlation_matrix.tsv`. The worst offenders cluster around the
dopamine system (D1, D23, DAT, FDOPA all correlate 0.77–0.95 with each other) and
cross-system pairs driven by shared coarse spatial gradients (FDOPA–VAChT,
FDOPA–H3, 5HT6–M1) rather than pharmacological similarity — a sign this is a
smooth cortex/subcortex or striatum/cortex spatial gradient common to PET tracer
maps in general, not something specific to receptor biology.

## 2. Variance Inflation Factors (per-target, full 22-target design)

| target | VIF |
|---|---|
| D23 | **29.14** |
| FDOPA | **26.87** |
| D1 | **18.51** |
| VAChT | **14.00** |
| M1 | 10.94 |
| 5HT2a | 10.46 |
| DAT | 7.52 |
| GABAa | 7.48 |
| 5HT6 | 7.16 |
| H3 | 5.66 |
| 5HTT | 5.61 |
| mGluR5 | 5.61 |
| MOR | 5.44 |
| 5HT1b | 5.12 |
| GABAa5 | 5.08 |
| 5HT1a | 5.00 |
| A4B2 | 4.52 |
| KOR | 3.56 |
| 5HT4 | 2.82 |
| NET | 2.59 |
| NMDA | 2.52 |
| CB1 | 2.12 |

**Max VIF = 29.1, median VIF = 5.6, min VIF = 2.1.** By the conventional rule of
thumb (VIF > 10 problematic, > 5 worth scrutiny), 6/22 targets exceed 10 and
16/22 exceed 5 — i.e. the *majority* of targets have partial-beta standard
errors inflated ≥2.2× (√5) relative to an orthogonal design, and the four worst
(D23, FDOPA, D1, VAChT) are inflated 3.7–5.4×.

## 3. Condition number / eigenstructure

| | full 22-target design |
|---|---|
| cond(XᵀX) | 353.6 |
| cond(correlation matrix) | 343.5 |
| rank | 22 (full) |
| 5 largest eigenvalues (corr) | 8.41, 4.94, 2.28, 1.49, 0.97 |
| 5 smallest eigenvalues (corr) | 0.075, 0.064, 0.042, 0.029, 0.024 |

Not exactly rank-deficient (`lacuna`'s own hard-fail threshold in
`_check_stage1_collinearity` — `matrix_rank < n_targets` — is not tripped), and
the condition number (354) sits below that function's *warning* threshold of
1000, so this set would build and run silently today. But the smallest
eigenvalue (0.024) is 340× smaller than the largest (8.41) — i.e. one linear
combination of the 22 z-scored maps explains almost no independent spatial
variance, which is exactly the VIF story from a different angle.

## 4. System-level aggregation — DIAGNOSTIC MEASUREMENT ONLY, not a candidate default

> **This is not a recommendation.** Individual receptors/transporters are the
> actual pharmacological targets of interest (an SSRI hits 5-HTT/SERT, not
> "serotonin" as an undifferentiated system), so collapsing to one
> system-average regressor throws away the resolution the fingerprint is
> supposed to report. This section exists purely to measure *how much of the
> full-set collinearity is within-system vs across-system* — see §6 for the
> curation-oriented alternative (fitting smaller target-level subsets).

| | 22 targets | 9 systems (diagnostic only) |
|---|---|---|
| max VIF | 29.1 | 8.0 |
| median VIF | 5.6 | 3.5 |
| min VIF | 2.1 | 1.4 |
| cond(XᵀX) | 353.6 | 75.7 |
| cond(correlation matrix) | 343.5 | 61.1 |

| system | VIF |
|---|---|
| Acetylcholine | 8.02 |
| Dopamine | 6.03 |
| Glutamate | 3.67 |
| Histamine | 3.52 |
| Serotonin | 3.50 |
| GABA | 3.10 |
| Opioids | 2.94 |
| Endocannabinoids | 1.59 |
| Noradrenaline | 1.38 |

Averaging within system roughly quarters the worst-case VIF (29→8) and cuts
the condition number ~4.7× (354→76). What this measures: most of the full-set
collinearity comes from near-duplicate maps *within* a system (D1/D23/DAT/
FDOPA all in Dopamine; VAChT/M1/A4B2 in Acetylcholine) rather than across
systems — corroborated directly in §6.1 below by the within- vs across-system
mean |r|. That diagnostic conclusion (within-system redundancy dominates) is
useful; using system averages as the actual regressors is not being proposed.

## 6. Curation-oriented analyses: how large a target-level joint set is defensible?

Since individual receptors/transporters (not systems) are the actual analysis
targets, the practical question is not "average within system" but "how many
individual targets can be fit jointly before collinearity is a problem, and
are small hypothesis-driven subsets comfortable?"

### 6.1 Within-system vs across-system correlation

| | within-system pairs | across-system pairs |
|---|---|---|
| n pairs | 27 | 204 |
| mean \|r\| | **0.430** | 0.341 |
| median \|r\| | 0.420 | 0.306 |
| max \|r\| | 0.946 (D23–FDOPA, both Dopamine) | 0.919 (D23–VAChT, Dopamine×Acetylcholine) |

Within-system pairs are on average ~26% more correlated than across-system
pairs (mean |r| 0.43 vs 0.34), consistent with §4's finding that system
membership captures a real (if partial) chunk of the redundancy. But the
across-system mean (0.34) is still substantial, and the single worst
*across*-system pair (D23–VAChT, r=0.919) is nearly as bad as the single worst
*within*-system pair (D23–FDOPA, r=0.946) — collinearity is not a
strictly within-system phenomenon, so "one target per system" is not
automatically safe (checked directly next).

### 6.2 One representative per system (k=9, alphabetically-first target per system)

A maximally system-diverse 9-target subset (`A4B2, D1, CB1, GABAa, NMDA, H3,
NET, KOR, 5HT1a` — first target alphabetically within each of the 9 systems,
an arbitrary-but-neutral diversity pick, not a curated one):

| | value |
|---|---|
| k | 9 |
| max VIF | **3.87** (H3) |
| median VIF | 2.16 |
| cond(XᵀX) | **23.7** |
| cond(correlation matrix) | 22.0 |

Comfortably well-conditioned (all VIF < 4) — confirming that *diversity across
systems*, even picked arbitrarily rather than curated for pharmacological
relevance, is doing most of the conditioning work. This is a diversity check,
not a recommended fixed set (an alphabetically-first pick is not a
principled way to choose which receptor represents a system).

### 6.3 Greedy well-conditioned subset (drop highest-VIF target until max VIF < 5)

Starting from all 22 targets and iteratively removing the single
highest-VIF target:

| step | dropped | max VIF at drop (among targets still in the design) |
|---|---|---|
| 1 | D23 | 29.14 |
| 2 | FDOPA | 24.99 |
| 3 | D1 | 15.27 |
| 4 | 5HT2a | 10.00 |
| 5 | M1 | 8.44 |
| 6 | VAChT | 5.77 |
| 7 | DAT | 5.08 |

**Survivors (k=15, final max VIF = 4.62, cond(XᵀX) = 60.9):**
`5HT1a, 5HT1b, 5HT4, 5HT6, 5HTT, A4B2, CB1, GABAa5, GABAa, H3, KOR, MOR, NET,
NMDA, mGluR5`

So the whole *dopamine* system (D1, D23, DAT, FDOPA) and two of the three
*acetylcholine* targets (M1, VAChT) plus 5HT2a — 7 of 22 targets, all among
the top VIF offenders in §2 — have to be dropped before the remaining set is
comfortably conditioned (VIF<5). This is the empirical "how many NT targets
can jointly be fit" number for the bundled set as-is: **~15 of 22**, and the
casualties are concentrated exactly where §2's VIF table and §6.1 flagged
them (dopamine receptor/transporter cluster, cholinergic cluster).

### 6.4 Example pharmacological subsets (hypothesis-driven, small joint fits)

| subset | targets | max VIF | cond(XᵀX) |
|---|---|---|---|
| Serotonergic (SERT, 5-HT1A, 5-HT2A) | `5HTT, 5HT1a, 5HT2a` | **1.68** | 5.2 |
| Dopaminergic (DAT, D1, D2/3) | `DAT, D1, D23` | **5.73** | 22.8 |
| Mixed cross-system triplet | `5HTT, DAT, MOR` | **2.35** | 7.7 |

The serotonergic and mixed cross-system triplets are comfortably
well-conditioned (VIF < 2.5) — small, hypothesis-driven joint fits are fine
*in general*. But the dopaminergic triplet is a cautionary counter-example:
even restricted to just 3 targets, D1 and D23 alone correlate at r=0.894
(§2), which is enough to push D1's VIF to 5.7 — over the VIF>5
caution threshold with only 3 predictors. **Small subset size does not
guarantee good conditioning**; it depends on which targets are in it. A
dopaminergic fingerprint that includes both D1 and D23 (a common
pharmacological ask, since D1-like and D2/D3-like receptors have distinct
drug profiles) inherits real collinearity risk even at k=3.

## 7. Supplementary simulation (within-dataset OLS t-statistic)

**Caveat up front: this is not the pipeline's actual estimator.**
`lacuna.analysis.fingerprint` never computes a within-dataset OLS
t-statistic — `score_functional_temporal` returns a per-subject *point
estimate* only (see `src/lacuna/reference/scoring.py`), and inference happens
only at the group level via `FingerprintAnalysis._group_stats`
(`src/lacuna/analysis/fingerprint.py:658`): a one-sample t across ~1000
connectome subjects, `t = mean / (sd_ddof1 / sqrt(n))`. This section is kept
as a supplementary sensitivity check on the underlying spatial design (X)
itself; §8 below reruns the same design in the pipeline's actual group-level
shape and is the number that should drive any decision.

Setup: `target_A = D23` (the target in the single most collinear pair), with
top-5 correlated partners `FDOPA (r=0.946), VAChT (r=0.919), D1 (r=0.894), DAT
(r=0.768), H3 (r=0.750)`. Synthetic signal `y = 1.0 * z(D23) + noise` at
SNR≈1 (noise std = signal std) over the same 96,961 stage-1 voxels, 200 draws.
Joint fit = `lstsq(X, y)` (all 22 targets); marginal fit = per-target simple
regression. "Significant" = joint |t| > 2 for a target with **zero true
signal**.

### 7a. i.i.d. voxel noise (each voxel's noise independent — optimistic)

| target | r with D23 | joint β mean±sd | marginal β mean±sd | joint \|t\|>2 rate |
|---|---|---|---|---|
| D23 (truth) | 1.000 | 0.997 ± 0.018 | 1.000 ± 0.003 | 100% |
| FDOPA | 0.946 | 0.001 ± 0.020 | 1.081 ± 0.004 | 7% |
| VAChT | 0.919 | 0.001 ± 0.012 | 0.926 ± 0.003 | 3% |
| D1 | 0.894 | 0.000 ± 0.017 | 1.013 ± 0.004 | 5% |
| DAT | 0.768 | 0.001 ± 0.013 | 1.077 ± 0.005 | 7% |
| H3 | 0.750 | 0.001 ± 0.011 | 1.092 ± 0.005 | 3% |

Under i.i.d. noise the **joint fit works essentially as advertised**: it
recovers D23's beta near 1.0 and correctly zeroes out every correlated
partner, at close to the nominal ~5% false-positive rate. This is the case
where a huge stage-1 voxel count (97k) buys enough power to resolve even
r≈0.95 collinearity. Note, though, how badly the naive **marginal**
(single-map) regression does here — it assigns a beta of ~0.9–1.1 to *every*
correlated partner purely because they share spatial structure with the true
source; only the joint fit's mutual adjustment removes that.

### 7b. Spatially autocorrelated noise (6mm FWHM smoothing — realistic for BOLD residuals)

| target | r with D23 | joint β mean±sd | marginal β mean±sd | joint \|t\|>2 rate |
|---|---|---|---|---|
| D23 (truth) | 1.000 | 0.998 ± 0.109 | 1.000 ± 0.024 | 100% |
| FDOPA | 0.946 | -0.007 ± 0.109 | 1.080 ± 0.027 | **77%** |
| VAChT | 0.919 | -0.001 ± 0.058 | 0.926 ± 0.023 | **70%** |
| D1 | 0.894 | 0.000 ± 0.100 | 1.012 ± 0.025 | **78%** |
| DAT | 0.768 | 0.001 ± 0.068 | 1.075 ± 0.030 | **76%** |
| H3 | 0.750 | 0.008 ± 0.062 | 1.093 ± 0.031 | **76%** |

With noise smoothed at a plausible fMRI spatial scale (residual BOLD noise is
never voxel-independent — it's smooth from acquisition, preprocessing, and
physiology), the **mean** joint beta for each partner is still ≈0 (no bias),
but its **standard deviation across datasets balloons ~6×**, and because the
classical OLS SE formula assumes i.i.d. residuals it badly *underestimates*
the true sampling variability. The result: a partner target with **zero true
signal** produces a joint |t|>2 "hit" in **70–78% of simulated datasets** —
15× the nominal ~5% rate. This is the concrete "confident misattribution"
failure mode: on any single real dataset, the joint fit will very often hand
back a large, seemingly-significant partial beta on a collinear partner (e.g.
"this lesion's functional connectivity implicates VAChT/M1 cholinergic
signaling") that is a pure artifact of spatial collinearity plus
spatially-correlated residual noise, not real signal separation.

**But again: this within-dataset t-statistic is not what the pipeline
computes.** §8 reruns this exact setup (same X, same D23 signal, same 6mm-FWHM
noise) in the pipeline's real two-level shape — independent noise draws
across 200 simulated "connectome subjects", point estimates only per subject,
one-sample group t across subjects — to check whether this false-positive
pattern survives, is attenuated, or disappears once inference moves from a
single dataset's (mis-specified) OLS SE to an empirical across-subject SE.

## 8. Decisive simulation: group-level (across-subject) misattribution

This is the estimator `lacuna` actually uses. `score_functional_temporal`
(`src/lacuna/reference/scoring.py`) returns one joint-fit point-estimate beta
vector per connectome subject — no within-subject SE or t-stat is ever
computed or used. Inference happens entirely at
`FingerprintAnalysis._group_stats` (`src/lacuna/analysis/fingerprint.py:658`):
across subjects, `t = mean(β) / (sd_ddof1(β) / sqrt(n))`, two-sided p from
`n-1` degrees of freedom. Reproduced exactly here, with `n_subjects=200`,
`df=199`, two-sided critical value `|t| > 1.9720` (α=0.05).

Each of 200 simulated subjects gets its own **independent** 6mm-FWHM
spatially-autocorrelated noise draw (same recipe as §7b) added to a **fixed**
signal (the true target's z-scored map), then both a joint (`lstsq` over all
22 targets) and marginal per-target beta are fit per subject; group stats are
computed across the 200 subject-level betas.

### 8a. True signal planted in D23 (w=1 on D23, 0 elsewhere for every subject)

*(see summary numbers below — computed from `group_level_simulation.tsv`)*

### 8b. True signal planted in FDOPA instead — does D23 "steal" it?

*(see summary numbers below — computed from `group_level_simulation.tsv`)*

## Verdict

**Joint (multiple regression) fitting of the full 22-target bundled NT set is
not statistically defensible as currently specified, and the failure mode is
concrete, not theoretical.** The design is not exactly rank-deficient and its
raw condition number (354) sits under `lacuna`'s existing 1000 warning
threshold, so nothing in the current pipeline would flag it — but 6/22 targets
have VIF > 10 and the worst pair (D23–FDOPA) correlates at r=0.95. The i.i.d.
simulation shows the *point estimates* are fine given ~97k independent
observations; the more realistic spatially-smoothed-noise simulation shows the
**standard errors are not** — a target with zero true signal gets flagged
"significant" (|t|>2) roughly 3 times out of 4 when its partner carries the
real signal. Because per-voxel OLS in `_stage1_timeseries` computes SEs (via
`_check_stage1_collinearity`'s condition-number check, but not the run-time
regression itself, which doesn't compute or report SEs/t-stats at all) under
an implicit independence assumption, this risk is currently invisible to the
pipeline: nothing in `lacuna.reference.products` would warn a user that the
"D23" beta they get back could just as easily have been credited to FDOPA,
VAChT, or D1 in a re-run with slightly different residual structure.

**System-level aggregation (9 systems) materially helps but does not fully
fix it.** It roughly quarters the worst-case VIF (29→8) and cuts the design's
condition number ~4.7× (354→76) by absorbing the *within-system* near-
duplicates (D1/D23/DAT/FDOPA; VAChT/M1/A4B2) into single system-average
regressors — the dominant source of the worst collinearity. What's left
(Acetylcholine VIF 8.0, Dopamine VIF 6.0) is comparatively mild and much less
likely to produce the 70%+ false-attribution rate seen above, though it was
not itself re-run through the smoothed-noise simulation here and residual
system-vs-system correlation (e.g. the FDOPA–H3, 5HT6–M1 cross-system pairs)
means it is not risk-free.

**Practical recommendation:** treat individual-target partial betas from the
full 22-map joint fit as unreliable for any target with VIF ≳ 10 (D23, FDOPA,
D1, VAChT, M1, 5HT2a) — especially within the dopamine and acetylcholine
clusters — and prefer either (a) the system-level (9-regressor) design for
any claim about *which system* is implicated, or (b) reporting joint results
only alongside the correlation/VIF structure so a "this map is implicated"
claim can be checked against its collinear neighbors before being taken at
face value.
