# Validating the fingerprint analysis

The [neurotransmitter fingerprint analysis](01-lesion-network-mapping.md) (`lacuna run
ntf`) relates a lesion to a set of reference maps — typically the bundled 22-map
neurotransmitter (NT) PET collection — through three lenses (focal, structural,
functional), each of which involves a design choice that isn't obvious from first
principles: fit the reference maps jointly or one at a time? how much does it matter
that the reference maps are correlated with each other? does it matter whether the
reference data enters as full-resolution volumes or as a table of per-parcel values?
which normalization convention should the reference maps use? and can the three lenses'
outputs be combined?

These aren't hypothetical concerns — the `Fingerprint` class docstring, the
`_MIN_RELIABLE_STREAMLINES` threshold, and the `lacuna run ntf --help` text all state
concrete numbers (VIF thresholds, correlation values, a minimum streamline count) that
came from six validation experiments run against real data on branch `013-fingerprint`.
This page is the provenance for those numbers: what was measured, what it means
practically, and — for one of the six — a correction to an earlier, wrong conclusion.

The raw output of each experiment (tables, per-lesion breakdowns, verbatim `RESULTS.md`)
is preserved in [`validation-data/`](validation-data/README.md) next to this page — see
the note at the bottom. This page extracts and interprets the numbers that matter for
using the analysis; it does not reproduce every table.

## Shared setup

Unless stated otherwise, every experiment below shares:

| | |
|---|---|
| Lesion cohort | 23 lesions: 3 bundled tutorial lesions (right precuneus/calcarine, left cerebellum, right superior temporal) + 20 synthetic spheres seeded on the cortical ribbon |
| Functional connectome | A 100-subject subsample of GSP1000, 120 timepoints |
| Structural tractogram | A 10% subsample of dTOR-985 (1,182,000 streamlines) |
| Reference maps | The bundled 22-target NT PET collection (NiSpace-data), `MNI152NLin6Asym`, 2 mm |

One experiment departs from this. The real-data estimator head-to-head cited in §1 and
the stage-2 collinearity measurement in §2
([`validation-data/stage2-estimator-headtohead.md`](validation-data/stage2-estimator-headtohead.md))
use the **full 1000-subject** GSP1000 connectome — not the 100-subject subsample — and a
single real lesion (the tutorial `sub-01` acute infarct, 1,791 lesion voxels inside the
connectome mask) rather than the 23-lesion cohort. Where that experiment's numbers appear
below they are marked as such.

## 1. Joint vs. marginal regression — and why the functional lens always fits jointly

The functional lens regresses the lesion's seed timecourse **jointly** on all of a
set's reference timeseries at once (`score_functional_temporal`), never one reference
map at a time. The concern with fitting jointly is the flip side of collinearity: if two
reference maps are highly correlated, does the joint fit correctly credit the one that
actually carries the signal, or does it — or a naive alternative — get confused?

**Setup.** A synthetic signal (`y = z(D23) + noise`, SNR≈1, spatially autocorrelated
noise at 6mm FWHM — realistic for BOLD residuals) was planted in target `D23`, D23's
top-5 correlated partners in the bundled set (FDOPA r=0.946, VAChT r=0.919, D1 r=0.894,
DAT r=0.768, H3 r=0.750). Two hundred simulated "connectome subjects" each got an
independent noise draw; both a joint (all-22-target) and marginal (one-target-at-a-time)
beta were fit per subject; group statistics were computed across subjects exactly the
way `Fingerprint._group_stats` does it (one-sample t, `n=200`, two-sided).

| target | true source? | joint group t | marginal group t |
|---|---|---|---|
| D23 | yes | **128.0** | 607.8 |
| D1 | no | -1.22 | 570.0 |
| DAT | no | -0.12 | 517.5 |
| FDOPA | no | 0.07 | 574.0 |
| H3 | no | -1.62 | 454.4 |
| VAChT | no | -0.12 | 591.1 |

The joint fit recovers the true target (t=128, overwhelmingly significant) and leaves
every collinear partner correctly non-significant (|t| < 2). The marginal fit, in
contrast, assigns every collinear partner a huge, "significant" t (454–608) purely
because it shares spatial structure with the true source — it cannot separate them at
all.

**Why group-level averaging is what makes this safe.** A single-dataset OLS t-statistic
(not what the pipeline computes, but checked as a sensitivity analysis) is a much
shakier estimator under the same spatially-correlated noise: a collinear partner with
*zero* true signal shows a "significant" joint |t| > 2 in 70–78% of single simulated
datasets, because the classical OLS standard-error formula assumes independent
residuals and badly underestimates the true variability under smooth spatial noise.
What rescues the pipeline's actual estimator is that it never uses a within-dataset SE:
it fits one point-estimate beta per connectome subject and only computes a t-statistic
across ~100+ subjects afterward, which is a much better-behaved standard error.

### Confirmation on real data

Everything above is simulated: a synthetic signal on a synthetic 200-subject design. A
later experiment
([`validation-data/stage2-estimator-headtohead.md`](validation-data/stage2-estimator-headtohead.md))
repeated the comparison on real data and reached the same conclusion, more sharply.

**Setup.** The tutorial `sub-01` acute infarct, the **full 1000-subject** GSP1000
connectome, and the real stage-1 functional product for the bundled 22-target set. Both
estimators were run on **identical inputs** — same subjects, same seed timecourses, same
stage-1 product — so the only thing that varies is the stage-2 estimator: the current
**joint** partial beta (`score_functional_temporal`) versus the **marginal** per-target
Pearson-plus-Fisher-z average used on the earlier `010-nt-mapping` branch. The
reimplementation of the joint path reproduced the shipped fingerprint TSV bit-identically
(max absolute difference **0.0** for both `beta_mean` and `t` across all 22 targets),
so the contrast is not confounded by a reimplementation error.

**The two estimators disagree substantially on real data.**

| statistic | value |
|---|---|
| Pearson r between the two 22-target fingerprints | **0.66** (r² = 0.44) |
| Spearman rho | 0.57 |
| Targets that change sign | **9 / 22 (41%)** |
| Targets moving > 5 rank positions | 7 / 22 |
| Top-1 target | marginal `5HTT` vs. joint `D1` |
| Targets significant at Bonferroni 0.05/22 | marginal 22/22, joint 21/22 |

The two estimators share less than half their variance and disagree about the headline
"most implicated" neurotransmitter. Agreement statistics alone cannot say which is right;
the next measurement can.

**Ground truth on real stage-1 timeseries.** For a chosen target `g`, each connectome
subject's seed timecourse was replaced by `z(ref_ts[:, g]) + noise` — a **synthetic**
seed whose single true generative source is known, planted on top of that subject's
**real** stage-1 reference timeseries, so the design's real collinearity structure is
preserved. Four planted targets (`FDOPA`, `D23` — the highly collinear dopaminergic
pair; `CB1` — the best-conditioned target; `5HT1b` — mid-range) × two SNRs (mean
`r(seed, planted)` ≈ 0.71 and ≈ 0.32) = 8 conditions, with "significant" =
Bonferroni 0.05/22 across the 1000 subjects.

| | joint | marginal |
|---|---|---|
| Planted target ranked 1st | 8 / 8 conditions | 8 / 8 conditions |
| Targets flagged significant (truth = 1/22) | **exactly 1 / 22 in all 8 conditions** | **19–21 / 22 in all 8 conditions** |
| Separation of the planted target from the runner-up | **13–45×** | 1.8–3.5× |

Both estimators find the right target. Only the joint estimator is *specific* about it: a
reader of a marginal fingerprint would conclude the lesion implicates most of the 22-target
panel when exactly one target generated the signal.

Two controls establish that this is leakage rather than an artifact of the large `n`:

- **Pure-noise null** (synthetic white-noise seed, no planted source, n = 1000): both
  estimators flag **0 / 22**. Neither has an inflated false-positive rate per se, so the
  marginal estimator's 19–21 flags are not simply over-powered.
- **Leakage mechanism.** For every planted target, the marginal estimator's 21 off-target
  values correlate at **r = 1.000** with each target's stage-2 correlation to the planted
  source (p ≈ 1e-32 to 1e-35). They are a perfect linear function of the design's
  collinearity and carry zero independent information. The joint estimator's residual
  off-target values are ~20× smaller and essentially uncorrelated with that axis
  (|r| ≤ 0.47, mostly n.s.). Concretely: plant `FDOPA` and the marginal estimator reports
  `GABAa5` = +0.405, because `FDOPA` and `GABAa5` have stage-2 mean r = +0.529; plant
  `D23` and it reports `D1` = −0.432, because they have stage-2 mean r = −0.563.

**Practical guidance.** Trust the functional lens's joint-fit betas as the default —
across-subject group statistics are the reason collinearity in the reference set does
not translate into false positives the way a naive single-dataset regression would.
This is also why the functional lens's design *always* fits every target jointly rather
than offering a per-target marginal mode: on the bundled 22-target set the marginal
alternative is not a more conservative choice, it is a demonstrably wrong one.

The corresponding cost is variance, not bias. A partial beta's standard error scales with
√VIF, and at the stage-2 VIFs measured in §2 (max ≈ 107) that is roughly a 10× inflation
relative to an orthogonal design. Averaging across ~1000 connectome subjects absorbs it;
a ten-subject connectome would not. **The joint estimator needs a large connectome to be
stable**, and the dopaminergic block (`D1`, `D23`, `FDOPA`) stays the least identifiable
part of the panel however many subjects are averaged.

## 2. Collinearity in the bundled NT set, and how to read the VIF diagnostics

Fitting jointly only works as advertised if the design is reasonably well-conditioned.
`lacuna` computes per-target Variance Inflation Factors (VIF) and a condition number at
prepare time (`_check_stage1_collinearity`) and stores them on the functional product's
metadata (`vif`, `max_vif`, `condition_number`), surfaced on the fingerprint result.
**The per-target VIF is the primary diagnostic**; the condition number is a companion
signal, and — see "Reading the diagnostic" below — it is the condition number of the
design's *correlation* matrix, not of `XᵀX`.

**There are two designs, and the reported diagnostics describe only the first.** The
functional lens fits in two stages, and each stage inverts a different matrix:

| | what is regressed | design shape (bundled NT set) | diagnostics reported? |
|---|---|---|---|
| **Stage 1** (prepare time) | each connectome subject's BOLD on the 22 reference *maps*, in voxel space | 96,961 voxels × 22 targets | **yes** — `vif`, `max_vif`, `condition_number` |
| **Stage 2** (fingerprint time) | the lesion seed timecourse on the 22 stage-1 reference *timeseries* | 120 timepoints × 22 targets, per subject | **no** — never measured until now |

`_check_stage1_collinearity` is named accurately: its numbers are a property of the
*spatial* design that produces the stage-1 timeseries. They are **not** a property of the
temporal design that `score_functional_temporal` actually inverts to produce a
fingerprint. Nothing on the product currently reports the latter; the paragraphs below
give the measured values so a reader can supply them from here.

**Setup (stage 1).** The bundled 22-target set, z-scored, regressed on the pipeline's
stage-1 design (the intersection of all 22 maps' nonzero support — 96,961 of 902,629
voxels on the 2mm grid).

| | value |
|---|---|
| Max VIF | **29.1** (target `D23`) |
| Median VIF | 5.6 |
| Min VIF | 2.1 |
| Targets with VIF > 10 | 6 / 22 |
| Targets with VIF > 5 | 16 / 22 |
| cond(XᵀX) | 354 *(measured at the time; `lacuna` no longer computes or thresholds this — see below)* |

The worst pairwise correlations cluster in the dopamine system (`D23`–`FDOPA` r=0.946,
`D1`–`FDOPA` r=0.916, `D1`–`D23` r=0.894) and in a few cross-system pairs driven by
shared coarse spatial gradients rather than shared biology (`FDOPA`–`VAChT` r=0.898).

### The stage-2 design is substantially worse conditioned

**Setup (stage 2).** The 120 × 22 stage-1 reference-timeseries matrix, measured per
connectome subject on the **full 1000-subject** GSP1000 connectome
([`validation-data/stage2-estimator-headtohead.md`](validation-data/stage2-estimator-headtohead.md)),
column-standardized, intercept excluded (it is orthogonal after centring). The third
column is a null calibration: 1000 draws of an i.i.d.-Gaussian 120 × 22 matrix, i.e. what
sampling noise alone produces at this shape.

| | stage 2 (temporal, per subject) | stage 1 (spatial, shipped) | i.i.d.-Gaussian null |
|---|---|---|---|
| Condition number (correlation matrix), mean | **2254.7** | 337.7 | 5.0 |
| Condition number, median | 1999.5 | — | 5.0 |
| Condition number, 5th–95th pct | 927 – 4473 | — | ~4–6 |
| Condition number, min / max | 512 / 10,178 | — | — |
| **Max VIF, mean** | **107.1** | 29.2 | 1.38 |
| Max VIF, median | 93.9 | — | 1.37 |
| Max VIF, min / max | 24.4 / 514.0 | — | — |
| Targets with VIF > 10 | **20 / 22** | 6 / 22 | 0 / 22 |

The stage-2 design is about **7× worse on conditioning and 4× worse on max VIF** than the
stage-1 numbers stored on the product. The null column is what makes this a real finding
rather than a shape artifact: at 120 × 22, pure sampling noise gives condition number ~5
and max VIF ~1.4, so the observed values are **~450× and ~78× the null**. Every target
exceeds the conventional VIF > 10 threshold except `5HT4` and `CB1` (both 6.6). Which
target carries the maximum varies by subject, but the dopaminergic block dominates in
~80% of them (`D23` 284/1000 subjects, `D1` 262, `FDOPA` 250, `M1` 148). Per-target
stage-2 VIF is uniformly higher than stage-1 VIF, ~2.8× on average.

**Stage-1 pairwise correlation does not transfer to stage 2.** The temptation is to read
the stage-1 correlation matrix as a proxy for which targets will be confusable in the
fit. It is not one. `D23`–`FDOPA`, the worst stage-1 pair at r = **+0.946** in voxel
space, has a stage-2 mean correlation of **−0.226** (5th–95th pct −0.574 to +0.151) — the
stage-1 joint regression partially decorrelates the pair and can flip its sign. Mean
|off-diagonal r| actually *drops* slightly from stage 1 (0.351) to stage 2 (0.269). Yet
the *multivariate* conditioning gets ~7× worse, because the collinearity redistributes
into higher-order directions instead of disappearing. The worst stage-2 pair is a
different one entirely: `KOR`–`VAChT` at mean r = **+0.661**. Reasoning about stage-2
identifiability from the stage-1 pairwise table will give the wrong answer about both
*how much* collinearity there is and *which* targets carry it.

**Reading the diagnostic.** A high VIF does not mean the joint fit is wrong — §1 shows
group-level joint regression still correctly isolates the true target, both under
simulation at r=0.95 stage-1 collinearity and under planted ground truth on the real
stage-2 design at max VIF ~107. What VIF quantifies is the **variance** of a partial
beta, not its bias: a target's standard error is inflated by √VIF relative to an
orthogonal design, so at stage-2 VIFs of 78–82 (`D1`, `D23`, `FDOPA`) the SE is ~9× the
orthogonal case, and averaging over enough connectome subjects is what buys it back.

Two consequences for how the stored numbers should be used:

- The `vif` / `max_vif` / `condition_number` on the product are a **stage-1** property.
  They are the right diagnostic for asking whether a reference *set* is a sane joint
  design at all — that is what the prepare-time warnings and the hard failures below are
  for — but they **understate** the conditioning of the fit that produces the
  fingerprint, by ~4× on VIF and ~7× on the condition number for the bundled NT set.
- The "six targets with VIF > 10" framing is stage-1-specific and does not carry over. At
  stage 2, **20 of 22** targets exceed 10, so VIF > 10 stops being a way of singling out
  a suspect minority. The useful stage-2 discrimination is *relative*: `D1`, `D23`,
  `FDOPA` (VIF 78–82) and `M1` (63) are an order of magnitude less identifiable than
  `5HT4` and `CB1` (6.6 each), with the rest in between.

So: if a target comes back with a significant beta, treat the attribution as
comparatively fragile in proportion to its **rank** in the stage-2 VIF ordering, not to
whether it crosses a fixed threshold — and check its correlated neighbours before
treating a single map as the specific pharmacological story. This matters most for the
dopamine and acetylcholine clusters, which sit at the top of the ordering at both stages.
Note that the stage-1 correlation matrix in
[`validation-data/correlation_matrix.tsv`](validation-data/correlation_matrix.tsv) is the
right table for reading the *reference set's* spatial redundancy, but — per the previous
paragraph — not for predicting which pairs the stage-2 fit will confuse.

**What `condition_number` in the sidecar actually is.** It is the condition number of
the stage-1 design's **correlation** matrix — *not* of `XᵀX`. The distinction is the
whole point: `cond(XᵀX)` is not scale-invariant, so two designs that are statistically
identical (per-target affine transforms of each other, hence *identical* VIFs) can
report several-fold different condition numbers purely because their columns happen to
be scaled differently. That is not hypothetical — in the ROI-vs-voxel experiment
([`validation-data/roi-vs-voxel-v2.md`](validation-data/roi-vs-voxel-v2.md) §2.8) two
such arms measured 465.5 vs. 2164.6, and an earlier `cond(XᵀX) > 1000` warning fired on
the *better*-conditioned of the two. That warning was removed. The correlation matrix is
scale-free by construction, so the reported number cannot be moved by rescaling a map.

`lacuna` warns when it exceeds **100** — the level that empirically accompanies
per-target VIFs in the tens, i.e. the same regime as the `VIF > 10` warning. It exists
to catch designs whose collinearity is *spread across many targets* rather than
concentrated in a few, where no single VIF need cross its own threshold. **VIF remains
the primary diagnostic**; treat the condition number as a companion signal, not an
independent verdict.

Two conditions are hard failures rather than warnings, because betas from them are
meaningless rather than merely fragile: a target map that is **constant** over the
stage-1 mask (zero variance, undefined VIF), and a **rank-deficient** centred design
(target maps that are exact linear combinations of each other — guaranteed, for
instance, when an ROI table has more target columns than the parcellation has parcels).
Both errors name the set and the offending target(s).

**Practical guidance.**

- Use the reported `vif` / `condition_number` to sanity-check the *reference set* before
  a run, and read them as what they are: the stage-1 spatial design. Do not quote them
  as the conditioning of the fingerprint fit.
- For the functional lens on the bundled NT set, assume the fit is genuinely
  ill-conditioned (max VIF ~107, condition number ~2255) and that this is paid for in
  variance. Run the largest connectome you can; the group t-statistic is what makes those
  betas usable (§1).
- Rank targets by relative identifiability rather than a VIF threshold. Claims about
  `D1`, `D23`, `FDOPA` and `M1` individually are the weakest of the 22; claims about
  `5HT4` and `CB1` are the best supported by the design.
- If a specific pharmacological claim depends on distinguishing two members of the same
  cluster, fit a smaller, deliberately diverse target subset instead of reading two
  neighbouring betas out of the full 22-target fit.

## 3. ROI-level vs. voxel-level reference data

Reference maps don't always exist as volumes — sometimes only a `parcels × targets`
table is available (transcriptomic atlases, published regional summaries). `lacuna`
supports building a reference set from such a table (`build_set_from_roi_table`) and
uses parcel-weighted regression for the functional lens's fast path. Three questions:
how much fidelity does that cost, does the parcellation's granularity matter, and does
how the lesion/streamlines/BOLD are *weighted* by parcel matter?

**Setup.** The same 23 lesions, scored two ways: **VOXEL** (reference truth — full
voxel-resolution reference maps) and **ROI-native** (no voxel reference map ever
materialized; the lesion mask, streamline endpoints, and BOLD are aggregated to parcels
and compared against a `parcels × targets` table), at three parcellations
(Schaefer-400, Schaefer-1000, Schaefer+Tian-454 cortex+subcortex). Normalization is held
fixed at `common-support` (§4) so this isolates the resolution/weighting question.

| lens | best Spearman vs. voxel | top-1 target match | usable for | not usable for |
|---|---|---|---|---|
| focal | **0.92–0.93** | 68% | ranking the profile; comparing lesions; coarse system-level readout | naming the single strongest target with confidence |
| structural | **0.91–0.92** | 70–74% | same, and essentially insensitive to atlas granularity | same |
| functional | **0.74** (1000 cortex-only) – **0.83** (454 cortex+subcortex) | 43–48% | profile-level comparison only | any per-target claim |

**Weighting matters far more than painting.** Whether the lesion's/streamlines'/BOLD's
contribution to each parcel is weighted by the lesion's actual footprint (voxel counts
for focal, streamline/endpoint counts for structural) or averaged unweighted over
touched parcels changes the outcome far more than going from a table to a full voxel
map does:

| lens | unweighted cost |
|---|---|
| focal | −0.01 to −0.02 Spearman, but **−14 pp top-1** and −9 pp identification |
| structural | **catastrophic**: −0.18 to −0.31 Spearman; identification collapses from 78–91% to **22–30%** |
| functional | negligible — weighted parcel regression is provably identical to voxel-space regression (see below), so weighting doesn't change the *answer*, but there is no reason to use anything else |

The structural lens is the most sensitive: a median lesion's intersecting streamlines
touch over a hundred distinct parcels, and an unweighted mean over that many parcels
throws away the endpoint distribution — the entire signal — and regresses toward the
atlas-wide mean.

**Granularity beyond ~400 parcels doesn't help focal or structural.** Once weighting
and normalization are correct, focal and structural agreement is nearly flat across
Schaefer-400/1000 (focal 0.919 → 0.932; structural 0.910 → 0.921) — chasing a finer
atlas is not the lever. The **functional** lens is the exception: it genuinely benefits
from adding subcortical coverage (0.828 at the 454-parcel cortex+subcortex atlas vs.
0.737 at 1000 cortex-only parcels), because its regression actually uses subcortical
voxels, not just cortex.

**Painting itself is (almost) free once weighting and normalization are right.** For a
parcel-constant ("painted") reference map, voxel-space ordinary least squares is
*algebraically identical* to parcel-space weighted least squares with voxel-count
weights — measured at 1e-15 relative difference, not merely close. So a parcel-space
fast path is a legitimate speed optimization (2–6× faster on the regression step), not
an approximation.

!!! warning "A corrected conclusion: the first ROI-vs-voxel comparison was wrong about *why*"
    An earlier version of this experiment
    ([`validation-data/roi-vs-voxel-v1.md`](validation-data/roi-vs-voxel-v1.md))
    concluded that a cortex+subcortex 454-parcel atlas beat a finer cortex-only 1000-parcel
    atlas because of better *coverage*, and reported a per-target bias table (certain
    targets systematically inflated, others suppressed) as a property of ROI ingestion.
    Both conclusions were an artifact of a bug, not a real effect: the ROI path was
    re-z-scoring painted maps over the parcellation's own footprint (see §4), which
    dominated the apparent granularity/coverage effect for the focal and structural
    lenses. Once that re-referencing was fixed
    ([`validation-data/roi-vs-voxel-v2.md`](validation-data/roi-vs-voxel-v2.md)),
    the 1000-parcel cortex-only atlas performed *at least as well* as the 454-parcel
    cortex+subcortex one for focal/structural, and the per-target bias table reversed
    sign. The coverage advantage for cortex+subcortex atlases is real, but only for the
    **functional** lens, for the mechanistic reason above. The numbers reported in this
    section are from the corrected experiments (v2 and the later ROI-native follow-up);
    `roi-vs-voxel-v1.md` is kept in the repository only as a record of the mistake, not
    as guidance — do not re-derive its granularity/coverage claim or its per-target bias
    catalogue from that file.

**Practical guidance.**

1. Weight by the lesion's actual footprint in each parcel — mandatory for the
   structural lens, cheap insurance for focal.
2. Don't chase a finer atlas past ~400 parcels for focal/structural; for functional,
   prefer a parcellation with subcortical coverage if your lesions or targets involve
   it.
3. A regional-only reference table is adequate for a *profile-shape* claim, not for
   naming a single strongest target with confidence — especially for the functional
   lens, where the top target is wrong more than half the time even under the best
   conditions measured here.
4. Normalize the table consistently with the rest of the analysis (§4) — this matters
   more than resolution or weighting for the focal and structural lenses.

## 4. Normalization domain, and why `common-support` is the default

Every reference map is z-scored before use, but *which voxels* it is standardized over
is a real, consequential choice, not a formality.

**Setup.** The raw bundled NT PET maps ship min-max scaled to [1e-6, 1], and each map's
nonzero support differs substantially — from 107,162 voxels (`5HT4`) to 201,360 voxels
(`5HT1a`) at 2 mm; the intersection of all 22 supports is 96,961 voxels. `lacuna`'s
stage-1 regression always runs over that intersection (`common-support`) regardless of
how the maps were normalized. Two normalization domains were compared: **own-support**
(each map z-scored over its own nonzero voxels — the previous behavior) and
**common-support** (every map z-scored over the same, shared 96,961-voxel intersection
— the current `DEFAULT_NORMALIZE`).

| lens | own-support vs. common-support Spearman | top target changes |
|---|---|---|
| focal | **0.855** | **39%** of the time |
| structural | 0.840 | 39% |
| functional | 1.000 (exactly invariant) | 0% |

This is a bigger effect than painting onto a 1000-parcel atlas with normalization held
fixed (which costs only 0.948 Spearman and changes the top target 23% of the time, §3).
Changing nothing but an internal, user-invisible normalization choice — determined
purely by which PET tracer happened to have a smaller field of view — moves the focal
fingerprint about as much as switching from voxel-native to a coarse ROI table does. The
bias signature is the same **re-referencing** pattern found in §3: maps whose signal
sits outside the shared intersection get inflated under own-support normalization,
broad-support maps get suppressed.

**Why the functional lens is unaffected.** The stage-1 regression column-demeans the
design and `score_functional_temporal` standardizes every reference timeseries to unit
variance before fitting, which exactly cancels a per-target affine rescaling. This was
verified numerically to 1e-15/1e-16, not just approximately.

**Why `common-support` is the default.** It matches the domain the stage-1 regression
already uses, and it makes normalization an explicit, set-level property instead of an
accident of each map's individual field of view — adding one new low-support map to a
set no longer silently re-references every other map's fingerprint.

**Practical guidance.**

- Use the default (`common-support`) unless you have a specific reason not to.
- Never compare or combine two reference-map sets that were normalized over different
  domains in one `Fingerprint` run — the focal and structural lenses will silently
  mis-rank targets between them.
- For an ROI table whose values are already derived from normalized maps (the typical
  case when parcel-summarizing an existing voxel set), pass `--normalize none` rather
  than letting `lacuna prepare ntf` re-normalize over the parcellation's footprint —
  that reintroduces exactly the re-referencing bias described above.

## 5. How the three lenses relate, and the magnitude-incomparability warning

Focal, structural, and functional read the same lesion through genuinely different
computations (a masked mean, a mean over streamline endpoints, a per-subject temporal
regression). Are they redundant, or complementary?

**Setup.** All 23 lesions, all three lenses, voxel-native ingestion, `common-support`
normalization (ingestion held fixed so only the lens varies).

**Shape agreement (within one lesion, correlating its own 22-target vector across
lenses):**

| pair | within-lesion Spearman | across-lesion per-target Spearman |
|---|---|---|
| focal ~ structural | **0.79** | 0.54 |
| focal ~ functional | 0.65 | **0.65** |
| structural ~ functional | 0.62 | 0.51 |

Note the ordering *flips* between the two questions: focal and structural are most
alike when comparing one lesion's own profile shape (both are unweighted spatial
averages over overlapping tissue), but focal and functional agree best when asking
whether lesions rank *consistently* on a given target across the cohort.

**Shared vs. unique information.** A per-lesion PCA of the three lenses' z-scored
fingerprints finds one dominant shared axis (PC1 = 81.4% of variance — the equal-weight
consensus fingerprint) plus a second axis (PC2 = 15.3%) that is specifically "functional
vs. the two anatomical lenses" (functional loads +0.77 on PC2; focal/structural load
−0.35 to −0.40). Consistently, when each lens is regressed on the other two pooled
across lesions, every lens keeps a substantial unique component: focal 48.3%,
structural 47.9%, **functional 56.5%** unrecoverable from the other two. No lens is a
redundant stand-in for the others.

**The magnitude warning.** Fingerprint *shape* (the relative ranking of targets) agrees
well across lenses, as above. Fingerprint *magnitude* (the fingerprint's L2 norm) does
not — it is actively **anti-correlated** between lenses:

| pair | rho(‖fingerprint‖, ‖fingerprint‖) across lesions |
|---|---|
| focal ~ structural | +0.38 |
| structural ~ functional | −0.36 |
| **focal ~ functional** | **−0.56** |

This is mechanistic, not noise: the structural lens's endpoint mean regresses toward
the reference maps' grand mean as the number of intersecting streamlines grows (larger,
better-connected lesions get a *more muted* structural fingerprint), while the
functional lens's beta grows with the seed timecourse's signal-to-noise — driven by
streamline/network connectivity, not by NT extremity. A lesion with an extreme focal or
structural fingerprint therefore tends to have a muted functional one, and vice versa.

The structural lens also has a reliability floor worth restating here: a lesion with
only 43 intersecting streamlines agreed with its own functional fingerprint at rho =
0.02 — indistinguishable from noise, and not flagged as such in the output — versus a
well-sampled lesion in the same cohort with 35,495 streamlines. This is the basis for
`lacuna`'s `_MIN_RELIABLE_STREAMLINES = 100` floor: a conservative round number well
above the observed failure case, not a formally derived cutoff.

**Practical guidance.**

- Combining lenses adds real information — each carries 48–57% variance the others
  don't — but **only compare or combine fingerprint *shape*, never raw magnitude**.
  Z-score each lens's target vector within lesion before concatenating
  (`fingerprint_<set>_focal`, `_structural`, `_functional`) into a downstream feature
  vector; summing or averaging raw magnitudes ranks lesions in opposite orders
  depending on which lens happens to dominate.
- If only one lens can be run: functional carries the most unique information and is
  the only lens loading on PC2, but it is the most expensive (a full connectome pass)
  and its magnitude is SNR-driven — use its shape, not its norm.
- If the cheapest defensible answer is needed: focal. It is the best single proxy for
  the shared consensus axis and its top target agrees with structural 43–52% of the
  time and with functional 35–43% of the time.
- Don't rely on structural alone — it is the most redundant with focal once functional
  is controlled for, and the most fragile below a few hundred intersecting streamlines.

## Where the raw results live

The full output of each experiment — every table, per-lesion breakdown, and a
description of the scripts that produced them — is kept verbatim in
[`validation-data/`](validation-data/README.md), next to this page:

- [`validation-data/nt-collinearity.md`](validation-data/nt-collinearity.md) — §1 and §2 (simulated arm)
- [`validation-data/stage2-estimator-headtohead.md`](validation-data/stage2-estimator-headtohead.md) — §1 real-data confirmation and planted-signal ground truth, and the stage-2 collinearity measurement in §2 (full 1000-subject connectome)
- [`validation-data/roi-vs-voxel-v1.md`](validation-data/roi-vs-voxel-v1.md) — superseded first pass at §3/§4 (see the warning above)
- [`validation-data/roi-vs-voxel-v2.md`](validation-data/roi-vs-voxel-v2.md) — the correction: re-referencing vs. resolution, and the normalization-domain finding (§3, §4)
- [`validation-data/roi-native-vs-voxel.md`](validation-data/roi-native-vs-voxel.md) — the corrected ROI-vs-voxel numbers used in §3
- [`validation-data/lens-comparison.md`](validation-data/lens-comparison.md) — §5

They are large, generated artifacts (raw tables, not authored prose) rather than
documentation proper, so they aren't linked from the site navigation — but they are
part of the built site and part of the repository, not scratch files. This page is the
citable summary; those files are the audit trail.
