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
concrete numbers (correlation values, a minimum streamline count) that came from five
validation experiments run against real data on branch `013-fingerprint`. This page is
the provenance for those numbers: what was measured, what it means practically, and —
where later evidence reversed a conclusion — the correction.

!!! note "The pipeline these experiments ran against"
    The experiments below were run when the functional lens **jointly regressed** all
    of a set's reference maps at once and the structural lens averaged the two
    **normalized endpoint values** per streamline. Both designs have since changed:
    the functional lens is now fully **univariate** (each target correlated on its
    own, at both stages — see §1 for why), and the structural lens now uses
    Koch-style **endpoint-product weights** (the product of the two raw endpoint
    densities, z-scored across the tractogram). Findings that concern the reference
    data itself (map collinearity, normalization domains, ROI-vs-voxel fidelity)
    are unaffected by that switch; findings that characterize a specific estimator
    are flagged in place.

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

## 1. Joint vs. marginal regression — measured, then reversed

!!! warning "This section's conclusion was reversed"
    The experiment below is kept as a faithful record, but its practical conclusion
    ("always fit jointly") no longer describes lacuna. The functional lens is now
    fully **univariate**: each target is scored on its own at both stages
    (`_stage1_timeseries` correlates each BOLD frame with one map at a time;
    `score_functional_temporal` correlates the lesion seed with one target
    timeseries at a time). The reversal follows Lawn, Nakuci, Williams, Turkheimer &
    Mehta (2026, bioRxiv `10.64898/2026.06.10.731385`) — the original REACT authors'
    own re-evaluation — who measured the cost of multivariate partialling across
    spatially overlapping PET maps on real data and found it degraded reliability
    and, in an LSD dataset, attenuated a known pharmacological effect below
    detection. Their recommendation, and lacuna's behaviour, is univariate modelling
    by default; they further note the problem "cannot be resolved by restricting the
    receptor set."

    What reconciles the two results: the synthetic experiment below shows the joint
    fit's *selectivity* is real **when the model is correctly specified and the noise
    is well behaved**. Lawn et al. show that on real BOLD, the price of that
    partialling (variance inflation of unstable coefficients between near-collinear
    maps) is paid in reliability, and it cannot be diagnosed away. The univariate
    value is an *upper bound* — all variance co-distributed with the target,
    including what it shares with overlapping systems — so, in their words:
    *"Receptor selectivity cannot therefore be established at the subject level and
    must emerge from the pattern of results across systems at the group level."*
    `lacuna prepare ntf` accordingly reports strongly correlated target pairs at
    prepare time (interpretive, not a model diagnostic), and the marginal-fit rows
    in the table below are a fair picture of how a univariate fingerprint loads
    collinear partners together.

The original question: the functional lens used to regress the lesion's seed
timecourse **jointly** on all of a set's reference timeseries at once, never one
reference map at a time. The concern with fitting jointly is the flip side of
collinearity: if two reference maps are highly correlated, does the joint fit
correctly credit the one that actually carries the signal, or does it — or a naive
alternative — get confused?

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

**Practical guidance (current pipeline).** Read a univariate fingerprint as a
*profile*, not as per-target claims: strongly correlated maps (the pair report at
prepare time names them) will load together, by construction. Selectivity is a
group-level, cross-system inference. The group aggregation itself remains the
across-connectome-subject form validated above: one value per connectome subject,
summarized afterwards (now as Fisher-z mean/t/sd rather than beta/t/p — no
within-dataset standard error is ever used).

## 2. Collinearity in the bundled NT set

!!! note "The VIF/condition-number machinery described here has been removed"
    With every target modelled independently, nothing is inverted: there is no
    design matrix to condition and no coefficient whose variance can be inflated,
    so VIF and condition number no longer describe anything the pipeline does. They
    were deleted along with the joint fit. What replaced them is an **interpretive**
    report at prepare time: `lacuna prepare ntf` logs every target pair whose
    spatial correlation over the stage-1 mask exceeds |r| = 0.7, as a reading aid —
    those targets' fingerprint entries will co-vary, and a single one of them should
    not be read as evidence about that target specifically. The measurements below
    remain valid as a description of the bundled set's *geometry*, which is exactly
    what the pair report surfaces.

The bundled set's collinearity was measured while the joint fit existed, with
per-target Variance Inflation Factors (VIF) and the correlation-matrix condition
number of the stage-1 design:

**Setup.** The bundled 22-target set, z-scored, regressed on the pipeline's actual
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

**Reading the numbers today.** The dopamine cluster (`D23`, `FDOPA`, `D1`) and a few
cross-system pairs share most of their spatial structure — under a univariate model
their fingerprint entries will move together, which the prepare-time pair report
states directly (the full matrix is in
[`validation-data/correlation_matrix.tsv`](validation-data/correlation_matrix.tsv)).
This is a property of the reference data, not of any estimator, which is why the
measurement outlived the diagnostic it was made for. Under the removed joint fit the
same geometry showed up as fragile attribution between near-collinear maps — which of
two such maps "won" a beta could depend on a dataset's residual structure — and per
Lawn et al. it cannot be repaired by subsetting the reference set.

One condition remains a hard failure: a target map that is **constant** over the
stage-1 mask has no spatial pattern to correlate, so `lacuna prepare ntf` rejects the
set up front, naming the set and the offending target(s). Rank deficiency, by
contrast, stopped being an error when the design matrix disappeared: a painted set
with more targets than parcels — guaranteed rank-deficient, and rejected, under the
joint fit — is now legal, and each of its targets simply scores through the same
univariate path as any other map.

## 3. ROI-level vs. voxel-level reference data

Reference maps don't always exist as volumes — sometimes only a `parcels × targets`
table is available (transcriptomic atlases, published regional summaries). `lacuna`
supports building a reference set from such a table (`build_set_from_roi_table`);
painted maps then flow through the same univariate voxel path as any other map. Three
questions: how much fidelity does the table cost, does the parcellation's granularity
matter, and does how the lesion/streamlines/BOLD are *weighted* by parcel matter?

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
parcel-constant ("painted") reference map, voxel-space ordinary least squares was
measured *algebraically identical* to parcel-space weighted least squares with
voxel-count weights (1e-15 relative difference, not merely close). A parcel-space fast
path built on that identity existed while stage 1 was a joint regression; with the
switch to univariate correlation the special case was deleted — painted maps now take
the exact same voxel path as native maps, so there is no second code path whose
fidelity needs arguing at all.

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
stage-1 correlation always operates over that intersection (`common-support`) — under
the univariate model this shared domain is a *comparability* choice, keeping every
target on the same voxels, rather than a requirement of any fit — regardless of how
the maps were normalized. Two normalization domains were compared: **own-support**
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

**Why the functional lens is unaffected.** Pearson correlation is invariant to
per-target affine rescaling by construction: both stages z-score their inputs, so a
map's normalization cancels exactly. (Measured at 1e-15/1e-16 under the earlier
regression form, where the same cancellation held via column-demeaning and
standardization; under the correlation form it is an identity.)

**Why `common-support` is the default.** It matches the domain the stage-1
correlation already operates on, and it makes normalization an explicit, set-level
property instead of an accident of each map's individual field of view — adding one
new low-support map to a set no longer silently re-references every other map's
fingerprint.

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
computations (a masked mean, a mean of per-streamline weights, a per-subject temporal
correlation). Are they redundant, or complementary?

!!! note "Measured under the previous estimators"
    This experiment ran with the joint-regression functional lens and the
    endpoint-mean structural lens. The qualitative conclusions — three complementary
    lenses, magnitudes set by unrelated mechanisms, standardize before combining —
    are expected to carry over, but the specific correlations below have not been
    re-measured under the univariate/product-weight pipeline.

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

This is mechanistic, not noise: the structural lens's per-streamline mean regresses
toward the tractogram-wide average as the number of intersecting streamlines grows
(larger, better-connected lesions get a *more muted* structural fingerprint — true of
the endpoint mean measured here and equally of the z-scored product weights, whose
tractogram-wide mean is 0), while the functional lens's magnitude tracks the seed
timecourse's signal-to-noise — driven by streamline/network connectivity, not by NT
extremity. A lesion with an extreme focal or structural fingerprint therefore tends
to have a muted functional one, and vice versa.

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

- [`validation-data/nt-collinearity.md`](validation-data/nt-collinearity.md) — §1 and §2
- [`validation-data/roi-vs-voxel-v1.md`](validation-data/roi-vs-voxel-v1.md) — superseded first pass at §3/§4 (see the warning above)
- [`validation-data/roi-vs-voxel-v2.md`](validation-data/roi-vs-voxel-v2.md) — the correction: re-referencing vs. resolution, and the normalization-domain finding (§3, §4)
- [`validation-data/roi-native-vs-voxel.md`](validation-data/roi-native-vs-voxel.md) — the corrected ROI-vs-voxel numbers used in §3
- [`validation-data/lens-comparison.md`](validation-data/lens-comparison.md) — §5

They are large, generated artifacts (raw tables, not authored prose) rather than
documentation proper, so they aren't linked from the site navigation — but they are
part of the built site and part of the repository, not scratch files. This page is the
citable summary; those files are the audit trail.
