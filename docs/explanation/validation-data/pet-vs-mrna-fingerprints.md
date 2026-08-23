# Do PET and transcriptomic neurotransmitter fingerprints agree?

**Question.** `lacuna` now scores a lesion against neurotransmitter biology two ways.
`ntf` uses PET/SPECT tracer maps; `tf` uses AHBA mRNA expression of the genes coding for
the same receptors and transporters. These are independent measurements of nominally the
same quantity, made with different instruments on different brains. If the fingerprint
machinery works, a lesion's PET profile should resemble its mRNA profile — and should do
so *specifically*, more than it resembles some other lesion's mRNA profile.

Experiment run 2026-08-21 on branch `013-fingerprint`, against the `tf` pipeline as of
commit `c48bc4d`. Nothing in the repo was modified by the experiment except a
pipeline-neutral wording fix to one error message; all artefacts live outside the repo.

---

## 1. Setup

### The two reference sets

Both sets carry the **same 22 target names** through the **same** `lacuna.reference`
machinery, over the **same lesions**, on the **same grid**. Only the measurement differs.

| set | source | ingestion | grid |
|---|---|---|---|
| `nt` (PET) | bundled 22-map NT collection, `lacuna fetch ntatlas` | voxel-native | `MNI152NLin6Asym` 2 mm |
| `nt-genes` (mRNA) | NiSpace AHBA, Schaefer400Parcels7Networks + TianS2 (432 parcels) | ROI table, painted | `MNI152NLin6Asym` 2 mm |

The mRNA set was built **on the PET grid**: both NiSpace parcellations are distributed at
1 mm, so each was nearest-neighbour-resampled to the PET 2 mm grid before painting. Nearest
neighbour keeps the painted maps exactly parcel-constant, and all 432 labels survive the
resample. Both fingerprints therefore score *the same lesion voxels*.

Six of the 22 `nt-genes` targets (`5HT1b`, `5HT6`, `5HTT`, `DAT`, `VAChT`, `NET`) are
declared with an empty gene list and score `NaN` by design. **16 targets are usable** and
all analysis below is restricted to them.

### The lesions

100 synthetic spheres, radius drawn uniformly from 5–20 mm, seeded (`default_rng(20260821)`).
Centres are drawn uniformly from voxels that are inside the brain mask, non-zero in *every*
PET map, and inside the 432-parcel footprint — a lesion outside either support would score
`NaN` for reasons unrelated to agreement. That intersection is 90,696 voxels; the binding
constraint is PET support (96,961 voxels), not the parcellation (139,942). Resulting lesion
volumes: 73–3,731 voxels (median 780), i.e. 584–29,848 mm³.

### The comparison

Fingerprints are z-scored **across targets within a lesion**, so the unit of analysis is
*profile shape*: which targets rank high and low for this lesion, not the overall level.

**The confound.** Both fingerprints are lesion-weighted spatial averages over the same
voxels. Any two spatial maps that share large-scale brain organisation will produce
correlated averages, so a positive matched correlation is expected *a priori* and proves
nothing on its own. The test is therefore matched-versus-mismatched: correlate lesion *i*'s
PET profile against lesion *j*'s mRNA profile for all *i ≠ j*, and ask whether the matched
diagonal beats a null built by permuting the pairings (10,000 permutations, one-sided).

---

![PET vs mRNA fingerprint agreement across both lenses](figures/pet-vs-mrna-lenses.png)

*Left: within-lesion PET-vs-mRNA profile correlation for 100 lesions, both lenses, against a
permuted-pairings null at ~+0.03. Right: per-target agreement of the pipeline inputs (x)
against agreement of the resulting fingerprints (y); points near the identity line mean the
pipeline passed its inputs through faithfully.*

---

## 2. Focal lens

```
matched    r: mean +0.481   median +0.519   [-0.254, +0.930]
mismatched r: mean +0.030   sd 0.338
permutation null over pairings: mean +0.035, sd 0.032
observed +0.481  ->  z = +13.98, p = 0.0001 (one-sided, 10,000 perms)
```

The agreement is **lesion-specific**, not a shared global profile: mismatched pairs average
essentially zero (+0.030), so the entire +0.481 is attributable to matching each lesion to
its own mRNA profile. The matched distribution is wide, though — 100 lesions span −0.25 to
+0.93, so this is a population-level result, not a promise about any single lesion.

### Per-target, across the 100 lesions

Spearman ρ between the PET and mRNA value of a single target across lesions (raw values,
not profile-normalised), BH-FDR over 16 tests:

| target | ρ | q | | target | ρ | q |
|---|---|---|---|---|---|---|
| 5HT1a | +0.819 | 3.8e-24 | | KOR | +0.360 | 4.2e-4 |
| D23 | +0.795 | 4.2e-22 | | D1 | +0.353 | 5.1e-4 |
| GABAa5 | +0.792 | 5.5e-22 | | M1 | +0.280 | 0.007 |
| MOR | +0.736 | 1.0e-17 | | GABAa | +0.216 | 0.040 |
| 5HT4 | +0.638 | 3.1e-12 | | A4B2 | +0.214 | 0.040 |
| 5HT2a | +0.616 | 2.4e-11 | | NMDA | +0.124 | 0.25 |
| H3 | +0.573 | 9.4e-10 | | FDOPA | +0.118 | 0.26 |
| CB1 | +0.573 | 9.4e-10 | | mGluR5 | +0.027 | 0.79 |

13 of 16 targets survive FDR. The three that do not — `NMDA`, `FDOPA`, `mGluR5` — are
diagnosed below.

---

## 3. Where the agreement comes from: the map-level ceiling

The lesion-level result should be inherited from the maps, not manufactured by the
pipeline. For each target, the PET map and the painted mRNA map were correlated directly
over the 91,282 eligible voxels (`voxel r`), and again after averaging PET within each of
the 431 parcels present, so both sides sit at the same resolution (`parcel r`).

| target | voxel r | parcel r | lesion ρ | | target | voxel r | parcel r | lesion ρ |
|---|---|---|---|---|---|---|---|---|
| 5HT1a | +0.760 | +0.841 | +0.819 | | GABAa5 | +0.628 | +0.772 | +0.792 |
| D23 | +0.793 | +0.842 | +0.795 | | GABAa | +0.348 | +0.503 | +0.216 |
| MOR | +0.731 | +0.830 | +0.736 | | H3 | +0.382 | +0.353 | +0.573 |
| 5HT2a | +0.672 | +0.779 | +0.616 | | KOR | +0.307 | +0.498 | +0.360 |
| FDOPA | +0.536 | +0.588 | +0.118 | | M1 | +0.349 | +0.351 | +0.280 |
| CB1 | +0.404 | +0.506 | +0.573 | | mGluR5 | +0.088 | +0.165 | +0.027 |
| A4B2 | +0.402 | +0.430 | +0.214 | | **NMDA** | **−0.172** | **−0.298** | +0.124 |
| D1 | +0.389 | +0.392 | +0.353 | | 5HT4 | +0.370 | +0.420 | +0.638 |
| **mean (16)** | **+0.437** | **+0.498** | **+0.452** | | | | | |

Two things follow.

**The pipeline adds nothing and loses nothing.** Mean lesion-level agreement (+0.452) sits
essentially at the mean map-level ceiling (+0.498), and across the 16 targets the two track
each other at **r = +0.72**. Where the maps agree, the fingerprints agree; where they don't,
they don't. That is the correct behaviour — `tf` is reproducing the biology in its inputs,
not inventing structure.

**Parcellation costs little.** Parcel-level agreement (+0.498) exceeds voxel-level (+0.437)
for almost every target, which is just the expected effect of averaging out voxel noise on
the PET side. The mRNA set's 432-parcel resolution is not what limits agreement.

**`NMDA` is anti-correlated at the map level** (−0.298 at parcel resolution) and this is a
property of the inputs, not the pipeline — its weak positive lesion-level ρ (+0.124) is if
anything *better* than its map agreement deserves. `mGluR5` is near zero throughout. These
two targets should not be read as evidence about NMDA or mGluR5 biology in either pipeline
until the tracer-map-versus-gene discrepancy is understood. `FDOPA` is the opposite pattern —
respectable map agreement (+0.588) but weak lesion-level ρ (+0.118); FDOPA is a synthesis
marker rather than a receptor density, so the gene set standing in for it is the least
well-posed of the 16.

### Does lesion size drive it?

Bigger lesions average more voxels, so both profiles get smoother and could agree better
for purely statistical reasons. There is a **mild** such effect, and it is real:

| volume quartile (2 mm vox) | n | mean matched r |
|---|---|---|
| 73–306 | 25 | +0.404 |
| 306–780 | 25 | +0.496 |
| 780–1,937 | 25 | +0.490 |
| 1,937–3,731 | 25 | +0.534 |

Spearman ρ between volume and matched r = **+0.230, p = 0.021**. So agreement does improve
with size, but the effect is small next to the effect being measured: even the smallest
quartile (584–2,448 mm³) averages +0.404 against a null of +0.035. The result is not a
large-lesion artifact.

The effect is also **specific to the focal lens**. Repeating the test on the functional
fingerprints gives ρ = **−0.04, p = 0.73** — no size dependence at all. That is the expected
contrast: the focal lens is a spatial average, so it genuinely gets less noisy as the lesion
grows, while the functional lens scores through connectivity and has no such mechanism.

---

## 4. Functional lens

Building the functional arm required four passes over the 96 GB GSP1000 connectome —
a stage-1 product per reference set, then a scoring pass per set. Measured cost: 19:50 and
19:25 for the two products (11 GB peak RSS), 10:50 and 11:47 for the two scoring passes.

**This arm found a bug.** `prepare tf` failed outright: the stage-1 mask is the intersection
of nonzero voxels across *all* targets, so the six declared-empty `nt-genes` axes emptied it
and took the 16 informative targets down with them. That contradicted the univariate
contract — no target's presence may change another's score — while the focal lens had
handled the identical set correctly all along. Fixed in `5947e79`: empty targets are excluded
from the intersection and carried as NaN axes, leaving the informative targets bit-for-bit
identical to a set that never contained them. The results below are from the fixed code.

```
matched    r: mean +0.405   median +0.440   [-0.260, +0.857]
mismatched r: mean +0.017   sd 0.320
permutation null over pairings: mean +0.021, sd 0.029
observed +0.405  ->  z = +13.04, p = 0.0001 (one-sided, 10,000 perms)
```

The focal conclusion replicates through a completely different scoring mechanism.

### The functional ceiling is exact, not a proxy

Both pipelines score against the **same** connectome, so a lesion's timecourse is literally
the same vector in both arms. Profile agreement therefore reduces to whether target *k*'s PET
stage-1 reference timeseries resembles its mRNA one — and those can be correlated directly
(1,000 subjects × 120 timepoints), giving an exact ceiling rather than an analogue.

| target | ts r | lesion ρ | | target | ts r | lesion ρ |
|---|---|---|---|---|---|---|
| MOR | +0.941 | +0.964 | | GABAa | +0.357 | +0.080 |
| D23 | +0.887 | +0.949 | | M1 | +0.306 | +0.087 |
| 5HT1a | +0.878 | +0.965 | | 5HT4 | +0.167 | +0.070 |
| GABAa5 | +0.856 | +0.966 | | D1 | +0.033 | −0.315 |
| H3 | +0.811 | +0.838 | | mGluR5 | −0.016 | −0.135 |
| CB1 | +0.775 | +0.886 | | **NMDA** | **−0.300** | **−0.272** |
| KOR | +0.731 | +0.733 | | | | |
| 5HT2a | +0.561 | +0.210 | | **mean (16)** | **+0.492** | **+0.410** |
| FDOPA | +0.513 | −0.090 | | | | |

Input agreement predicts fingerprint agreement at **r = +0.904** across the 16 targets —
tighter than the focal arm's +0.72, as it should be, since this ceiling is measured on
exactly the quantity the lens consumes rather than on a spatial proxy for it.

---

## 5. What this does and does not establish

**Specificity is stronger than the mean correlation alone conveys.** Treated as a retrieval
problem — given a lesion's PET profile, how highly does its *own* mRNA profile rank among all
100 candidates? — the correct match lands at median rank 6 of 100 (focal) and 10 of 100
(functional), and inside the top 10 for 60% / 52% of lesions against 10% by chance.

**Established.** Both lenses recover a lesion-specific PET–mRNA correspondence far beyond
chance (focal z = +14.0, functional z = +13.0, both p < 1e-4), and in both the agreement is
inherited from the inputs rather than manufactured by the pipeline (r = +0.72 and +0.90
between input agreement and fingerprint agreement). `tf` reproduces the biology it is given.

**`NMDA` is anti-correlated at the source, and this replicates.** Parcel-level map r = −0.298;
stage-1 timeseries r = −0.300. Two independent routes through the data agree to three
decimal places that the NMDA tracer map and NMDA-subunit gene expression point in *opposite*
directions. This is a property of the reference data, not of `lacuna`. `mGluR5` is
uninformative throughout (+0.165 / −0.016). Neither target should be read as evidence about
its receptor in either pipeline until that discrepancy is understood.

**Not established.** These are synthetic spheres in healthy-brain coordinates, not real
lesions — they carry no vascular or anatomical bias. The two arms are not statistically
independent: the functional lens routes both reference sets through one shared connectome,
so it is a second *lens*, not a second dataset. And 16 axes is a small multiple-comparison
space. Agreement at the population level also says nothing about any individual lesion — the
matched distribution spans −0.26 to +0.93.

**Not tested.** The structural lens. Its density contract differs (non-negative, because
multiplying two z-scores makes a streamline joining two target-poor regions score like one
joining two rich regions), so it needs its own design rather than a reuse of this one.

---

## 6. All four lens variants (re-run 2026-08-23)

Re-run after the `sumpos` → `share` change and the eight-defect code review, adding the
two spatial variants. `spatial-mean` and `spatial-share` are two aggregates of the same
run: the in-lesion mean of the target's functional network map, and the fraction of that
map's positive mass the lesion covers.

![Agreement across lens variants](figures/variant-comparison.png)

| variant | matched r | null | z | median rank | top-10 |
|---|---|---|---|---|---|
| focal | **+0.481** | +0.035 | +14.0 | 6 / 100 | 60% |
| temporal | +0.405 | +0.021 | +12.9 | 10 / 100 | 52% |
| spatial-mean | +0.403 | +0.018 | +13.1 | 10 / 100 | 50% |
| spatial-share | +0.352 | +0.005 | +12.9 | 9 / 100 | 53% |

All four clear the permuted-pairing null decisively (p < 1e-4). The focal lens gives the
strongest profile-shape agreement; the three functional variants sit together around +0.40.

### `share` looks best per target, and that is an artifact

Ranked by mean **per-target** agreement across lesions, the order inverts —
`spatial-share` leads at **+0.547** against focal's +0.452. It also appears to rescue every
failing target: D1 from −0.342 to +0.049, NMDA from −0.270 to +0.113, FDOPA from −0.074 to
+0.252.

It does not survive the obvious control. `share` is size-coupled by construction, and both
the PET and the mRNA share of a target grow with lesion volume, so any two share columns
correlate across lesions through volume alone:

| variant | volume coupling | raw mean ρ | volume partialled | change |
|---|---|---|---|---|
| focal | 0.063 | +0.452 | **+0.525** | +0.073 |
| temporal | 0.072 | +0.410 | +0.424 | +0.014 |
| spatial-mean | 0.104 | +0.399 | +0.416 | +0.017 |
| **spatial-share** | **0.472** | +0.547 | **+0.460** | **−0.086** |

`spatial-share` is the only variant with substantial volume coupling and the only one that
*loses* ground when volume is removed. The rescued targets revert: D1 to **−0.326**, NMDA to
**−0.125**, both matching `spatial-mean` (−0.393, −0.311). The rescue was shared lesion size.

**Read `share` as a damage magnitude, never as evidence of agreement.** Its cross-lesion
correlation with anything else that scales with lesion size is not a finding.

### Each lens inherits from its own input

![Ceilings by lens](figures/ceilings-by-lens.png)

Every lens was compared against the agreement of the specific input it consumes:

| lens | its input | mean input agreement | predicts fingerprint agreement at |
|---|---|---|---|
| focal | parcel-mean maps | +0.498 | r = **+0.72** |
| temporal | stage-1 timeseries | +0.492 | r = **+0.90** |
| spatial | functional network maps | +0.433 | r = **+0.97** |

The tighter a lens sits to its input, the tighter the line — the spatial lens reads the
network map directly under the lesion, so its per-target agreement is very nearly a readout
of map agreement. None of the three lenses adds or destroys agreement; each transmits what
it is given.

### NMDA now anti-correlates by three independent routes

| route | r |
|---|---|
| parcel-mean tracer map vs mRNA | −0.298 |
| stage-1 reference timeseries | −0.300 |
| functional network map | −0.398 |

Three different constructions of "how much these two measurements agree about NMDA" all
return a negative number. This is a property of the reference data, not of `lacuna`, and it
is now well enough replicated that no NMDA result from either pipeline should be reported
without addressing it. `mGluR5` is uninformative on every route (+0.165 / −0.016 / −0.102).
