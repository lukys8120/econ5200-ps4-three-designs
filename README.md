# Three Designs, One Question

**ECON 5200 · Causal Machine Learning & Applied Analytics · Problem Set 4**

## Objective

A workforce nonprofit wants to know whether its job-placement programme raises participants' earnings, after its board was shown a raw comparison in which participants earn less. I built a simulated world with a known answer, ran three identification strategies on it, and defended one of them for the board.

## Methodology

- Simulated 20,000 workers across 25 offices with a hidden motivation that raises both enrolment and earnings, targeting of low prior earners, an instrument (living near an office), a fuzzy eligibility cutoff at prior earnings of 25, and an office-level earnings shock. I recorded the true effect each design targets.
- **Selection on observables:** OLS on age, education and prior earnings, with a Cinelli–Hazlett sensitivity analysis benchmarked against education.
- **Instrumental variables:** 2SLS with living near an office as the instrument, the first stage and its F reported first and read against 104.7.
- **Fuzzy regression discontinuity:** the running variable recentred so eligible workers sit on the right, both jumps and their ratio, the robust row, half, once and twice the bandwidth, a density test and covariate continuity checks.
- Diagnostics on the chosen RD: residuals, influence, and default against office-clustered standard errors.
- Shipped `src/identification.py`, one interface for the three estimators, each tested against its own target in a world where its assumption holds.
- Ran a specification curve over 270 RD specifications (bandwidth, standard errors, sample) with AI, and wrote a board memo.

## Key Findings

**The raw comparison has the wrong sign.** Enrolees earn 10.89 less than non-enrolees, while the true average effect is +1.75. Targeting low prior earners outweighs the pull of motivation.

**Each design recovers its own target only where its assumption holds.**

| Design | Estimate | Its target (truth) |
|---|---|---|
| Selection on observables | 3.04 (SE 0.09) | average effect, 1.75 |
| IV (near an office) | 2.67 (SE 0.42), first-stage F 1015.7 | complier effect, 2.21 |
| Fuzzy RD (cutoff at 25) | 1.85, robust CI [0.80, 2.80] | effect at the cutoff, 2.07 |

Adjustment is biased upward by hidden motivation, and a confounder as strong as education would explain only 0.18 of the gap.

**I chose the fuzzy RD.** Its assumption is the only one the data can check, and both checks pass (density p = 0.56, no jump in age or education). The estimate is stable across bandwidths (1.61 to 1.92).

**Its significance depends on the office shock.** Clustering by office leaves the estimate at 1.85 but widens the robust CI to [−1.39, 4.99], which includes zero. The specification curve found this to be the only choice that flips significance, while bandwidth, trimming and dropping any one office do not.

## Repository Contents

| File | Description |
|---|---|
| `Econ_5200_PS4.ipynb` | Full problem set notebook with rendered output |
| `src/identification.py` | Selection on observables, IV and fuzzy RD estimators behind one interface, with a self-test of each against its own target |
| `ai-appendix.md` | Phase 4 AI transcript: both prompt versions, the raw replies and the changes I made |

## Data

- All data are simulated with a fixed seed (`seed = 42`). The parameters and true effects are printed in the notebook's final Truth and headline numbers cell.
