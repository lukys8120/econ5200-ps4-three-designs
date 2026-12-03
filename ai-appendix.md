# AI Appendix: Phase 4

*Model and date:* Claude Opus 5.5 (claude.ai chat), December 2, 2026

## Task 4.1: The specification surface

*Version 1 prompt (as given, sent once as written):*

````text
[Prep] Act as an applied economist who has been asked to referee an
impact evaluation for a foundation board.

[Request] I have three identification strategies on the same question:
covariate adjustment, IV using distance to office, and RD on an
eligibility cutoff. Write Python that runs a specification curve --
every reasonable combination of covariate set, bandwidth, and sample
restriction -- and plots the resulting estimates ordered by magnitude
with their confidence intervals, annotated by which choices produced
each one.

[Iterate] numpy, pandas, statsmodels, matplotlib. Reuse my data frame
and my estimator functions from src/identification.py.

[Mechanism Check] Explain what a specification curve can establish and
what it cannot -- in particular why a curve that is mostly positive is
not evidence that the effect is positive.

[Evaluate] Looking at my curve, which single analytical choice moves
the estimate most? That is the assumption my report has to defend.
````

*Reply (raw, pasted):*

````markdown
**Setup:** I couldn't see `src/identification.py`, so I guessed the function names and arguments in the ADAPTER block (`estimate_ols/iv/rd`, `load_data`). Rename them to match yours. Each wrapper only needs to return the treatment coefficient and SE, as a tuple, a dict, or a statsmodels result. I tested the script end to end on mock estimators. It writes `spec_curve.png`, `spec_curve_results.csv`, and a table of which choices drive the estimate.

**What a specification curve can establish**
- How sensitive the estimate is to defensible analyst choices, which makes cherry-picking visible.
- Which choice drives the variation (the indicator panel plus `driver_table`).
- Whether a published headline number is typical or an outlier among reasonable alternatives.

**What it cannot establish, and why "mostly positive" proves nothing**
- **The specs aren't independent.** They use the same data and the same identifying assumption. Fifty positive specs are closer to one replication than to fifty.
- **A shared bias moves every point.** If OLS has unobserved confounding, or distance to office violates exclusion (it likely correlates with rurality and income), every spec inherits that bias. The curve then tightens around the wrong number, and robustness looks like confirmation.
- **The share of positive specs is arbitrary.** Adding near-duplicate covariate sets changes the share without adding information.
- **Specs aren't weighted by plausibility.** A bad bandwidth counts the same as the optimal one.
- **Pointwise CIs aren't a joint test.** You need inference under the null, for example the permutation test in Simonsohn, Simmons & Nelson (2020).
- **The three designs estimate different things.** OLS gives an ATE under selection on observables, IV a complier LATE, and RD a local effect at the cutoff. Disagreement between them can be real heterogeneity, not fragility.

**Evaluate:** You haven't shared your curve yet. Run the script and paste the driver table, and I'll identify the choice.
- Expect `strategy` to dominate the "all" rows. That's an estimand difference, so don't treat it as the assumption to defend.
- The answer to look for is the "Biggest within-design mover" line. It's the choice with the largest shift measured in SEs, and especially one where `sign_flip` is True. In RD that's usually bandwidth; in IV, usually the covariate set.

[Attached file: spec_curve.py]

```python
"""
spec_curve.py - specification curve across covariate adjustment, IV, and RD.
Place in repo root. Edit CONFIG and ADAPTER, then run: python spec_curve.py
"""
import sys, itertools
from pathlib import Path
from statistics import NormalDist
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

# ---------------- CONFIG ----------------
Y, D, Z = "outcome", "treated", "dist_office"     # outcome, treatment, instrument
RUN, CUTOFF = "score", 0.0                         # RD running variable and cutoff

COV_SETS = {
    "none": [],
    "demog": ["age", "female", "educ"],
    "demog+econ": ["age", "female", "educ", "income", "urban"],
}
BANDWIDTHS = [0.5, 1.0, 1.5, 2.0]                  # RD only; e.g. 0.5x-2x your MSE-optimal h
SAMPLES = {
    "full": lambda d: d,
    "trim_y_1pct": lambda d: d[d[Y].between(d[Y].quantile(.01), d[Y].quantile(.99))],
    "complete_cases": lambda d: d.dropna(subset=[Y, D] + COV_SETS["demog+econ"]),
}
ALPHA = 0.05
DIMS = ["strategy", "covariates", "bandwidth", "sample"]

# ---------------- ADAPTER (rename to your functions/args) ----------------
from src.identification import load_data, estimate_ols, estimate_iv, estimate_rd

def _unpack(res, name=D):
    """Accepts (beta, se), {'beta','se'}, or a statsmodels/linearmodels result."""
    if isinstance(res, (tuple, list)):
        return float(res[0]), float(res[1])
    if isinstance(res, dict):
        return float(res["beta"]), float(res["se"])
    se = getattr(res, "bse", None)
    se = res.std_errors if se is None else se
    return float(res.params[name]), float(se[name])

ESTIMATORS = {
    "OLS": lambda d, c, h: _unpack(estimate_ols(d, y=Y, d=D, controls=c)),
    "IV":  lambda d, c, h: _unpack(estimate_iv(d, y=Y, d=D, z=Z, controls=c)),
    "RD":  lambda d, c, h: _unpack(estimate_rd(d, y=Y, running=RUN, cutoff=CUTOFF,
                                               bandwidth=h, controls=c)),
}

# ---------------- RUN ----------------
def build_grid():
    for s, c, smp in itertools.product(ESTIMATORS, COV_SETS, SAMPLES):
        for h in (BANDWIDTHS if s == "RD" else [None]):
            yield dict(strategy=s, covariates=c, sample=smp, bandwidth=h)

def run_curve(df):
    z = NormalDist().inv_cdf(1 - ALPHA / 2)
    rows = []
    for spec in build_grid():
        try:
            b, se = ESTIMATORS[spec["strategy"]](SAMPLES[spec["sample"]](df),
                                                 COV_SETS[spec["covariates"]], spec["bandwidth"])
            rows.append({**spec, "beta": b, "se": se})
        except Exception as e:
            print(f"skipped {spec}: {e}")
    r = pd.DataFrame(rows)
    r["bandwidth"] = r["bandwidth"].map(lambda h: "n/a" if pd.isna(h) else f"{h:g}")
    r["lo"], r["hi"] = r.beta - z * r.se, r.beta + z * r.se
    r["sig"] = (r.lo > 0) | (r.hi < 0)
    return r.sort_values("beta").reset_index(drop=True)

# ---------------- PLOT ----------------
def plot_curve(r, path="spec_curve.png"):
    x = np.arange(len(r))
    levels = [(d, v) for d in DIMS for v in sorted(r[d].unique(), key=str)]
    col = np.where(r.sig, np.where(r.beta > 0, "tab:blue", "tab:red"), "grey")
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(max(8, .14 * len(r)), 4 + .22 * len(levels)),
                                 gridspec_kw={"height_ratios": [3, max(1, .15 * len(levels))]})
    a1.vlines(x, r.lo, r.hi, color=col, alpha=.5, lw=1)
    a1.scatter(x, r.beta, c=col, s=12, zorder=3)
    a1.axhline(0, color="k", lw=.8)
    a1.axhline(r.beta.median(), color="k", ls="--", lw=.8, label=f"median = {r.beta.median():.3f}")
    a1.set_ylabel(f"Effect of {D} ({1 - ALPHA:.0%} CI)")
    a1.legend(frameon=False, loc="upper left")
    for j, (d, v) in enumerate(levels):
        on = (r[d] == v).to_numpy()
        a2.scatter(x[on], np.full(on.sum(), j), c=col[on], s=10, marker="s")
    a2.set_yticks(range(len(levels)), [f"{d}: {v}" for d, v in levels], fontsize=7)
    for b in np.cumsum([r[d].nunique() for d in DIMS])[:-1]:
        a2.axhline(b - .5, color="lightgrey", lw=.8)
    a2.set_ylim(len(levels) - .5, -.5)
    a2.set_xlabel("Specification (ranked by estimate)")
    a2.set_xticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return fig

# ---------------- WHICH CHOICE MOVES THE ESTIMATE ----------------
def driver_table(r):
    """eta2: share of estimate variance explained by the choice alone.
    range_in_se: spread of group medians, in units of the median SE."""
    def summ(d, scope, dims):
        out, tot = [], ((d.beta - d.beta.mean()) ** 2).sum()
        for dim in dims:
            if d[dim].nunique() < 2:
                continue
            med = d.groupby(dim).beta.median()
            out.append(dict(scope=scope, choice=dim,
                            eta2=((d.groupby(dim).beta.transform("mean") - d.beta.mean()) ** 2).sum() / tot,
                            median_range=med.max() - med.min(),
                            range_in_se=(med.max() - med.min()) / d.se.median(),
                            low=med.idxmin(), high=med.idxmax(),
                            sign_flip=bool((med > 0).any() and (med < 0).any())))
        return out
    rows = summ(r, "all", ["strategy", "covariates", "sample"])  # bandwidth nested in RD
    for s, d in r.groupby("strategy"):
        rows += summ(d, s, DIMS[1:])
    return pd.DataFrame(rows).sort_values(["scope", "eta2"], ascending=[True, False])

if __name__ == "__main__":
    res = run_curve(load_data())
    res.to_csv("spec_curve_results.csv", index=False)
    plot_curve(res)
    drv = driver_table(res)
    print(drv.to_string(index=False, float_format="%.3f"))
    w = drv[drv.scope != "all"].sort_values("range_in_se", ascending=False).iloc[0]
    print(f"\nBiggest within-design mover: {w.choice} in {w.scope} "
          f"({w.low} -> {w.high}, {w.range_in_se:.1f} SEs, sign flip: {w.sign_flip})")
```
````

*Version 2 prompt (revised for my setup):*

````text
[Prep] Act as an applied economist who has been asked to referee an
impact evaluation for a foundation board.

[Request] I run three designs on the same simulated data: covariate
adjustment, IV with a binary instrument (living near an office), and a
fuzzy RD at an eligibility cutoff on prior earnings. I chose the fuzzy
RD for the board. Write a specification curve for it, run inside my
Jupyter notebook (no __file__, no saved files, show the plot inline).
Vary: bandwidth as 0.5, 0.75, 1, 1.5 and 2 times my MSE-optimal h;
standard errors default vs clustered by office; and sample (full,
earnings trimmed at 1%/99%, and leave-one-office-out). Plot estimates
ranked by size with their robust 95% CIs, an indicator panel showing
which choices produced each, a line at zero, and a line at the true
effect at the cutoff. Also show OLS and IV across covariate sets
(none; age+educ; age+educ+prior) as a separate reference panel, not
pooled with the RD.

[Iterate] My objects: df has columns earnings, enrol, near, prior,
age, educ, office. cutoff = 25.0, eligible below it. rd_fuzzy is my
rdrobust fit (h = rd_fuzzy.bws.iloc[0, 0]). truth is a dict with keys
'average effect', 'complier effect (distance)', 'effect at the cutoff'.
From src.identification (already imported as ident): FuzzyRD(outcome,
treatment, running, cutoff, eligible_below=True, h=None, cluster=None),
SelectionOnObservables(outcome, treatment, covariates) and
InstrumentalVariable(outcome, treatment, instrument, covariates), each
with .fit(df) returning an Estimate with .estimate, .se, .ci (robust
for RD) and .n. Use .ci directly; do not rebuild it from se. Do not
change src/identification.py. numpy, pandas, matplotlib only.

[Mechanism Check] Explain what a specification curve can establish and
what it cannot -- in particular why a curve that is mostly positive is
not evidence that the effect is positive, given that every RD
specification here shares the same no-sorting assumption.

[Evaluate] Print a table of how far each choice moves the RD estimate
and whether it changes significance. Which single analytical choice
moves the estimate or its inference most? That is the assumption my
report has to defend.
````

*Reply (raw, pasted):*

````markdown
Paste the file's contents into one cell. It reuses your objects, saves nothing, and shows the plot inline. I tested it against mocks of your interfaces.

**Choices I made:**
- **Cluster argument:** `cluster="office"` assumes `FuzzyRD` takes a column name. If it takes an array, change `VCOV`.
- **Fixed h:** the trimmed and leave-one-office-out samples keep h fixed at your full-sample h*. Otherwise each sample would re-select its own h, and the sample effect would be confounded with bandwidth.
- **CIs:** `.ci` is used as returned. Robust CIs are centered on the bias-corrected estimate, so a point can sit off-center in its interval. That's expected.
- **Evaluation table:** it moves one choice at a time away from the board spec (1h, default SE, full sample). For each choice it shows:
  - the estimate shift in baseline SEs;
  - the CI endpoint shift, which captures clustering effects that leave the point estimate unchanged;
  - whether significance flips;
  - whether the CI still covers the true effect.

**What the curve can establish**
- How sensitive the estimate is to bandwidth, SE type and sample.
- Whether the board spec is typical or an outlier on the curve.
- Whether one office drives the result (leave-one-office-out).

**What it cannot establish**
- **No-sorting is held fixed in every spec.** If people manipulate prior earnings to land just below 25, those below the cutoff differ in unobservables. Every bandwidth, SE type and subsample then compares the same contaminated groups, so the whole curve shifts together. A mostly positive curve shows that the specs agree with each other, not that the effect is positive.
- **Narrow bandwidths don't solve sorting.** They put more weight on exactly the people who sorted.
- **The spec count is mechanically inflated:**
  - Each SE type reuses the same point estimate, so every estimate appears twice.
  - Leave-one-office-out specs are most of the grid.
  - The specs overlap in data, so they aren't independent confirmations.
- **CIs are pointwise.** There is no joint test across specs.
- **The fuzzy design adds an assumption.** It also needs exclusion: crossing 25 affects earnings only through enrolment. No spec varies that.
- **Trimming earnings is itself risky.** Earnings is the outcome, so trimming it selects on a post-treatment variable and can introduce bias of its own.
- **No-sorting is tested outside the curve:**
  - a density test of prior earnings at 25 (`rddensity`);
  - age and educ balance at the cutoff;
  - a donut RD, which is worth adding as a spec dimension because it actually probes sorting.

**Evaluate:** I can't see your output, so paste the printed table and I'll name the choice. In RD the usual pattern is:
- **Bandwidth** moves the estimate most. A flip at 0.5h signals noise or a weak first stage; a flip at 2h signals curvature bias.
- **Clustering** moves inference most. With few offices, cluster-robust SEs are unreliable themselves; a wild cluster bootstrap would be the defensible fix.

Whichever row the script names as the biggest mover is the assumption your report has to defend, alongside no-sorting.

[Attached file: rd_spec_curve.py]

```python
# %% Fuzzy RD specification curve. Paste into one notebook cell.
# Uses your objects: df, cutoff, rd_fuzzy, truth, ident. Saves nothing, plots inline.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

Y, T, RUN, Z, CL = "earnings", "enrol", "prior", "near", "office"
H = float(rd_fuzzy.bws.iloc[0, 0])                      # MSE-optimal h
BW = [0.5, 0.75, 1.0, 1.5, 2.0]
VCOV = {"default": None, "cluster(office)": CL}
COVS = {"none": [], "age+educ": ["age", "educ"], "age+educ+prior": ["age", "educ", "prior"]}
TRUE_RD = truth["effect at the cutoff"]
BASE = dict(bandwidth="1h", vcov="default", subsample="full")   # the board spec

q_lo, q_hi = df[Y].quantile([.01, .99])
SAMPLES = {"full": np.ones(len(df), bool), "trim 1/99": df[Y].between(q_lo, q_hi).to_numpy()}
SAMPLES.update({f"drop office {o}": (df[CL] != o).to_numpy() for o in sorted(df[CL].unique())})

def as_row(e, **spec):
    lo, hi = map(float, np.ravel(e.ci))                  # use .ci as returned (robust for RD)
    return {**spec, "est": float(e.estimate), "se": float(e.se), "lo": lo, "hi": hi, "n": int(e.n)}

# ---- RD grid (h fixed at multiples of the full-sample h, so sample effects are not confounded with h) ----
rows, fails = [], []
for m in BW:
    for vname, cl in VCOV.items():
        for sname, mask in SAMPLES.items():
            spec = dict(bandwidth=f"{m:g}h", vcov=vname, subsample=sname,
                        sample="leave-one-office-out" if sname.startswith("drop") else sname)
            try:
                e = ident.FuzzyRD(outcome=Y, treatment=T, running=RUN, cutoff=cutoff,
                                  eligible_below=True, h=m * H, cluster=cl).fit(df[mask])
                rows.append(as_row(e, **spec))
            except Exception as err:
                fails.append((spec, repr(err)))
rd = pd.DataFrame(rows)
rd["sig"] = (rd.lo > 0) | (rd.hi < 0)
rd["covers_truth"] = (rd.lo <= TRUE_RD) & (rd.hi >= TRUE_RD)
rd = rd.sort_values("est").reset_index(drop=True)

# ---- OLS / IV reference (full sample, default SEs) ----
ref = pd.DataFrame(
    [as_row(ident.SelectionOnObservables(Y, T, c).fit(df), design="OLS", covariates=k) for k, c in COVS.items()]
    + [as_row(ident.InstrumentalVariable(Y, T, Z, c).fit(df), design="IV", covariates=k) for k, c in COVS.items()])

# ---- plot ----
col = np.where(rd.sig, np.where(rd.est > 0, "tab:blue", "tab:red"), "grey")
x = np.arange(len(rd))
is_base = np.logical_and.reduce([rd[k] == v for k, v in BASE.items()])
levels = ([("bandwidth", f"{m:g}h") for m in BW] + [("vcov", v) for v in VCOV]
          + [("sample", s) for s in ["full", "trim 1/99", "leave-one-office-out"]])
prefix = {"bandwidth": "bw", "vcov": "SE", "sample": "sample"}

fig = plt.figure(figsize=(min(16, 7 + .05 * len(rd)), 8))
gs = fig.add_gridspec(2, 2, width_ratios=[3.2, 1], height_ratios=[3, 1.5], hspace=.06, wspace=.3)
a1, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[:, 1])
a2 = fig.add_subplot(gs[1, 0], sharex=a1)

a1.vlines(x, rd.lo, rd.hi, color=col, alpha=.45, lw=1)
a1.scatter(x, rd.est, c=col, s=10, zorder=3)
a1.scatter(x[is_base], rd.est[is_base], marker="*", s=160, c="gold", edgecolor="k", zorder=4,
           label="board spec (1h, default SE, full)")
a1.axhline(0, color="k", lw=.8)
a1.axhline(TRUE_RD, color="green", ls="--", lw=1.2, label=f"true effect at cutoff = {TRUE_RD:.3g}")
a1.set_title(f"Fuzzy RD specification curve: {len(rd)} specs, h* = {H:.3g}")
a1.set_ylabel("Estimate (robust 95% CI)")
a1.legend(frameon=False, fontsize=8)
a1.tick_params(labelbottom=False)

for j, (d, v) in enumerate(levels):
    on = (rd[d] == v).to_numpy()
    a2.scatter(x[on], np.full(on.sum(), j), c=col[on], s=6, marker="s")
a2.set_yticks(range(len(levels)), [f"{prefix[d]}: {v}" for d, v in levels], fontsize=8)
for b in (len(BW) - .5, len(BW) + len(VCOV) - .5):
    a2.axhline(b, color="lightgrey", lw=.8)
a2.set_ylim(len(levels) - .5, -.5)
a2.set_xticks([])
a2.set_xlabel("RD specification (ranked by estimate)")

yy = np.arange(len(ref))[::-1]
rc = np.where(ref.design == "OLS", "tab:purple", "tab:orange")
a3.hlines(yy, ref.lo, ref.hi, color=rc, lw=2, alpha=.6)
a3.scatter(ref.est, yy, c=rc, zorder=3)
a3.set_yticks(yy, ref.design + ": " + ref.covariates, fontsize=8)
a3.axvline(0, color="k", lw=.8)
a3.axvline(truth["average effect"], color="tab:purple", ls="--", lw=1, label="true average effect")
a3.axvline(truth["complier effect (distance)"], color="tab:orange", ls="--", lw=1, label="true complier effect")
a3.axvline(TRUE_RD, color="green", ls=":", lw=1, label="true effect at cutoff")
a3.set_title("Reference only: OLS & IV\n(different estimands, not pooled)", fontsize=10)
a3.legend(frameon=False, fontsize=7, loc="best")
plt.show()

# ---- Evaluate: move one choice at a time away from the board spec ----
base = rd[is_base].iloc[0]
def compare(r, choice, level):
    return dict(choice=choice, level=level, est=r.est, lo=r.lo, hi=r.hi,
                shift_in_se=(r.est - base.est) / base.se,
                ci_shift_in_se=max(abs(r.lo - base.lo), abs(r.hi - base.hi)) / base.se,
                ci_width_ratio=(r.hi - r.lo) / (base.hi - base.lo),
                sig=r.sig, sig_changes=r.sig != base.sig, covers_truth=r.covers_truth)
def at_base(**kw):
    hit = rd[np.logical_and.reduce([rd[k] == kw.get(k, v) for k, v in BASE.items()])]
    return None if hit.empty else hit.iloc[0]

tab = [compare(base, "baseline", "1h | default | full")]
for m in BW[:2] + BW[3:]:
    if (r := at_base(bandwidth=f"{m:g}h")) is not None:
        tab.append(compare(r, "bandwidth", f"{m:g}h"))
for k, lvl in [("vcov", "cluster(office)"), ("subsample", "trim 1/99")]:
    if (r := at_base(**{k: lvl})) is not None:
        tab.append(compare(r, "SE" if k == "vcov" else "sample", lvl))
loo = rd[(rd["sample"] == "leave-one-office-out") & (rd.bandwidth == "1h") & (rd.vcov == "default")]
if len(loo):
    w = loo.loc[(loo.est - base.est).abs().idxmax()]
    tab.append(compare(w, "leave-one-office-out", f"worst: {w['subsample']}"))
tab = pd.DataFrame(tab)
display(tab.round(3))

top = tab[tab.choice != "baseline"].sort_values(["sig_changes", "ci_shift_in_se"], ascending=False).iloc[0]
print(f"Grid: {rd.sig.mean():.0%} of {len(rd)} specs significant; {rd.covers_truth.mean():.0%} of CIs cover the true cutoff effect.")
print(f"LOO: {(loo.sig != base.sig).sum()} of {len(loo)} office drops change significance at the board spec.")
print(f"Biggest mover: {top.choice} = {top.level} (estimate shift {top.shift_in_se:+.2f} SE, "
      f"CI endpoint shift {top.ci_shift_in_se:.2f} SE, significance changes: {top.sig_changes}).")
if fails:
    print(f"{len(fails)} fits failed, first: {fails[0]}")
```
````

*The choice the estimate is most sensitive to:*

**Standard errors clustered by office.** It leaves the fuzzy RD point estimate unchanged (1.846; shift 0.00 SE) but widens the robust 95% CI by a factor of 2.56, from 0.369 to 2.847 to -1.568 to 4.784. That moves the CI endpoints 3.06 baseline SEs and turns a significant effect into an insignificant one. It is the only one-at-a-time change that flips significance, and the indicator panel shows significance across the grid (46% of 270 specs) tracking the SE choice.

The other choices matter less:
- **Bandwidth** moves the point estimate most (0.5h: -0.38 SE), but significance holds at every multiple of h*.
- **Trimming earnings at 1%/99%** leaves the estimate and CI unchanged.
- **Leave-one-office-out:** no single office drop changes significance (0 of 25; worst is office 19, +0.39 SE).

The report therefore has to defend whether outcomes are correlated within offices. Separately, every specification shares the no-sorting assumption at the cutoff of 25, which the curve cannot test. In this simulation all 270 CIs cover the true cutoff effect (2.07).