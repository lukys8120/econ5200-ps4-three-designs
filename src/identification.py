"""Three identification strategies behind one interface (ECON 5200 PS4)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
from rdrobust import rdrobust


@dataclass(frozen=True)
class Estimate:
    """What every estimator returns."""

    design: str
    estimand: str
    estimate: float
    se: float
    ci: tuple[float, float]
    n: int

    def __str__(self) -> str:
        lo, hi = self.ci
        return (f"{self.design}: {self.estimate:.2f} (SE {self.se:.2f}, "
                f"95% CI [{lo:.2f}, {hi:.2f}]) -> {self.estimand}")


class Estimator(ABC):
    """Shared interface: set column names in __init__, then call fit(df)."""

    design: str
    estimand: str

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> Estimate:
        """Estimate the effect of treatment on outcome from df."""


# your estimator for selection on observables
class SelectionOnObservables(Estimator):
    """OLS of outcome on treatment plus observed pre-treatment covariates.

    Targets the average effect if treatment is as good as random given the
    covariates and effect heterogeneity is unrelated to treatment given them.
    """

    design = "Selection on observables"
    estimand = "average effect"

    def __init__(self, outcome: str, treatment: str, covariates: Sequence[str]) -> None:
        self.outcome = outcome
        self.treatment = treatment
        self.covariates = list(covariates)

    def fit(self, df: pd.DataFrame) -> Estimate:
        rhs = " + ".join([self.treatment, *self.covariates])
        res = smf.ols(f"{self.outcome} ~ {rhs}", df).fit(cov_type="HC1")
        lo, hi = res.conf_int().loc[self.treatment]
        return Estimate(self.design, self.estimand, float(res.params[self.treatment]),
                        float(res.bse[self.treatment]), (float(lo), float(hi)), int(res.nobs))


# your IV estimator (distance as the instrument)
class InstrumentalVariable(Estimator):
    """2SLS with a binary instrument (living near an office) for treatment.

    Targets the complier effect if the instrument is as good as random,
    affects the outcome only through treatment, and pushes no one out of it.
    """

    design = "IV (near an office)"
    estimand = "complier effect (distance)"

    def __init__(self, outcome: str, treatment: str, instrument: str,
                 covariates: Sequence[str] = ()) -> None:
        self.outcome = outcome
        self.treatment = treatment
        self.instrument = instrument
        self.covariates = list(covariates)

    def fit(self, df: pd.DataFrame) -> Estimate:
        exog = " + ".join(["1", *self.covariates])
        formula = f"{self.outcome} ~ {exog} + [{self.treatment} ~ {self.instrument}]"
        res = IV2SLS.from_formula(formula, df).fit(cov_type="robust")
        lo, hi = res.conf_int().loc[self.treatment]
        return Estimate(self.design, self.estimand, float(res.params[self.treatment]),
                        float(res.std_errors[self.treatment]), (float(lo), float(hi)),
                        int(res.nobs))


# your fuzzy RD estimator (the eligibility cutoff)
class FuzzyRD(Estimator):
    """Fuzzy RD via rdrobust: jump in outcome over jump in treatment at the cutoff.

    Recentres so the eligible side sits on the right, and reports the
    conventional estimate with the robust bias-corrected SE and CI. Targets
    the effect for compliers at the cutoff if nothing else jumps there.
    """

    design = "Fuzzy RD (eligibility cutoff)"
    estimand = "effect at the cutoff"

    def __init__(self, outcome: str, treatment: str, running: str, cutoff: float,
                 eligible_below: bool = True, h: Optional[float] = None,
                 cluster: Optional[str] = None) -> None:
        self.outcome = outcome
        self.treatment = treatment
        self.running = running
        self.cutoff = cutoff
        self.eligible_below = eligible_below
        self.h = h
        self.cluster = cluster

    def fit(self, df: pd.DataFrame) -> Estimate:
        dist = df[self.running] - self.cutoff
        if self.eligible_below:
            dist = -dist
        kwargs: dict = {}
        if self.h is not None:
            kwargs["h"] = self.h
        if self.cluster is not None:
            kwargs["cluster"] = df[self.cluster]
        r = rdrobust(df[self.outcome], dist, c=0, fuzzy=df[self.treatment], **kwargs)
        return Estimate(self.design, self.estimand, float(r.coef.iloc[0, 0]),
                        float(r.se.iloc[2, 0]),
                        (float(r.ci.iloc[2, 0]), float(r.ci.iloc[2, 1])), int(len(df)))


def simulate_world(n: int = 20_000, seed: int = 42, cutoff: float = 25.0,
                   n_offices: int = 25) -> tuple[pd.DataFrame, dict[str, float]]:
    """Phase 1 world: IV and RD assumptions hold by construction.

    Distance and office shocks are independent of motivation, and motivation
    is smooth in prior earnings at the cutoff. Same draws as Phase 1.
    """
    rng = np.random.default_rng(seed)
    motivation = rng.normal(0, 1, n)
    age = 40 + 3*motivation + rng.normal(0, 8, n)
    educ = 12 + motivation + rng.normal(0, 2, n)
    prior = 30 + 4*motivation + rng.normal(0, 10, n)
    eligible = (prior < cutoff).astype(int)
    office = rng.integers(0, n_offices, n)
    distance = rng.exponential(10, n)
    near = (distance < 10).astype(int)
    pull = -0.8 + 0.8*motivation - 0.03*(prior - cutoff) + rng.normal(0, 1, n)
    push = 1.5
    enrol = (eligible * (pull + push*near > 0)).astype(int)
    effect = np.maximum(2 - 0.05*(prior - cutoff) + 0.4*motivation, 0.1)
    office_shock = rng.normal(0, 2, n_offices)
    earnings = (10 + 2*motivation + 0.9*prior + office_shock[office]
                + effect*enrol + rng.normal(0, 3, n))
    df = pd.DataFrame(dict(age=age, educ=educ, prior=prior, eligible=eligible,
                           office=office, distance=distance, near=near,
                           enrol=enrol, earnings=earnings))
    complier = (eligible == 1) & (pull <= 0) & (pull + push > 0)
    at_cut = (np.abs(prior - cutoff) < 1.0) & (pull + push*near > 0)
    truth = {"average effect": float(effect.mean()),
             "complier effect (distance)": float(effect[complier].mean()),
             "effect at the cutoff": float(effect[at_cut].mean())}
    return df, truth


def simulate_soo_world(n: int = 20_000, seed: int = 42, cutoff: float = 25.0,
                       n_offices: int = 25) -> tuple[pd.DataFrame, dict[str, float]]:
    """World where selection on observables holds by construction.

    No hidden motivation and no eligibility rule: enrolment depends only on
    observed covariates, and effects vary independently of everything else.
    """
    rng = np.random.default_rng(seed)
    age = 40 + rng.normal(0, 8, n)
    educ = 12 + rng.normal(0, 2, n)
    prior = 30 + rng.normal(0, 10, n)
    office = rng.integers(0, n_offices, n)
    pull = -0.5 - 0.05*(prior - cutoff) + 0.1*(educ - 12) + rng.normal(0, 1, n)
    enrol = (pull > 0).astype(int)
    effect = 2 + 0.5*rng.normal(0, 1, n)
    office_shock = rng.normal(0, 2, n_offices)
    earnings = (10 + 0.9*prior + 0.5*(educ - 12) + office_shock[office]
                + effect*enrol + rng.normal(0, 3, n))
    df = pd.DataFrame(dict(age=age, educ=educ, prior=prior, office=office,
                           enrol=enrol, earnings=earnings))
    return df, {"average effect": float(effect.mean())}


def self_test(n: int = 100_000, seed: int = 0, z: float = 3.0) -> None:
    """Assert each estimator lands within z SEs of its own target, in a world
    where its own assumption holds."""
    covs = ["age", "educ", "prior"]
    soo_df, soo_truth = simulate_soo_world(n, seed)
    df, truth = simulate_world(n, seed)
    checks = [
        (SelectionOnObservables("earnings", "enrol", covs).fit(soo_df),
         soo_truth["average effect"]),
        (InstrumentalVariable("earnings", "enrol", "near", covs).fit(df),
         truth["complier effect (distance)"]),
        (FuzzyRD("earnings", "enrol", "prior", 25.0).fit(df),
         truth["effect at the cutoff"]),
    ]
    for est, target in checks:
        print(f"{est} | target {target:.2f}")
        assert abs(est.estimate - target) <= z * est.se, f"{est.design} missed its target"
    print("All three designs recover their own targets.")


if __name__ == "__main__":
    self_test()  # each estimator asserted against its own target, on a world where its assumption holds
