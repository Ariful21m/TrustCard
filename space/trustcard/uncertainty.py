"""Conformal prediction sets, recalibration for a new hospital, and subgroup (fairness) analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import _check, auroc, calibration_intercept, expit, logit, threshold_metrics


# ---------------------------------------------------------------------------------------- conformal
class ConformalClassifier:
    """Class-conditional (Mondrian) split conformal prediction for a binary risk model.

    Calibrated on held-out risks, each outcome gets its own threshold, so the set contains the true outcome
    with probability at least 1 - alpha separately for patients with and without disease, as long as new patients
    come from the same population as the calibration patients.
    """

    def __init__(self, alpha: float = 0.1):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha

    def fit(self, y, p) -> "ConformalClassifier":
        y, p = _check(y, p)
        self.qhat = {}
        for c in (0, 1):
            s = np.sort(1 - (p[y == 1] if c == 1 else 1 - p[y == 0]))   # nonconformity = 1 - P(true class)
            n = len(s)
            k = int(np.ceil((n + 1) * (1 - self.alpha)))
            self.qhat[c] = float(s[k - 1]) if k <= n else 1.0
        self.n_cal = {c: int(np.sum(y == c)) for c in (0, 1)}
        return self

    def predict_sets(self, p) -> list[set]:
        p = np.asarray(p, float).ravel()
        return [{c for c in (0, 1) if 1 - (pi if c == 1 else 1 - pi) <= self.qhat[c] + 1e-12} for pi in p]

    @staticmethod
    def describe(s: set) -> str:
        return {frozenset({1}): "Likely disease", frozenset({0}): "Likely no disease",
                frozenset({0, 1}): "Uncertain: both outcomes plausible",
                frozenset(): "Unusual: neither outcome fits well"}[frozenset(s)]

    def risk_bands(self) -> tuple[float, float]:
        """(lo, hi): 'disease' is in the set when risk >= lo, 'no disease' when risk <= hi.

        If lo <= hi, risks below lo give {no disease}, above hi give {disease}, and in between both (uncertain).
        If lo > hi, risks strictly between hi and lo give an empty set.
        """
        return 1 - self.qhat[1], self.qhat[0]

    def evaluate(self, y, p) -> dict:
        y, p = _check(y, p)
        sets = self.predict_sets(p)
        cover = np.array([int(t) in s for t, s in zip(y, sets)])
        size = np.array([len(s) for s in sets])
        return {"coverage": float(cover.mean()),
                "coverage_disease": float(cover[y == 1].mean()) if (y == 1).any() else float("nan"),
                "coverage_no_disease": float(cover[y == 0].mean()) if (y == 0).any() else float("nan"),
                "uncertain": float(np.mean(size == 2)), "single": float(np.mean(size == 1)),
                "empty": float(np.mean(size == 0)), "target": 1 - self.alpha}


# ---------------------------------------------------------------------------------------- recalibration
class Recalibrator:
    """Update a model's risks for a new hospital from a small local sample.

    method="intercept": shift all log-odds by one constant (fixes risks that are too high or low on average,
    e.g. a different disease prevalence). method="logistic": also rescale the log-odds (fixes risks that are too
    extreme or too cautious). The ranking of patients, and so the AUROC, never changes.
    """

    def __init__(self, method: str = "intercept"):
        if method not in ("intercept", "logistic"):
            raise ValueError("method must be 'intercept' or 'logistic'")
        self.method = method

    def fit(self, y, p) -> "Recalibrator":
        from .metrics import fit_recalibration
        y, p = _check(y, p)
        both = 0 < y.sum() < len(y)
        self.a, self.b = fit_recalibration(y, p, slope=(self.method == "logistic" and both))
        return self

    def transform(self, p) -> np.ndarray:
        return expit(self.a + self.b * logit(p))


def recalibration_experiment(y, p, local_fraction: float = 0.3, repeats: int = 200, method: str = "intercept",
                             seed: int = 0) -> dict:
    """Repeatedly use a random local sample to recalibrate, and measure calibration on the remaining patients."""
    from .metrics import observed_expected
    y, p = _check(y, p)
    rng = np.random.default_rng(seed)
    before, after, a_before, a_after = [], [], [], []
    n_local = max(10, int(round(local_fraction * len(y))))
    for _ in range(repeats):
        idx = rng.permutation(len(y))
        loc, rest = idx[:n_local], idx[n_local:]
        if y[loc].min() == y[loc].max() or y[rest].min() == y[rest].max():
            continue
        r = Recalibrator(method).fit(y[loc], p[loc])
        q = r.transform(p[rest])
        before.append(observed_expected(y[rest], p[rest])); after.append(observed_expected(y[rest], q))
        a_before.append(calibration_intercept(y[rest], p[rest])); a_after.append(calibration_intercept(y[rest], q))
    return {"n_local": n_local, "repeats": len(before),
            "o_e_before": float(np.median(before)), "o_e_after": float(np.median(after)),
            "intercept_before": float(np.median(a_before)), "intercept_after": float(np.median(a_after)),
            "intercept_after_iqr": (float(np.quantile(a_after, 0.25)), float(np.quantile(a_after, 0.75)))}


# ---------------------------------------------------------------------------------------- subgroups
def subgroup_table(y, p, groups: pd.Series, threshold: float = 0.5, min_n: int = 10) -> pd.DataFrame:
    """Per-group size, prevalence, AUROC, calibration and error rates at a threshold."""
    y, p = _check(y, p)
    g = pd.Series(np.asarray(groups)).astype(str).to_numpy()
    rows = []
    for level in sorted(set(g)):
        m = g == level
        yy, pp = y[m], p[m]
        tm = threshold_metrics(yy, pp, threshold)
        both = 0 < yy.sum() < len(yy)
        rows.append({"group": level, "n": int(m.sum()), "prevalence": float(yy.mean()), "mean risk": float(pp.mean()),
                     "observed/expected": float(yy.sum() / max(pp.sum(), 1e-9)),
                     "AUROC": auroc(yy, pp) if both and m.sum() >= min_n else float("nan"),
                     "sensitivity": tm["sensitivity"], "specificity": tm["specificity"],
                     "missed disease (FNR)": 1 - tm["sensitivity"] if np.isfinite(tm["sensitivity"]) else float("nan")})
    return pd.DataFrame(rows)


def subgroup_gaps(table: pd.DataFrame) -> dict:
    """Largest between-group differences: the numbers fairness reviews look at first."""
    def gap(col):
        v = table[col].dropna()
        return float(v.max() - v.min()) if len(v) > 1 else float("nan")
    return {"sensitivity_gap": gap("sensitivity"), "specificity_gap": gap("specificity"), "auroc_gap": gap("AUROC"),
            "o_e_gap": gap("observed/expected")}
