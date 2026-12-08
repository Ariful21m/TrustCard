"""The four-hospital study: develop at Cleveland, validate in Budapest, Long Beach and Switzerland."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import PRESETS, SITES, TARGET, load_all
from .metrics import summary
from .model import RiskModel
from .uncertainty import ConformalClassifier, recalibration_experiment, subgroup_table

SHORT = {"cleveland": "Cleveland", "budapest": "Budapest", "long_beach": "Long Beach", "switzerland": "Switzerland"}
EXTERNAL = ["budapest", "long_beach", "switzerland"]


def age_group(age) -> np.ndarray:
    return np.where(np.asarray(age) < 55, "age < 55", "age ≥ 55")


def sex_group(gender) -> np.ndarray:
    return np.where(np.asarray(gender) == 1, "male", "female")


@dataclass
class Study:
    threshold: float
    alpha: float
    models: dict = field(default_factory=dict)          # preset -> RiskModel (fitted on all Cleveland patients)
    risks: dict = field(default_factory=dict)           # (preset, site) -> risks (Cleveland: out-of-fold)
    outcomes: dict = field(default_factory=dict)        # site -> outcomes
    data: dict = field(default_factory=dict)            # site -> DataFrame
    summaries: dict = field(default_factory=dict)       # preset -> site -> metrics.summary
    recalibration: dict = field(default_factory=dict)   # preset -> site -> method -> experiment
    conformal: dict = field(default_factory=dict)       # preset -> ConformalClassifier
    coverage: dict = field(default_factory=dict)        # preset -> site -> coverage dict

    def table(self, preset: str) -> pd.DataFrame:
        rows = []
        for site in SITES:
            s = self.summaries[preset][site]
            rows.append({"site": SHORT[site] + (" (internal, cross-validated)" if site == "cleveland" else ""),
                         "patients": s["n"], "prevalence": s["prevalence"], "mean predicted risk": s["mean_risk"],
                         "AUROC": s["auroc"], "AUROC 95% CI": f"{s['auroc_lo']:.2f}–{s['auroc_hi']:.2f}",
                         "Brier skill": s["brier_skill"], "calibration intercept": s["cal_intercept"],
                         "calibration slope": s["cal_slope"], "observed/expected": s["o_e"],
                         f"sensitivity @ {self.threshold:.0%}": s["sensitivity"],
                         f"specificity @ {self.threshold:.0%}": s["specificity"]})
        return pd.DataFrame(rows)

    def subgroups(self, preset: str, site: str = "cleveland", by: str = "sex", threshold: float | None = None) -> pd.DataFrame:
        df = self.data[site]
        g = sex_group(df["gender"]) if by == "sex" else age_group(df["age"])
        return subgroup_table(self.outcomes[site], self.risks[(preset, site)], g,
                              self.threshold if threshold is None else threshold)

    def to_dict(self) -> dict:
        return {"threshold": self.threshold, "alpha": self.alpha,
                "C": {k: m.C for k, m in self.models.items()},
                "summaries": self.summaries, "recalibration": self.recalibration, "coverage": self.coverage,
                "conformal_bands": {k: c.risk_bands() for k, c in self.conformal.items()}}


def internal_conformal_coverage(y, p, alpha, repeats=200, seed=0) -> dict:
    """Split the out-of-fold risks in half many times: calibrate on one half, measure coverage on the other."""
    rng = np.random.default_rng(seed)
    cov, unc = [], []
    for _ in range(repeats):
        idx = rng.permutation(len(y))
        a, b = idx[: len(y) // 2], idx[len(y) // 2:]
        res = ConformalClassifier(alpha).fit(y[a], p[a]).evaluate(y[b], p[b])
        cov.append(res["coverage"]); unc.append(res["uncertain"])
    return {"coverage": float(np.mean(cov)), "uncertain": float(np.mean(unc)), "target": 1 - alpha,
            "coverage_disease": float("nan"), "coverage_no_disease": float("nan")}


def run_study(threshold: float = 0.3, alpha: float = 0.1, n_boot: int = 1000, oof_repeats: int = 5,
              recal_repeats: int = 200, seed: int = 0) -> Study:
    data = load_all()
    st = Study(threshold=threshold, alpha=alpha, data=data)
    dev = data["cleveland"]
    for site, df in data.items():
        st.outcomes[site] = df[TARGET].to_numpy()
    for preset, (_, feats) in PRESETS.items():
        m = RiskModel(feats, name=preset).fit(dev, seed=seed)
        st.models[preset] = m
        oof = m.oof_predictions(dev, seed=seed, repeats=oof_repeats)
        st.risks[(preset, "cleveland")] = oof
        for site in EXTERNAL:
            st.risks[(preset, site)] = m.predict(data[site])
        st.summaries[preset], st.recalibration[preset], st.coverage[preset] = {}, {}, {}
        conf = ConformalClassifier(alpha).fit(st.outcomes["cleveland"], oof)
        st.conformal[preset] = conf
        for site in SITES:
            y, p = st.outcomes[site], st.risks[(preset, site)]
            st.summaries[preset][site] = summary(y, p, threshold=threshold, n_boot=n_boot, seed=seed)
            if site == "cleveland":
                st.coverage[preset][site] = internal_conformal_coverage(y, p, alpha, seed=seed)
            else:
                st.coverage[preset][site] = conf.evaluate(y, p)
                st.recalibration[preset][site] = {
                    meth: recalibration_experiment(y, p, local_fraction=0.3, repeats=recal_repeats, method=meth, seed=seed)
                    for meth in ("intercept", "logistic")}
    return st
