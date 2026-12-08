import numpy as np
import pandas as pd
import pytest

from trustcard.metrics import auroc, calibration_intercept, calibration_slope, expit, observed_expected
from trustcard.uncertainty import (ConformalClassifier, Recalibrator, recalibration_experiment, subgroup_gaps,
                                   subgroup_table)


def _data(n, seed, shift=0.0, scale=1.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.4, n)
    y = rng.binomial(1, expit(z))
    return y, expit((z - shift) / scale)


@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_conformal_coverage_holds_for_each_class(alpha):
    covs, cd, cn = [], [], []
    for s in range(200):
        y, p = _data(600, s)
        cf = ConformalClassifier(alpha).fit(y[:300], p[:300])
        r = cf.evaluate(y[300:], p[300:])
        covs.append(r["coverage"]); cd.append(r["coverage_disease"]); cn.append(r["coverage_no_disease"])
    # over 400 replicates the means were 0.901 / 0.801; 200 replicates give a standard error of about 0.002
    assert np.mean(covs) >= 1 - alpha - 0.01
    assert np.mean(cd) >= 1 - alpha - 0.015 and np.mean(cn) >= 1 - alpha - 0.015


def test_risk_bands_agree_with_sets():
    y, p = _data(500, 1)
    cf = ConformalClassifier(0.1).fit(y, p)
    lo, hi = cf.risk_bands()
    for r in np.linspace(0.01, 0.99, 99):
        s = cf.predict_sets([r])[0]
        assert (1 in s) == (r >= lo - 1e-9) and (0 in s) == (r <= hi + 1e-9)
    assert ConformalClassifier.describe({0, 1}).startswith("Uncertain")


def test_recalibration_fixes_shift_and_scale_but_not_ranking():
    y, p = _data(4000, 2, shift=1.0, scale=0.5)
    r = Recalibrator("logistic").fit(y, p)
    q = r.transform(p)
    assert abs(calibration_intercept(y, q)) < 0.05 and abs(calibration_slope(y, q) - 1) < 0.05
    assert auroc(y, q) == pytest.approx(auroc(y, p))
    r0 = Recalibrator("intercept").fit(y, p)
    assert abs(observed_expected(y, r0.transform(p)) - 1) < 0.02
    with pytest.raises(ValueError):
        Recalibrator("isotonic")


def test_recalibration_experiment_uses_held_out_patients():
    y, p = _data(400, 3, shift=-0.8)
    res = recalibration_experiment(y, p, local_fraction=0.3, repeats=50)
    assert res["n_local"] == 120 and res["repeats"] == 50
    assert abs(res["o_e_after"] - 1) < abs(res["o_e_before"] - 1)


def test_subgroup_table_and_gaps():
    y, p = _data(1000, 4)
    g = pd.Series(np.where(np.arange(1000) % 2, "a", "b"))
    t = subgroup_table(y, p, g, threshold=0.5)
    assert list(t["group"]) == ["a", "b"] and t["n"].sum() == 1000
    gaps = subgroup_gaps(t)
    assert gaps["sensitivity_gap"] < 0.1 and gaps["auroc_gap"] < 0.1
