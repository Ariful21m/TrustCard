import numpy as np
import pytest

from trustcard import metrics as M


def _sim(n=20000, seed=0, a=0.0, b=1.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, n)
    p_true = M.expit(z)
    y = rng.binomial(1, p_true)
    p_model = M.expit((z - a) / b)          # model risks distorted so that the true calibration is (a, b)
    return y, p_model


def test_perfect_calibration_is_recognised():
    y, p = _sim()
    assert abs(M.calibration_intercept(y, p)) < 0.05
    assert abs(M.calibration_slope(y, p) - 1) < 0.05
    assert abs(M.observed_expected(y, p) - 1) < 0.03
    assert M.ece(y, p) < 0.02
    assert M.calibration_verdict(M.summary(y, p, n_boot=0))[0] == "ok"


def test_known_miscalibration_is_recovered():
    y, p = _sim(a=0.8, b=1.0)
    assert abs(M.calibration_intercept(y, p) - 0.8) < 0.08
    y, p = _sim(b=0.5)                      # model log-odds twice too large -> slope 0.5
    assert abs(M.calibration_slope(y, p) - 0.5) < 0.04
    assert M.calibration_verdict(M.summary(y, p, n_boot=0))[0] == "fail"


def test_auroc_and_bootstrap():
    y = np.array([0, 0, 1, 1])
    assert M.auroc(y, [0.1, 0.4, 0.35, 0.8]) == 0.75
    yy, pp = _sim(n=3000)
    lo, hi = M.bootstrap_ci(M.auroc, yy, pp, n_boot=200)
    assert lo < M.auroc(yy, pp) < hi and hi - lo < 0.06
    assert np.isnan(M.auroc([1, 1], [0.2, 0.3]))


def test_net_benefit_by_hand():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.6, 0.1, 0.05])
    # at t = 0.5: TP = 1, FP = 1, n = 5 -> 1/5 - 1/5 * 1 = 0
    assert M.net_benefit(y, p, 0.5) == pytest.approx(0.0)
    # at t = 0.25: TP = 1, FP = 1 -> 0.2 - 0.2 * (1/3)
    assert M.net_benefit(y, p, 0.25) == pytest.approx(0.2 - 0.2 / 3)
    dc = M.decision_curve(y, p, [0.2])
    assert dc["treat_all"][0] == pytest.approx(0.4 - 0.6 * 0.25)


def test_threshold_metrics_and_brier():
    y = np.array([1, 1, 0, 0])
    tm = M.threshold_metrics(y, [0.9, 0.2, 0.6, 0.1], 0.5)
    assert (tm["sensitivity"], tm["specificity"], tm["ppv"], tm["npv"]) == (0.5, 0.5, 0.5, 0.5)
    assert M.brier(y, [1, 1, 0, 0]) == 0 and M.brier_skill(y, [0.5] * 4) == pytest.approx(0)


def test_input_validation():
    with pytest.raises(ValueError):
        M.auroc([0, 1, 2], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        M.brier([0, 1], [0.1, 1.2])
    with pytest.raises(ValueError):
        M.brier([0, 1], [0.1])


def test_calibration_curve_shapes():
    y, p = _sim(n=1000)
    c = M.calibration_curve(y, p, groups=8)
    assert len(c["predicted"]) == 8 and np.all(c["lo"] <= c["observed"]) and np.all(c["observed"] <= c["hi"])
    assert c["n"].sum() == 1000
