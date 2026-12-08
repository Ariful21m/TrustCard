"""Evaluation metrics for binary risk predictions: discrimination, calibration, clinical utility."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def _check(y, p):
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    if len(y) != len(p):
        raise ValueError(f"y has {len(y)} values but p has {len(p)}")
    if len(y) == 0:
        raise ValueError("empty input")
    if not set(np.unique(y)) <= {0.0, 1.0}:
        raise ValueError("outcomes must be 0 or 1")
    if np.any((p < 0) | (p > 1)) or np.any(np.isnan(p)):
        raise ValueError("risks must be probabilities in [0, 1]")
    return y, p


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-np.clip(np.asarray(z, float), -500, 500)))


def auroc(y, p) -> float:
    y, p = _check(y, p)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def bootstrap_ci(fn, y, p, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval, resampling patients (stratified by outcome)."""
    y, p = _check(y, p)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) if len(pos) and len(neg) \
            else rng.integers(0, len(y), len(y))
        v = fn(y[idx], p[idx])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def brier(y, p) -> float:
    y, p = _check(y, p)
    return float(np.mean((p - y) ** 2))


def brier_skill(y, p) -> float:
    """1 - Brier / Brier of always predicting the observed prevalence. 0 = no better than prevalence."""
    y, p = _check(y, p)
    ref = np.mean((y.mean() - y) ** 2)
    return float(1 - brier(y, p) / ref) if ref > 0 else float("nan")


def fit_recalibration(y, p, slope: bool = True) -> tuple[float, float]:
    """Maximum-likelihood fit of logit(P(y=1)) = a + b * logit(p); with slope=False, b is fixed at 1.

    Newton's method with step halving, so every step increases the likelihood and extreme risks cannot make
    the fit diverge.
    """
    y, p = _check(y, p)
    lp = logit(p)

    def loglik(a, b):
        eta = a + b * lp
        return float(np.sum(y * eta - np.logaddexp(0, eta)))

    a, b = 0.0, 1.0
    ll = loglik(a, b)
    for _ in range(200):
        q = expit(a + b * lp)
        w = q * (1 - q)
        r = y - q
        if slope:
            g = np.array([r.sum(), (r * lp).sum()])
            H = np.array([[w.sum(), (w * lp).sum()], [(w * lp).sum(), (w * lp * lp).sum()]]) + 1e-9 * np.eye(2)
            step = np.linalg.solve(H, g)
        else:
            step = np.array([r.sum() / max(w.sum(), 1e-12), 0.0])
        t = 1.0
        while t > 1e-6:
            a1, b1 = a + t * step[0], b + t * step[1]
            ll1 = loglik(a1, b1)
            if ll1 >= ll - 1e-12:
                break
            t /= 2
        moved = max(abs(a1 - a), abs(b1 - b))
        a, b, ll = a1, b1, ll1
        if moved < 1e-10:
            break
    return float(a), float(b)


def calibration_intercept(y, p) -> float:
    """Calibration-in-the-large: a in logit(P(y=1)) = a + logit(p). 0 is ideal; > 0 means risks are too low."""
    return fit_recalibration(y, p, slope=False)[0]


def calibration_slope(y, p) -> float:
    """b in logit(P(y=1)) = a + b * logit(p). 1 is ideal; < 1 means risks are too extreme."""
    y, p = _check(y, p)
    if y.min() == y.max():
        return float("nan")
    return fit_recalibration(y, p, slope=True)[1]


def observed_expected(y, p) -> float:
    y, p = _check(y, p)
    return float(y.sum() / max(p.sum(), EPS))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = _check(y, p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def calibration_curve(y, p, groups: int = 8) -> dict:
    """Observed vs predicted risk in quantile groups, with Wilson 95% intervals."""
    y, p = _check(y, p)
    order = np.argsort(p, kind="stable")
    parts = np.array_split(order, min(groups, max(1, len(p) // 10)))
    pred, obs, lo, hi, n = [], [], [], [], []
    for part in parts:
        if not len(part):
            continue
        k, m = y[part].sum(), len(part)
        ph = k / m
        z = 1.96
        centre = (ph + z * z / (2 * m)) / (1 + z * z / m)
        half = z * np.sqrt(ph * (1 - ph) / m + z * z / (4 * m * m)) / (1 + z * z / m)
        pred.append(p[part].mean()); obs.append(ph); lo.append(centre - half); hi.append(centre + half); n.append(m)
    return {"predicted": np.array(pred), "observed": np.array(obs), "lo": np.array(lo), "hi": np.array(hi), "n": np.array(n)}


def threshold_metrics(y, p, t: float) -> dict:
    y, p = _check(y, p)
    pos = p >= t
    tp, fp = int(np.sum(pos & (y == 1))), int(np.sum(pos & (y == 0)))
    fn, tn = int(np.sum(~pos & (y == 1))), int(np.sum(~pos & (y == 0)))
    div = lambda a, b: a / b if b else float("nan")
    return {"threshold": t, "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp), "ppv": div(tp, tp + fp),
            "npv": div(tn, tn + fn), "flagged": div(tp + fp, len(y)), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def net_benefit(y, p, t: float) -> float:
    """Net benefit of treating patients with risk >= t (Vickers & Elkin, 2006)."""
    y, p = _check(y, p)
    n = len(y)
    pos = p >= t
    tp, fp = np.sum(pos & (y == 1)), np.sum(pos & (y == 0))
    return float(tp / n - fp / n * t / (1 - t))


def decision_curve(y, p, thresholds=None) -> dict:
    y, p = _check(y, p)
    th = np.asarray(thresholds if thresholds is not None else np.arange(0.05, 0.96, 0.01))
    prev = y.mean()
    return {"threshold": th,
            "model": np.array([net_benefit(y, p, t) for t in th]),
            "treat_all": prev - (1 - prev) * th / (1 - th),
            "treat_none": np.zeros_like(th)}


def summary(y, p, threshold: float = 0.5, n_boot: int = 1000, seed: int = 0) -> dict:
    """All headline metrics for one set of predictions."""
    y, p = _check(y, p)
    auc_lo, auc_hi = bootstrap_ci(auroc, y, p, n_boot=n_boot, seed=seed) if n_boot else (float("nan"),) * 2
    out = {"n": int(len(y)), "prevalence": float(y.mean()), "mean_risk": float(p.mean()),
           "auroc": auroc(y, p), "auroc_lo": auc_lo, "auroc_hi": auc_hi,
           "brier": brier(y, p), "brier_skill": brier_skill(y, p),
           "cal_intercept": calibration_intercept(y, p), "cal_slope": calibration_slope(y, p),
           "o_e": observed_expected(y, p), "ece": ece(y, p),
           "net_benefit": net_benefit(y, p, threshold), "net_benefit_all": float(y.mean() - (1 - y.mean()) * threshold / (1 - threshold))}
    out.update({k: v for k, v in threshold_metrics(y, p, threshold).items() if k in
                ("sensitivity", "specificity", "ppv", "npv", "flagged")})
    return out


def calibration_verdict(s: dict) -> tuple[str, str]:
    """('ok' | 'warn' | 'fail', plain-language sentence) from a summary()."""
    a, b, oe = s["cal_intercept"], s["cal_slope"], s["o_e"]
    bits = []
    if oe > 1.2:
        bits.append(f"risks are too low on average (observed/expected {oe:.2f})")
    elif oe < 0.83:
        bits.append(f"risks are too high on average (observed/expected {oe:.2f})")
    if np.isfinite(b) and b < 0.8:
        bits.append(f"risks are too extreme (slope {b:.2f})")
    elif np.isfinite(b) and b > 1.25:
        bits.append(f"risks are too cautious (slope {b:.2f})")
    if not bits:
        return "ok", f"Well calibrated (observed/expected {oe:.2f}, slope {b:.2f})."
    status = "fail" if (oe > 1.35 or oe < 0.74 or (np.isfinite(b) and (b < 0.6 or b > 1.6))) else "warn"
    return status, ("Poorly calibrated: " if status == "fail" else "Miscalibrated: ") + "; ".join(bits) + "."
