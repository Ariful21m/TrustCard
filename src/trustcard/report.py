"""TrustCard report for any binary risk model: give it outcomes and predicted risks, get an HTML report."""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import __version__
from .metrics import calibration_verdict, decision_curve, summary
from .uncertainty import Recalibrator, subgroup_gaps, subgroup_table

e = html.escape

GLOSSARY = [
    ("AUROC", "How well the model ranks patients: the chance that a random patient with the outcome gets a higher "
              "risk than one without. 0.5 is chance, 1.0 perfect."),
    ("Calibration intercept", "Whether risks are right on average. 0 is ideal; above 0 the model under-estimates "
                              "risk, below 0 it over-estimates."),
    ("Calibration slope", "Whether risks are spread correctly. 1 is ideal; below 1 predictions are too extreme "
                          "(too close to 0 and 1), above 1 too timid."),
    ("Observed / expected", "Number of outcomes that happened divided by the number the model predicted. 1 is ideal."),
    ("Brier skill", "Accuracy of the risks compared with giving everyone the observed average risk. 0 means no "
                    "better than that; below 0 worse."),
    ("Net benefit", "Benefit of acting on the model at a risk threshold, in true positives per patient, after "
                    "charging false positives at the exchange rate the threshold implies (Vickers & Elkin 2006). It "
                    "is compared with acting on everyone and on no one."),
]


def _png(fig) -> str:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def findings(s: dict, threshold: float, gaps: dict | None = None) -> list[tuple[str, str]]:
    out = []
    auc = s["auroc"]
    ci = f"(95% CI {s['auroc_lo']:.2f}–{s['auroc_hi']:.2f})" if np.isfinite(s["auroc_lo"]) else ""
    if not np.isfinite(auc):
        out.append(("warn", "AUROC cannot be computed: only one outcome is present."))
    elif auc >= 0.8:
        out.append(("ok", f"Good discrimination: AUROC {auc:.2f} {ci}."))
    elif auc >= 0.7:
        out.append(("warn", f"Moderate discrimination: AUROC {auc:.2f} {ci}."))
    else:
        out.append(("fail", f"Poor discrimination: AUROC {auc:.2f} {ci}."))
    out.append(calibration_verdict(s))
    nb, nb_all = s["net_benefit"], s["net_benefit_all"]
    best_default = max(nb_all, 0)
    if nb >= best_default + 0.01:
        out.append(("ok", f"Useful at a {threshold:.0%} risk threshold: net benefit {nb:.3f} beats acting on everyone "
                          f"({nb_all:.3f}) and on no one (0)."))
    elif nb > best_default - 0.01:
        out.append(("warn", f"No clear benefit at a {threshold:.0%} risk threshold: net benefit {nb:.3f} is within 0.01 of "
                            f"the better default strategy (acting on everyone {nb_all:.3f}, on no one 0)."))
    else:
        out.append(("warn", f"Not useful at a {threshold:.0%} risk threshold: net benefit {nb:.3f} vs {nb_all:.3f} for "
                            "acting on everyone and 0 for no one."))
    events = round(s["prevalence"] * s["n"])
    if min(events, s["n"] - events) < 100:
        out.append(("warn", f"Small sample ({events} patients with the outcome, {s['n'] - events} without): estimates "
                            "are imprecise. Read the confidence interval, not only the point estimate."))
    for name, g in (gaps or {}).items():
        bits = []
        if np.isfinite(g["sensitivity_gap"]) and g["sensitivity_gap"] > 0.1:
            bits.append(f"sensitivity differs by {g['sensitivity_gap']:.2f}")
        if np.isfinite(g["auroc_gap"]) and g["auroc_gap"] > 0.1:
            bits.append(f"AUROC differs by {g['auroc_gap']:.2f}")
        if np.isfinite(g["o_e_gap"]) and g["o_e_gap"] > 0.3:
            bits.append(f"observed/expected differs by {g['o_e_gap']:.2f}")
        out.append(("warn", f"Groups by {name}: " + "; ".join(bits) + ".") if bits else
                   ("ok", f"Groups by {name}: no large gaps in sensitivity, AUROC or calibration."))
    return out


def _metric_rows(s: dict, threshold: float) -> list[tuple[str, str]]:
    f = lambda v, d=3: "n/a" if v is None or not np.isfinite(v) else f"{v:.{d}f}"
    return [("Patients", str(s["n"])), ("Outcome rate", f(s["prevalence"])), ("Mean predicted risk", f(s["mean_risk"])),
            ("AUROC (95% CI)", f"{f(s['auroc'])} ({f(s['auroc_lo'], 2)}–{f(s['auroc_hi'], 2)})"),
            ("Brier score / Brier skill", f"{f(s['brier'])} / {f(s['brier_skill'])}"),
            ("Calibration intercept / slope", f"{f(s['cal_intercept'], 2)} / {f(s['cal_slope'], 2)}"),
            ("Observed / expected", f(s["o_e"], 2)), ("Expected calibration error", f(s["ece"])),
            (f"Sensitivity / specificity at {threshold:.0%}", f"{f(s['sensitivity'], 2)} / {f(s['specificity'], 2)}"),
            (f"PPV / NPV at {threshold:.0%}", f"{f(s['ppv'], 2)} / {f(s['npv'], 2)}"),
            (f"Net benefit at {threshold:.0%} (act on everyone)", f"{f(s['net_benefit'])} ({f(s['net_benefit_all'])})")]


def _df_html(df: pd.DataFrame) -> str:
    return df.to_html(index=False, float_format=lambda v: f"{v:.3f}", na_rep="n/a", border=0, classes="t")


CSS = """
body{font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#1f2933;max-width:1000px;margin:0 auto;padding:28px 18px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:30px 0 8px;border-bottom:1px solid #e4e7eb;padding-bottom:6px}
.muted{color:#616e7c;font-size:13px}ul.v{list-style:none;padding:0}ul.v li{padding:9px 12px;border-radius:8px;margin:6px 0;border-left:4px solid}
li.ok{background:#eef7f0;border-color:#2f9e5b}li.warn{background:#fff6e5;border-color:#d99a00}li.fail{background:#fdecee;border-color:#c2410c}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:6px 0}th,td{border-bottom:1px solid #e4e7eb;padding:6px 8px;text-align:left}
th{background:#f5f7fa;font-size:12.5px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}
img{max-width:100%}.note{background:#f5f7fa;border-radius:8px;padding:10px 12px;font-size:14px}
footer{margin-top:32px;color:#7b8794;font-size:12px;border-top:1px solid #e4e7eb;padding-top:8px}
"""


def trust_report(y, p, groups: dict | None = None, threshold: float = 0.3, title: str = "Risk model trust report",
                 model_name: str = "", n_boot: int = 1000, seed: int = 0) -> tuple[str, dict]:
    """Return (html, results) for outcomes y (0/1) and predicted risks p, with optional subgroup columns."""
    from .plots import calibration_plot, decision_curve_plot
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    s = summary(y, p, threshold=threshold, n_boot=n_boot, seed=seed)
    tables, gaps = {}, {}
    for name, g in (groups or {}).items():
        t = subgroup_table(y, p, pd.Series(g), threshold)
        tables[name], gaps[name] = t, subgroup_gaps(t)
    fnd = findings(s, threshold, gaps)
    fig_cal = _png(calibration_plot({"model": (y, p)}, title="Predicted vs observed risk").figure)
    fig_dca = _png(decision_curve_plot(y, {"model": p}, title="Net benefit across thresholds").figure)
    recal = ""
    status, _ = calibration_verdict(s)
    if status != "ok" and 0 < y.sum() < len(y):
        r = Recalibrator("logistic").fit(y, p)
        recal = (f'<div class="note"><b>Recalibration.</b> On these patients, risks would be corrected by '
                 f'<code>new risk = 1 / (1 + exp(-({r.a:.3f} + {r.b:.3f} × logit(old risk))))</code>. Fit this on a separate '
                 'local sample and check it on new patients: fitted and judged on the same patients it always looks perfect. '
                 'Recalibration fixes risk levels; it cannot improve the AUROC.</div>')
    sub_html = "".join(f"<h3>By {e(name)}</h3>{_df_html(t)}" for name, t in tables.items())
    rows = "".join(f"<tr><td>{e(a)}</td><td>{e(b)}</td></tr>" for a, b in _metric_rows(s, threshold))
    gloss = "".join(f"<tr><td><b>{e(a)}</b></td><td>{e(b)}</td></tr>" for a, b in GLOSSARY)
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)}</title><style>{CSS}</style></head><body>
<h1>{e(title)}</h1><p class="muted">{e(model_name) + ' · ' if model_name else ''}{s['n']} patients · threshold {threshold:.0%} ·
generated {when} by TrustCard {__version__}</p>
<h2>Findings</h2><ul class="v">{''.join(f'<li class="{t}">{e(m)}</li>' for t, m in fnd)}</ul>{recal}
<h2>Metrics</h2><table>{rows}</table>
<h2>Calibration and clinical usefulness</h2><div class="grid"><img src="{fig_cal}" alt="calibration plot"><img src="{fig_dca}" alt="decision curve"></div>
<p class="muted">Left: patients sorted into groups by predicted risk; each point compares the group's average predicted risk with
the share that had the outcome (bars: 95% Wilson intervals). Right: net benefit of acting on the model at each risk threshold.</p>
{'<h2>Subgroups</h2>' + sub_html if sub_html else ''}
<h2>What the numbers mean</h2><table>{gloss}</table>
<footer>TrustCard {__version__} · https://github.com/Ariful21m/TrustCard · AUROC interval: stratified bootstrap ({n_boot} resamples).</footer>
</body></html>"""
    return doc, {"summary": s, "findings": fnd, "subgroups": {k: v.to_dict("records") for k, v in tables.items()},
                 "gaps": gaps}
