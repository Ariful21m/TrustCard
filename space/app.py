"""TrustCard Clinical (Hugging Face Space).

A heart disease risk model developed at one hospital and checked at three others, reported the way trustworthy
clinical prediction models should be: calibration, external validation, decision curves, conformal prediction,
subgroup analysis and a model card. A second tool audits any risk model from a CSV of predictions.
"""
from __future__ import annotations

import html
import tempfile
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from trustcard import __version__  # noqa: E402
from trustcard.card import model_card  # noqa: E402
from trustcard.data import FEATURE_BY_NAME, FEATURES, PRESETS, SITES, load_all, site_summary  # noqa: E402
from trustcard.metrics import decision_curve, net_benefit, threshold_metrics  # noqa: E402
from trustcard.plots import (MODEL_COLORS, calibration_grid, decision_curve_plot, explanation_plot,  # noqa: E402
                             validation_plot)
from trustcard.report import trust_report  # noqa: E402
from trustcard.study import EXTERNAL, SHORT, run_study  # noqa: E402

# Hugging Face's free plan runs Gradio Spaces on ZeroGPU hardware, which refuses to start an
# app that has no @spaces.GPU function. This app runs entirely on the CPU: the function below
# is never called and uses no GPU time. Outside Hugging Face the import fails and nothing happens.
try:
    import spaces

    @spaces.GPU(duration=10)
    def _zerogpu_probe():
        return "ok"
except ImportError:
    spaces = None

STUDY = run_study(threshold=0.3, n_boot=1000)
MODEL_NAMES = {"core": "Core model (9 routine measurements)", "full": "Full model (13 measurements)"}
NAME_TO_KEY = {v: k for k, v in MODEL_NAMES.items()}
SITE_NAMES = {s: SHORT[s] + (" (development, cross-validated)" if s == "cleveland" else "") for s in SITES}
SITE_TO_KEY = {v: k for k, v in SITE_NAMES.items()}
NOT_MEASURED = "not measured"
DISCLAIMER = ("⚠️ Research and teaching demo. Not a medical device and not for decisions about real patients: the model "
              "was trained on 303 patients referred for angiography in the 1980s.")


def _fmt_table(df: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    return df.apply(lambda c: c.round(digits) if c.dtype.kind == "f" else c)


# ---------------------------------------------------------------------------------------- tab 1: patient
def _patient_from_inputs(values) -> dict:
    pat = {}
    for f, v in zip(FEATURES, values):
        if f.codes:
            pat[f.name] = np.nan if v in (None, NOT_MEASURED) else next(k for k, lab in f.codes.items() if lab == v)
        else:
            pat[f.name] = np.nan if v is None or v == "" else float(v)
    return pat


def predict_patient(model_name, *values):
    key = NAME_TO_KEY[model_name]
    m, conf = STUDY.models[key], STUDY.conformal[key]
    pat = _patient_from_inputs(values)
    for f in FEATURES:
        if not f.codes and np.isfinite(pat[f.name]) and f.lo is not None and not (f.lo <= pat[f.name] <= f.hi):
            raise gr.Error(f"{f.label} = {pat[f.name]:g} is outside the plausible range {f.lo:g}–{f.hi:g} {f.unit}.")
    risk = float(m.predict(pat)[0])
    s = conf.predict_sets([risk])[0]
    verdict = conf.describe(s)
    lo, hi = conf.risk_bands()
    expl = m.explain(pat)
    missing = [r.label for r in expl.itertuples() if r.missing]
    oe = [STUDY.summaries[key][site]["o_e"] for site in EXTERNAL]
    colour = {"Likely disease": "#b42318", "Likely no disease": "#24774a"}.get(verdict, "#8a5a00")
    bg = {"Likely disease": "#fde2e1", "Likely no disease": "#e3f4e8"}.get(verdict, "#fff1d1")
    card = f"""
<div style="display:flex;gap:14px;flex-wrap:wrap;align-items:stretch">
 <div style="flex:1 1 180px;border:1px solid rgba(128,128,128,.3);border-radius:12px;padding:14px">
  <div style="font-size:13px;opacity:.75">Estimated probability of coronary artery disease</div>
  <div style="font-size:40px;font-weight:700;line-height:1.1">{risk:.0%}</div>
  <div style="font-size:13px;opacity:.75">average in the development data: {m.prevalence:.0%}</div></div>
 <div style="flex:1 1 220px;background:{bg};color:{colour};border-radius:12px;padding:14px">
  <div style="font-size:13px">90% conformal prediction set</div>
  <div style="font-size:22px;font-weight:700">{html.escape(verdict)}</div>
  <div style="font-size:12.5px;color:#1f2933">Risks under {lo:.0%} → no disease; over {hi:.0%} → disease; in between
  the model cannot tell at 90% confidence, so further testing is the honest answer.</div></div>
</div>
<p style="font-size:13.5px;margin-top:10px">{'<b>Not measured:</b> ' + html.escape(', '.join(missing)) + ' (a typical value was assumed; the risk is less certain). ' if missing else ''}
<b>Transportability:</b> at the three other hospitals this model's average risk was off by a factor of
{min(oe):.2f}–{max(oe):.2f} (observed/expected) until it was recalibrated on local patients. See the <i>Validation</i> tab.</p>
<p style="font-size:12.5px;opacity:.8">{DISCLAIMER}</p>"""
    fig = explanation_plot(expl, title="Why this risk: contributions compared with an average patient").figure
    fig.set_size_inches(6.4, 0.34 * min(len(expl), 9) + 1.0)
    return card, fig


# ---------------------------------------------------------------------------------------- tab 2: validation
def validation_view(model_name):
    key = NAME_TO_KEY[model_name]
    tab = _fmt_table(STUDY.table(key))
    rec = []
    for site in EXTERNAL:
        r = STUDY.recalibration[key][site]
        rec.append({"hospital": SHORT[site], "local patients used": r["intercept"]["n_local"],
                    "observed/expected before": round(r["intercept"]["o_e_before"], 2),
                    "after intercept update": round(r["intercept"]["o_e_after"], 2),
                    "after intercept + slope update": round(r["logistic"]["o_e_after"], 2)})
    cov = [{"hospital": SHORT[s], "coverage (target 90%)": f"{STUDY.coverage[key][s]['coverage']:.0%}",
            "share 'uncertain'": f"{STUDY.coverage[key][s]['uncertain']:.0%}"} for s in SITES]
    grid = calibration_grid({s: (STUDY.outcomes[s], STUDY.risks[(key, s)]) for s in SITES},
                            {s: SHORT[s] + (" (internal)" if s == "cleveland" else "") for s in SITES},
                            color=MODEL_COLORS[key])
    return tab, grid, pd.DataFrame(rec), pd.DataFrame(cov)


def overview_figure():
    labels = {"cleveland": "Cleveland\n(internal)", "budapest": "Budapest", "long_beach": "Long\nBeach",
              "switzerland": "Switzerland"}
    return validation_plot(STUDY.summaries, labels, {"core": "core model (9 routine inputs)",
                                                     "full": "full model (13 inputs)"})


# ---------------------------------------------------------------------------------------- tab 3: decisions
def decision_view(model_name, site_name, threshold):
    key, site = NAME_TO_KEY[model_name], SITE_TO_KEY[site_name]
    y = STUDY.outcomes[site]
    ax = decision_curve_plot(y, {MODEL_NAMES[k].split(" (")[0].lower(): STUDY.risks[(k, site)] for k in ("core", "full")},
                             colors={"core model": MODEL_COLORS["core"], "full model": MODEL_COLORS["full"]},
                             title=f"Net benefit at {SHORT[site]}")
    ax.axvline(threshold, color="#52606d", lw=0.8, ls=":")
    rows = []
    for s in SITES:
        yy, pp = STUDY.outcomes[s], STUDY.risks[(key, s)]
        tm = threshold_metrics(yy, pp, threshold)
        prev = yy.mean()
        rows.append({"hospital": SHORT[s], "flagged for testing": f"{tm['flagged']:.0%}",
                     "sensitivity": round(tm["sensitivity"], 2), "specificity": round(tm["specificity"], 2),
                     "PPV": round(tm["ppv"], 2), "NPV": round(tm["npv"], 2),
                     "net benefit": round(net_benefit(yy, pp, threshold), 3),
                     "net benefit, test everyone": round(prev - (1 - prev) * threshold / (1 - threshold), 3)})
    return ax.figure, pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------- tab 4: fairness
def fairness_view(model_name, site_name, by, threshold):
    key, site = NAME_TO_KEY[model_name], SITE_TO_KEY[site_name]
    tab = STUDY.subgroups(key, site, "sex" if by == "Sex" else "age", threshold=threshold)
    v = tab.dropna(subset=["sensitivity"])
    gap = lambda c: (tab[c].max() - tab[c].min()) if tab[c].notna().sum() > 1 else float("nan")
    msg = (f"At a {threshold:.0%} threshold, sensitivity differs by **{gap('sensitivity'):.2f}** and specificity by "
           f"**{gap('specificity'):.2f}** between groups; AUROC differs by {gap('AUROC'):.2f}. "
           "Differences in specificity often follow differences in disease prevalence between groups, so read them "
           "together with the prevalence column. Small groups give unstable numbers.") if len(v) > 1 else \
        "Not enough patients in one of the groups."
    return _fmt_table(tab), msg


# ---------------------------------------------------------------------------------------- tab 5: model card
def card_view(model_name):
    key = NAME_TO_KEY[model_name]
    md = model_card(STUDY, key)
    path = Path(tempfile.mkdtemp(prefix="tc_card_")) / f"model_card_{key}.md"
    path.write_text(md, encoding="utf-8")
    return md, str(path)


# ---------------------------------------------------------------------------------------- tab 6: audit any model
def example_csv():
    site = "long_beach"
    df = pd.DataFrame({"outcome": STUDY.outcomes[site], "risk": np.round(STUDY.risks[("full", site)], 4),
                       "sex": np.where(STUDY.data[site]["gender"] == 1, "male", "female")})
    path = Path(tempfile.mkdtemp(prefix="tc_ex_")) / "example_predictions_long_beach.csv"
    df.to_csv(path, index=False)
    return str(path)


def audit_view(file, outcome_col, risk_col, group_cols, threshold, title):
    if file is None:
        raise gr.Error("Upload a CSV first (or download the example and upload it).")
    try:
        df = pd.read_csv(file)
    except Exception as ex:
        raise gr.Error(f"Could not read the CSV: {ex}")
    groups = [g.strip() for g in (group_cols or "").split(",") if g.strip()]
    for c in [outcome_col, risk_col, *groups]:
        if c not in df.columns:
            raise gr.Error(f"Column '{c}' not found. Columns in the file: {', '.join(map(str, df.columns))}")
    df = df.dropna(subset=[outcome_col, risk_col])
    try:
        doc, res = trust_report(df[outcome_col], df[risk_col], {g: df[g] for g in groups}, threshold=threshold,
                                title=title or "Risk model trust report")
    except ValueError as ex:
        raise gr.Error(str(ex))
    path = Path(tempfile.mkdtemp(prefix="tc_rep_")) / "trust_report.html"
    path.write_text(doc, encoding="utf-8")
    frame = (f'<iframe title="TrustCard report" sandbox="" srcdoc="{html.escape(doc, quote=True)}" '
             'style="width:100%;height:1100px;border:1px solid #e4e7eb;border-radius:10px;background:#fff"></iframe>')
    return frame, str(path)


# ---------------------------------------------------------------------------------------- layout
INTRO = f"""
# 🫀 TrustCard Clinical
**What does it take to trust a clinical risk model?** A heart disease model was developed on 303 patients from the
Cleveland Clinic and then tested, untouched, on 617 patients from Budapest, Long Beach and Switzerland (UCI Heart
Disease data). Its internal accuracy looked excellent; at the other hospitals its risk *levels* were off until they
were recalibrated. This app shows every check a trustworthy model report needs, and lets you run them on your own model.

[Source code](https://github.com/Ariful21m/TrustCard) · version {__version__} · by [Ariful Islam](https://ariful21m.github.io) ·
{DISCLAIMER}
"""

with gr.Blocks(title="TrustCard Clinical", delete_cache=(3600, 7200)) as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Patient risk"):
        with gr.Row():
            with gr.Column(scale=2, min_width=330):
                model_in = gr.Radio(list(MODEL_NAMES.values()), value=MODEL_NAMES["core"], label="Model")
                inputs = []
                for f in FEATURES:
                    if not f.routine:
                        continue
                    if f.codes:
                        inputs.append(gr.Dropdown(list(f.codes.values()) + [NOT_MEASURED], value=f.codes[f.default],
                                                  label=f.label))
                    else:
                        inputs.append(gr.Number(value=f.default, label=f"{f.label} ({f.unit})", minimum=f.lo, maximum=f.hi))
                with gr.Accordion("Stress test and fluoroscopy results (used by the full model only)", open=False):
                    for f in FEATURES:
                        if f.routine:
                            continue
                        if f.codes:
                            inputs.append(gr.Dropdown(list(f.codes.values()) + [NOT_MEASURED], value=NOT_MEASURED,
                                                      label=f.label))
                        else:
                            inputs.append(gr.Number(value=None, label=f"{f.label} ({f.unit}); leave empty if not measured",
                                                    minimum=f.lo, maximum=f.hi))
                b_pred = gr.Button("Estimate risk", variant="primary")
            with gr.Column(scale=3, min_width=360):
                risk_card = gr.HTML("<p style='opacity:.7'>Enter the measurements and press <b>Estimate risk</b>.</p>")
                expl_plot = gr.Plot(label="Explanation")
        b_pred.click(predict_patient, [model_in, *inputs], [risk_card, expl_plot])

    with gr.Tab("Validation across hospitals"):
        gr.Markdown("**The four hospitals.** Outside Cleveland, disease was more or less common and several tests were "
                    "mostly not done.")
        gr.Dataframe(site_summary(load_all()), interactive=False, wrap=True)
        gr.Plot(overview_figure(), label="Discrimination and calibration-in-the-large")
        val_model = gr.Radio(list(MODEL_NAMES.values()), value=MODEL_NAMES["full"], label="Model")
        val_table = gr.Dataframe(label="Performance by hospital (threshold 30% for sensitivity and specificity)",
                                 interactive=False, wrap=True)
        val_grid = gr.Plot(label="Calibration curves (dashed line = perfect calibration)")
        with gr.Row():
            val_recal = gr.Dataframe(label="Updating with 30% of each hospital's patients (median of 200 random splits)",
                                     interactive=False, wrap=True)
            val_cov = gr.Dataframe(label="90% conformal prediction sets", interactive=False)
        val_model.change(validation_view, val_model, [val_table, val_grid, val_recal, val_cov])
        demo.load(validation_view, val_model, [val_table, val_grid, val_recal, val_cov])

    with gr.Tab("Decision curves"):
        gr.Markdown("**Is the model useful for deciding who gets further testing?** Net benefit counts correctly "
                    "flagged patients and charges each unnecessary test at the rate the threshold implies. A model is "
                    "worth using where its curve lies above both *test everyone* and *test no one*.")
        with gr.Row():
            dc_model = gr.Radio(list(MODEL_NAMES.values()), value=MODEL_NAMES["core"], label="Model for the table")
            dc_site = gr.Dropdown(list(SITE_NAMES.values()), value=SITE_NAMES["budapest"], label="Hospital for the plot")
            dc_thr = gr.Slider(0.05, 0.8, value=0.3, step=0.01, label="Risk threshold for further testing")
        dc_plot = gr.Plot()
        dc_table = gr.Dataframe(interactive=False, wrap=True)
        for comp in (dc_model, dc_site, dc_thr):
            comp.change(decision_view, [dc_model, dc_site, dc_thr], [dc_plot, dc_table])
        demo.load(decision_view, [dc_model, dc_site, dc_thr], [dc_plot, dc_table])

    with gr.Tab("Fairness"):
        gr.Markdown("**Does the model work equally well for different patients?** Compare sensitivity (missed disease), "
                    "specificity, calibration and AUROC between groups.")
        with gr.Row():
            fa_model = gr.Radio(list(MODEL_NAMES.values()), value=MODEL_NAMES["core"], label="Model")
            fa_site = gr.Dropdown(list(SITE_NAMES.values()), value=SITE_NAMES["cleveland"], label="Hospital")
            fa_by = gr.Radio(["Sex", "Age group"], value="Sex", label="Compare by")
            fa_thr = gr.Slider(0.05, 0.8, value=0.3, step=0.01, label="Risk threshold")
        fa_table = gr.Dataframe(interactive=False, wrap=True)
        fa_msg = gr.Markdown()
        for comp in (fa_model, fa_site, fa_by, fa_thr):
            comp.change(fairness_view, [fa_model, fa_site, fa_by, fa_thr], [fa_table, fa_msg])
        demo.load(fairness_view, [fa_model, fa_site, fa_by, fa_thr], [fa_table, fa_msg])

    with gr.Tab("Model card"):
        mc_model = gr.Radio(list(MODEL_NAMES.values()), value=MODEL_NAMES["core"], label="Model")
        mc_file = gr.File(label="Download the model card (Markdown)", interactive=False)
        mc_text = gr.Markdown()
        mc_model.change(card_view, mc_model, [mc_text, mc_file])
        demo.load(card_view, mc_model, [mc_text, mc_file])

    with gr.Tab("Audit your own model"):
        gr.Markdown("**Check any binary risk model.** Upload a CSV with one row per patient: the observed outcome "
                    "(0/1), the model's predicted risk (0–1), and optional group columns such as sex or site. You get "
                    "discrimination, calibration, a decision curve, subgroup gaps and a recalibration formula. Files are "
                    "processed in memory and deleted within two hours.")
        with gr.Row():
            with gr.Column(scale=2, min_width=320):
                au_file = gr.File(label="Predictions CSV", file_types=[".csv"])
                au_out = gr.Textbox(value="outcome", label="Outcome column")
                au_risk = gr.Textbox(value="risk", label="Risk column")
                au_groups = gr.Textbox(value="sex", label="Group columns (comma-separated, optional)")
                au_thr = gr.Slider(0.05, 0.8, value=0.3, step=0.01, label="Decision threshold")
                au_title = gr.Textbox(value="Risk model trust report", label="Report title")
                with gr.Row():
                    au_run = gr.Button("Create trust report", variant="primary")
                    au_ex = gr.Button("Download example CSV", size="sm")
                au_ex_file = gr.File(label="Example (full model's predictions at Long Beach)", interactive=False)
            with gr.Column(scale=3, min_width=360):
                au_dl = gr.File(label="Download the report (HTML)", interactive=False)
        au_frame = gr.HTML()
        au_ex.click(example_csv, None, au_ex_file)
        au_run.click(audit_view, [au_file, au_out, au_risk, au_groups, au_thr, au_title], [au_frame, au_dl])

    gr.Markdown("Data: UCI Heart Disease (Janosi, Steinbrunn, Pfisterer, Detrano; CC BY 4.0), via PMLB. Methods: "
                "logistic regression; calibration intercept and slope; decision curve analysis (Vickers & Elkin 2006); "
                "Mondrian split conformal prediction; model card (Mitchell et al. 2019).")

THEME = gr.themes.Default(primary_hue="slate", secondary_hue="blue", neutral_hue="slate")

if __name__ == "__main__":
    demo.launch(theme=THEME)
