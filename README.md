# TrustCard Clinical

**What does it take to trust a clinical risk model?** TrustCard develops a heart disease risk model at one hospital, tests it untouched at three others, and reports it the way trustworthy clinical prediction models should be reported. The report covers discrimination and calibration with confidence intervals, local recalibration, decision curves, conformal prediction sets, subgroup analysis, exact per-patient explanations and a model card. The same checks run on any binary risk model from a CSV of predictions.

[![tests](https://github.com/Ariful21m/TrustCard/actions/workflows/tests.yml/badge.svg)](https://github.com/Ariful21m/TrustCard/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.9%E2%80%933.13-blue)
![license](https://img.shields.io/badge/license-MIT-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25012424.svg)](https://doi.org/10.5281/zenodo.25012424)

**Live app:** https://huggingface.co/spaces/Islamarif/TrustCard

![Patient risk tab](docs/figures/app_patient.png)

> Research and teaching project. Not a medical device and not for decisions about real patients.

## Why

Most clinical prediction models are published with one number, the AUROC, measured on data from the hospital that built them. Two things are usually missing:

* **Calibration:** whether a predicted 30% really means 3 in 10. Poorly calibrated models can mislead clinical decisions, yet reviews find calibration is assessed far less often than discrimination (Van Calster et al., 2019).
* **External validation:** whether the model still works at another hospital.

The TRIPOD+AI reporting guideline (Collins et al., 2024) asks for both. TrustCard makes them routine, and the heart disease study below shows why they matter.

TrustCard is the successor to my earlier *Heart Disease Expert System* Space. It keeps the clinical question and adds everything needed to judge whether the answer can be trusted.

## The study: one hospital to develop, three to validate

The UCI Heart Disease data come from four hospitals in the 1980s: the Cleveland Clinic (303 patients), Budapest (294), the VA Long Beach (200) and Zurich/Basel (123). The original investigators already tested a Cleveland-derived algorithm at the other sites (Detrano et al., 1989). TrustCard repeats that design with modern reporting.

* **Development:** Cleveland only. L2-penalised logistic regression, with the penalty chosen by 5-fold cross-validated log loss. Internal performance comes from out-of-fold risks (5-fold cross-validation, repeated 5 times).
* **Two models:**
  - the **full model** uses all 13 inputs, including exercise ST-segment results, a thallium scan and fluoroscopy;
  - the **core model** uses the 9 inputs that are routinely measured.

  Outside Cleveland the extra tests were mostly not done, so the full model had to impute them.
* **External validation:** both final models scored the other 617 patients without any change.

![Validation by hospital](docs/figures/validation_overview.png)

*AUROC with 95% stratified bootstrap intervals (1,000 resamples), and observed/expected cases on a log axis. Cleveland values are cross-validated. n = 303, 294, 200 and 123.*

| Hospital | Disease | Core AUROC (95% CI) | Core observed/expected | Full AUROC (95% CI) | Full observed/expected | Full calibration slope |
|---|---|---|---|---|---|---|
| Cleveland (internal) | 46% | 0.86 (0.82–0.90) | 1.00 | 0.91 (0.88–0.94) | 1.00 | 1.08 |
| Budapest | 36% | 0.86 (0.81–0.90) | 0.78 | 0.89 (0.85–0.93) | 1.13 | 1.26 |
| Long Beach | 74% | 0.71 (0.62–0.79) | 1.02 | 0.70 (0.61–0.78) | 1.64 | 0.54 |
| Switzerland | 93% | 0.81 (0.69–0.91) | 1.25 | 0.75 (0.56–0.91) | 1.72 | 0.68 |

Full tables: [`docs/results/validation_core.csv`](docs/results/validation_core.csv) and [`docs/results/validation_full.csv`](docs/results/validation_full.csv). Reproduce them with `trustcard study`.

### What we found

1. **A better internal AUROC did not transfer.**
   - The full model looked best at Cleveland (0.91 vs 0.86). At Long Beach and Switzerland it ranked patients no better than the core model.
   - It also *under-predicted* disease by about 40%: observed/expected was 1.64 and 1.72, with calibration slopes of 0.54 and 0.68.
   - The likely reasons are prevalence far above Cleveland's and tests it relied on that were imputed.

   ![Calibration of the full model](docs/figures/calibration_full_model.png)

2. **Miscalibration can make a model worse than no model.**
   - At Long Beach, the uncalibrated full model had *lower* net benefit than simply referring everyone, at every threshold from 6% to 68%.
   - The core model was close to "refer everyone" up to a 47% threshold and better above it.

   ![Decision curve at Long Beach](docs/figures/decision_curve_long_beach.png)

3. **A small local update fixes the risk levels.**
   - We re-estimated only the intercept on a random 30% of a hospital's patients, then measured observed/expected on the other 70% (median of 200 splits).
   - For the full model it moved from 1.13, 1.64 and 1.72 to 1.00 at all three hospitals; for the core model, from 0.78 and 1.25 to 1.00 and 1.01.
   - Recalibration cannot improve the AUROC.

4. **Conformal guarantees hold only where their assumption holds.**
   - Class-conditional 90% prediction sets covered 90.5% (core) and 90.7% (full) of Cleveland patients.
   - Under the shift to Long Beach, coverage of the full model's sets fell to 76.0%.

5. **Subgroups.**
   - At Cleveland (core model, 30% threshold), sensitivity was similar for women and men (0.84 vs 0.88).
   - Specificity was not (0.79 vs 0.53). It largely follows the different disease rates: 26% vs 55%.
   - The data have only 97 women and no ethnicity, so fairness for many groups is unknown.

**Take-home:** report calibration and external validation with every clinical model, prefer inputs that are routinely available, and plan for a local intercept update before use. The [model cards](https://huggingface.co/spaces/Islamarif/TrustCard) record all of this.

## The app

| Tab | What it shows |
|---|---|
| **Patient risk** | Risk with the conformal verdict (likely disease / likely no disease / uncertain). Exact contribution of each input, and a warning about inputs that were not measured. |
| **Validation across hospitals** | Site characteristics, the validation table, per-site calibration curves, recalibration results and conformal coverage. |
| **Decision curves** | Net benefit by threshold for each hospital. Sensitivity, specificity, PPV, NPV and the share referred at any threshold. |
| **Fairness** | Metrics by sex or age group at any hospital and threshold. |
| **Model card** | Mitchell et al. (2019) model cards generated from the results, downloadable. |
| **Audit your own model** | Upload a CSV of outcomes, predicted risks and optional group columns, and get a trust report: findings, metrics, calibration plot, decision curve, subgroup gaps and a recalibration formula. |

## Python package

```bash
pip install git+https://github.com/Ariful21m/TrustCard

trustcard study --out study                      # reproduce the four-hospital study
trustcard evaluate predictions.csv --outcome y --risk p --group sex --threshold 0.2 --out report.html
```

```python
from trustcard.data import CORE, load_site
from trustcard.model import RiskModel
from trustcard.report import trust_report

model = RiskModel(CORE).fit(load_site("cleveland"))
patient = {"age": 63, "gender": 1, "chest_pain_type": 3, "resting_blood_pressure": 130,
           "serum_cholesterol": 240, "high_fasting_blood_sugar": 0, "resting_ecg_results": 0,
           "maximum_exercise_heart_rate": 128, "exercise_induced_angina": 0}
print(model.predict(patient))          # probability of disease
print(model.explain(patient))          # exact log-odds contribution of each input

# any model: outcomes and risks from your own validation data
html, results = trust_report(y_true, risk, groups={"sex": sex}, threshold=0.2)
```

See `examples/quickstart.py` for a runnable version.

## How it works

* **Model.** Numbers are median-imputed and standardised; categories are imputed with the most frequent value and one-hot encoded; then logistic regression with an L2 penalty.
* **Explanations.** Because the model is linear in its encoded inputs, a patient's log-odds equal an average training patient's log-odds plus one term per input: coefficient × (patient value − training mean), summed over an input's encoded columns. The explanation is exact, not an approximation, and a test checks that it adds up.
* **Discrimination.** AUROC with a percentile interval from a stratified bootstrap (patients with and without disease resampled separately).
* **Calibration.** The calibration intercept with the slope fixed at 1, and the slope from logit(P) = a + b·logit(p). Both are maximum likelihood fits, by Newton's method with step halving. Also observed/expected, expected calibration error, and grouped calibration curves with Wilson intervals.
* **Recalibration.** Intercept-only or intercept-and-slope updates, fitted on a local sample and judged on the remaining patients.
* **Decision curves.** Net benefit = TP/n − FP/n × t/(1 − t) at threshold t (Vickers & Elkin, 2006), against referring everyone or no one.
* **Conformal prediction.** Class-conditional (Mondrian) split conformal sets.
  - Nonconformity is 1 − P(true class), and each class gets its own quantile.
  - Calibration scores are the cross-validated (out-of-fold) Cleveland risks. Because these come from refitted models, the guarantee for the final model is approximate.
  - Internal coverage is estimated by splitting those scores in half 200 times.
* **Subgroups.** Size, prevalence, observed/expected, AUROC, sensitivity, specificity and missed-disease rate per group, plus the largest between-group gaps.

## Validation of the code

* 28 automated tests on Python 3.9, 3.11 and 3.13:
  - **Metrics against known answers:** simulated perfectly calibrated data, known intercepts and slopes recovered, net benefit by hand, a 4-patient AUROC.
  - **Model:** exact explanations, missing inputs, and effects in the clinically expected direction.
  - **Conformal coverage:** at least 1 − α overall and per class over 200 simulated replicates. Over 400 replicates the averages were 0.901 and 0.801 at α = 0.1 and 0.2.
  - **Recalibration:** fixes shift and scale without changing the ranking.
  - **The study's headline findings,** plus the CLI.
* Browser tests of every app tab, including the CSV audit, input validation and error messages.

## Limitations

* The data are small and old (1980s), from patients already referred for angiography; risks would be far too high in a screening population.
* Outside Cleveland several inputs are mostly missing and were imputed with Cleveland values. That is realistic but it confounds "different population" with "missing tests".
* Confidence intervals at Switzerland are wide (123 patients, only 8 without disease), and Brier skill there is negative because the reference (the site's own 93% prevalence) is very hard to beat.
* The conformal guarantee assumes new patients resemble the development population, and the study shows what happens when they do not.
* The 30% threshold used in the tables is an example. Choose thresholds with clinicians; the decision curves show 5–80%.

## Project structure

```
src/trustcard/
  data.py         four-hospital data, feature definitions, cleaning
  model.py        RiskModel: logistic regression with exact explanations
  metrics.py      AUROC, calibration, Brier, decision curves, bootstrap
  uncertainty.py  conformal prediction, recalibration, subgroup analysis
  study.py        the four-hospital study
  report.py       trust report for any model (HTML)
  card.py         model cards
  plots.py        figures (colour-vision safe)
  cli.py          trustcard study | evaluate
  data/           the four CSV files and their licence
space/            Hugging Face web app (Gradio)
tests/            pytest suite
docs/             figures and result tables
```

## Data and licence

UCI Heart Disease data (Janosi, Steinbrunn, Pfisterer and Detrano; https://doi.org/10.24432/C52P4X), CC BY 4.0, as curated in PMLB (Romano et al., 2022). See [`src/trustcard/data/DATA_LICENSE.md`](src/trustcard/data/DATA_LICENSE.md). Code: MIT © 2026 Ariful Islam.

## Cite

> Islam, A. (2026). *TrustCard Clinical: trustworthy evaluation and reporting of clinical risk models* (Version 0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25012424

The DOI always resolves to the latest version; each release also has its own DOI on Zenodo.

### References

- Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* 2024;385:e078378. https://doi.org/10.1136/bmj-2023-078378
- Detrano R, Janosi A, Steinbrunn W, et al. International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 1989.
- Mitchell M, Wu S, Zaldivar A, et al. Model cards for model reporting. *Proceedings of FAT\* 2019*. https://doi.org/10.1145/3287560.3287596
- Romano JD, Le TT, La Cava W, et al. PMLB v1.0: an open-source dataset collection for benchmarking machine learning methods. *Bioinformatics* 2022;38(3):878–880. https://doi.org/10.1093/bioinformatics/btab727
- Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. *BMC Medicine* 2019;17:230. https://doi.org/10.1186/s12916-019-1466-7
- Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making* 2006;26(6):565–574. https://doi.org/10.1177/0272989X06295361
