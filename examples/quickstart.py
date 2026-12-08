"""TrustCard quickstart: fit the core model, explain one patient, audit predictions at another hospital.

Run:  python examples/quickstart.py
"""
from trustcard.data import CORE, load_site
from trustcard.model import RiskModel
from trustcard.report import trust_report
from trustcard.uncertainty import ConformalClassifier, Recalibrator

cleveland = load_site("cleveland")
model = RiskModel(CORE, name="core").fit(cleveland)

patient = {"age": 63, "gender": 1, "chest_pain_type": 3, "resting_blood_pressure": 130,
           "serum_cholesterol": 240, "high_fasting_blood_sugar": 0, "resting_ecg_results": 0,
           "maximum_exercise_heart_rate": 128, "exercise_induced_angina": 0}
risk = model.predict(patient)[0]
print(f"Risk of coronary artery disease: {risk:.0%}")
print(model.explain(patient)[["label", "value", "contribution"]].round(3).to_string(index=False))

# 90% conformal prediction set, calibrated on cross-validated Cleveland risks
oof = model.oof_predictions(cleveland)
conf = ConformalClassifier(alpha=0.1).fit(cleveland["target"], oof)
print("Conformal verdict:", conf.describe(conf.predict_sets([risk])[0]))

# external validation at Long Beach, with and without a local intercept update
lb = load_site("long_beach")
p = model.predict(lb)
html, res = trust_report(lb["target"], p, {"sex": lb["gender"].map({0: "female", 1: "male"})}, threshold=0.3)
open("trust_report_long_beach.html", "w", encoding="utf-8").write(html)
for status, msg in res["findings"]:
    print(f"[{status}] {msg}")

local, rest = lb.iloc[:60], lb.iloc[60:]
recal = Recalibrator("intercept").fit(local["target"], model.predict(local))
p_rest = recal.transform(model.predict(rest))
print(f"After updating on 60 local patients: observed/expected on the other {len(rest)} = "
      f"{rest['target'].sum() / p_rest.sum():.2f}")
print("Report written to trust_report_long_beach.html")
