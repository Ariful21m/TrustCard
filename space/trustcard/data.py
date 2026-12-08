"""The UCI Heart Disease data from four hospitals, with feature descriptions for forms and reports."""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources

import numpy as np
import pandas as pd

TARGET = "target"

SITES = {
    "cleveland": ("Cleveland Clinic, USA", "heart_cleveland.csv"),
    "budapest": ("Hungarian Institute of Cardiology, Budapest", "heart_budapest.csv"),
    "long_beach": ("VA Medical Center, Long Beach, USA", "heart_long_beach.csv"),
    "switzerland": ("University Hospitals Zurich and Basel", "heart_switzerland.csv"),
}


@dataclass
class Feature:
    name: str
    label: str
    kind: str                      # "numeric" | "binary" | "categorical"
    unit: str = ""
    codes: dict = field(default_factory=dict)
    lo: float | None = None
    hi: float | None = None
    default: float | None = None
    routine: bool = True           # measured without angiography-era stress imaging


FEATURES = [
    Feature("age", "Age", "numeric", "years", lo=18, hi=100, default=55),
    Feature("gender", "Sex", "binary", codes={0: "female", 1: "male"}, default=1),
    Feature("chest_pain_type", "Chest pain type", "categorical",
            codes={0: "typical angina", 1: "atypical angina", 2: "non-anginal pain", 3: "asymptomatic"}, default=3),
    Feature("resting_blood_pressure", "Resting blood pressure", "numeric", "mmHg", lo=70, hi=230, default=130),
    Feature("serum_cholesterol", "Serum cholesterol", "numeric", "mg/dl", lo=80, hi=650, default=240),
    Feature("high_fasting_blood_sugar", "Fasting blood sugar > 120 mg/dl", "binary", codes={0: "no", 1: "yes"}, default=0),
    Feature("resting_ecg_results", "Resting ECG", "categorical",
            codes={0: "normal", 1: "ST-T wave abnormality", 2: "left ventricular hypertrophy"}, default=0),
    Feature("maximum_exercise_heart_rate", "Maximum heart rate on exercise", "numeric", "bpm", lo=60, hi=220, default=150),
    Feature("exercise_induced_angina", "Angina on exercise", "binary", codes={0: "no", 1: "yes"}, default=0),
    Feature("exercise_st_depression", "ST depression on exercise", "numeric", "mm", lo=0, hi=7, default=1.0, routine=False),
    Feature("exercise_st_slope", "Slope of peak exercise ST segment", "categorical",
            codes={0: "upsloping", 1: "flat", 2: "downsloping"}, default=1, routine=False),
    Feature("fluoroscopy_vessels", "Major vessels coloured by fluoroscopy", "numeric", "vessels", lo=0, hi=3,
            default=0, routine=False),
    Feature("thallium_stress_test", "Thallium stress test", "categorical",
            codes={0: "normal", 1: "fixed defect", 2: "reversible defect"}, default=0, routine=False),
]
FEATURE_BY_NAME = {f.name: f for f in FEATURES}
FULL = [f.name for f in FEATURES]
CORE = [f.name for f in FEATURES if f.routine]
PRESETS = {
    "core": ("Core model: 9 routine measurements", CORE),
    "full": ("Full model: 13 measurements including stress-test and fluoroscopy results", FULL),
}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Columns in a fixed order; impossible values become missing."""
    df = df.copy()
    for f in FULL:
        if f not in df:
            df[f] = np.nan
    df.loc[df["fluoroscopy_vessels"] > 3, "fluoroscopy_vessels"] = np.nan
    for col in ("resting_blood_pressure", "serum_cholesterol"):
        df.loc[df[col] <= 0, col] = np.nan
    cols = FULL + ([TARGET] if TARGET in df else [])
    return df[cols]


def load_site(site: str) -> pd.DataFrame:
    if site not in SITES:
        raise KeyError(f"Unknown site {site!r}. Choose from {', '.join(SITES)}.")
    with resources.files("trustcard").joinpath("data", SITES[site][1]).open("r") as f:
        df = pd.read_csv(f)
    return clean(df)


def load_all() -> dict[str, pd.DataFrame]:
    return {s: load_site(s) for s in SITES}


def site_summary(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for s, df in data.items():
        miss = df[FULL].isna().mean()
        rows.append({"site": SITES[s][0], "patients": len(df), "disease prevalence": round(df[TARGET].mean(), 3),
                     "mean age": round(df["age"].mean(), 1), "male": round(df["gender"].mean(), 3),
                     "features mostly missing": ", ".join(FEATURE_BY_NAME[c].label for c in miss[miss > 0.5].index) or "none"})
    return pd.DataFrame(rows)
