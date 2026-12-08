"""An interpretable risk model: logistic regression with exact per-patient explanations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FEATURE_BY_NAME, TARGET

C_GRID = np.logspace(-3, 2, 16)


def _columns(features):
    cats = [f for f in features if FEATURE_BY_NAME[f].kind == "categorical"]
    nums = [f for f in features if f not in cats]
    return nums, cats


def make_pipeline_for(features: list[str], C: float = 1.0) -> Pipeline:
    nums, cats = _columns(features)
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cats),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(C=C, max_iter=5000))])


class RiskModel:
    """L2-regularised logistic regression on a fixed feature list.

    Missing values are filled with the training median (numbers) or most frequent value (categories), and the
    explanation says so. Because the model is linear in its inputs, the explanation is exact: the log-odds of a
    patient equal the log-odds of an average training patient plus one contribution per feature.
    """

    def __init__(self, features: list[str], name: str = "model"):
        self.features = list(features)
        self.name = name
        self.pipe: Pipeline | None = None
        self.C: float | None = None

    # ------------------------------------------------------------------ training
    def fit(self, df: pd.DataFrame, y=None, seed: int = 0) -> "RiskModel":
        y = df[TARGET].to_numpy() if y is None else np.asarray(y)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        search = GridSearchCV(make_pipeline_for(self.features), {"lr__C": C_GRID}, scoring="neg_log_loss", cv=cv)
        search.fit(df[self.features], y)
        self.C = float(search.best_params_["lr__C"])
        self.pipe = make_pipeline_for(self.features, self.C).fit(df[self.features], y)
        Xt = self.pipe.named_steps["pre"].transform(df[self.features])
        self._mean_t = Xt.mean(axis=0)
        self._groups = self._feature_groups()
        self.n_train = len(y)
        self.prevalence = float(np.mean(y))
        return self

    def oof_predictions(self, df: pd.DataFrame, seed: int = 0, repeats: int = 1) -> np.ndarray:
        """Cross-validated (out-of-fold) risks with the chosen C, averaged over repeats."""
        y = df[TARGET].to_numpy()
        out = np.zeros(len(df))
        for r in range(repeats):
            cv = StratifiedKFold(5, shuffle=True, random_state=seed + r)
            out += cross_val_predict(make_pipeline_for(self.features, self.C or 1.0), df[self.features], y, cv=cv,
                                     method="predict_proba")[:, 1]
        return out / repeats

    # ------------------------------------------------------------------ prediction
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        self._check()
        return self.pipe.predict_proba(self._frame(df))[:, 1]

    def logit(self, df: pd.DataFrame) -> np.ndarray:
        self._check()
        return self.pipe.decision_function(self._frame(df))

    def _frame(self, df) -> pd.DataFrame:
        if isinstance(df, dict):
            df = pd.DataFrame([df])
        df = df.copy()
        for f in self.features:
            if f not in df:
                df[f] = np.nan
        return df[self.features].astype(float)

    def _check(self):
        if self.pipe is None:
            raise RuntimeError("Call fit() first.")

    # ------------------------------------------------------------------ explanation
    def _feature_groups(self) -> dict[str, list[int]]:
        pre = self.pipe.named_steps["pre"]
        nums, cats = _columns(self.features)
        groups, k = {}, 0
        for f in nums:
            groups[f] = [k]
            k += 1
        ohe = pre.named_transformers_["cat"].named_steps["onehotencoder"] if cats else None
        for f, levels in zip(cats, ohe.categories_ if ohe is not None else []):
            groups[f] = list(range(k, k + len(levels)))
            k += len(levels)
        return groups

    @property
    def baseline_logit(self) -> float:
        lr = self.pipe.named_steps["lr"]
        return float(lr.intercept_[0] + lr.coef_[0] @ self._mean_t)

    def explain(self, patient: dict) -> pd.DataFrame:
        """Per-feature contributions to the log-odds, relative to an average training patient."""
        self._check()
        frame = self._frame(patient)
        Xt = self.pipe.named_steps["pre"].transform(frame)[0]
        coef = self.pipe.named_steps["lr"].coef_[0]
        rows = []
        for f in self.features:
            idx = self._groups[f]
            contrib = float(coef[idx] @ (Xt[idx] - self._mean_t[idx]))
            raw = frame.iloc[0][f]
            meta = FEATURE_BY_NAME[f]
            if pd.isna(raw):
                shown = "not measured (typical value assumed)"
            elif meta.codes:
                shown = meta.codes.get(int(raw), str(raw))
            else:
                shown = f"{raw:g} {meta.unit}".strip()
            rows.append({"feature": f, "label": meta.label, "value": shown, "contribution": contrib,
                         "odds_ratio": float(np.exp(contrib)), "missing": bool(pd.isna(raw))})
        out = pd.DataFrame(rows).sort_values("contribution", key=np.abs, ascending=False).reset_index(drop=True)
        return out

    def coefficients(self) -> pd.DataFrame:
        """Standardised coefficients (per SD for numbers, per level for categories)."""
        self._check()
        pre = self.pipe.named_steps["pre"]
        coef = self.pipe.named_steps["lr"].coef_[0]
        names = []
        nums, cats = _columns(self.features)
        names += [FEATURE_BY_NAME[f].label + " (per SD)" for f in nums]
        if cats:
            ohe = pre.named_transformers_["cat"].named_steps["onehotencoder"]
            for f, levels in zip(cats, ohe.categories_):
                names += [f"{FEATURE_BY_NAME[f].label}: {FEATURE_BY_NAME[f].codes.get(int(v), v)}" for v in levels]
        return pd.DataFrame({"term": names, "log_odds": coef, "odds_ratio": np.exp(coef)})
