import numpy as np
import pytest

from trustcard.data import CORE, FULL, load_site
from trustcard.model import RiskModel

PATIENT = {"age": 62, "gender": 1, "chest_pain_type": 3, "resting_blood_pressure": 140, "serum_cholesterol": 260,
           "high_fasting_blood_sugar": 0, "resting_ecg_results": 2, "maximum_exercise_heart_rate": 120,
           "exercise_induced_angina": 1}


@pytest.fixture(scope="module")
def core():
    return RiskModel(CORE, "core").fit(load_site("cleveland"))


def test_predictions_are_probabilities(core):
    p = core.predict(load_site("budapest"))
    assert p.shape == (294,) and np.all((p > 0) & (p < 1))


def test_explanation_is_exact(core):
    e = core.explain(PATIENT)
    assert np.isclose(core.baseline_logit + e["contribution"].sum(), core.logit(PATIENT)[0])
    assert len(e) == len(CORE) and not e["missing"].any()


def test_missing_inputs_are_imputed_and_flagged(core):
    pat = dict(PATIENT)
    pat.pop("serum_cholesterol")
    e = core.explain(pat)
    row = e[e.feature == "serum_cholesterol"].iloc[0]
    assert row["missing"] and "not measured" in row["value"]
    assert np.isfinite(core.predict(pat)[0])


def test_effects_point_the_clinically_expected_way(core):
    base = core.predict(PATIENT)[0]
    assert core.predict({**PATIENT, "chest_pain_type": 2})[0] < base        # non-anginal pain vs asymptomatic
    assert core.predict({**PATIENT, "maximum_exercise_heart_rate": 175})[0] < base
    assert core.predict({**PATIENT, "exercise_induced_angina": 0})[0] < base
    assert core.predict({**PATIENT, "age": 40})[0] < base


def test_full_model_and_oof(core):
    full = RiskModel(FULL, "full").fit(load_site("cleveland"))
    oof = full.oof_predictions(load_site("cleveland"))
    assert oof.shape == (303,) and np.all((oof > 0) & (oof < 1))
    assert full.coefficients().shape[0] > len(FULL)
    with pytest.raises(RuntimeError):
        RiskModel(CORE).predict(load_site("cleveland"))
