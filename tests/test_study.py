"""The four-hospital study's headline findings, as reproducible checks."""
from trustcard.card import model_card
from trustcard.report import trust_report


def test_internal_discrimination(study):
    s = study.summaries
    assert 0.83 < s["core"]["cleveland"]["auroc"] < 0.89
    assert 0.88 < s["full"]["cleveland"]["auroc"] < 0.94
    assert abs(s["core"]["cleveland"]["o_e"] - 1) < 0.05


def test_full_model_underpredicts_at_two_new_hospitals_core_model_less(study):
    s = study.summaries
    for site in ("long_beach", "switzerland"):
        assert s["full"][site]["o_e"] > 1.5
        assert s["core"][site]["o_e"] < s["full"][site]["o_e"]
    assert abs(s["core"]["long_beach"]["o_e"] - 1) < 0.1


def test_local_intercept_update_restores_calibration(study):
    for preset in ("core", "full"):
        for site, res in study.recalibration[preset].items():
            assert abs(res["intercept"]["o_e_after"] - 1) < 0.05, (preset, site)


def test_conformal_coverage_internal_vs_shift(study):
    assert abs(study.coverage["core"]["cleveland"]["coverage"] - 0.9) < 0.03
    assert study.coverage["full"]["long_beach"]["coverage"] < 0.85     # coverage breaks under shift


def test_model_card_and_report(study):
    card = model_card(study, "core")
    for s in ("## Intended use", "## Quantitative analyses", "Budapest", "Not intended", "Women are under-represented"):
        assert s in card
    y, p = study.outcomes["long_beach"], study.risks[("full", "long_beach")]
    html, res = trust_report(y, p, {"sex": study.data["long_beach"]["gender"]}, threshold=0.3, n_boot=50)
    assert html.startswith("<!doctype html>") and "data:image/png;base64" in html and "<script" not in html.lower()
    assert any(t == "fail" and "calibrated" in m for t, m in res["findings"])
    assert "Recalibration" in html
