import numpy as np
import pandas as pd

from trustcard.cli import main


def test_evaluate_command(tmp_path, capsys):
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.98, 400)
    df = pd.DataFrame({"outcome": rng.binomial(1, p), "risk": p, "sex": rng.choice(["f", "m"], 400)})
    df.to_csv(tmp_path / "preds.csv", index=False)
    assert main(["evaluate", str(tmp_path / "preds.csv"), "--group", "sex", "--out", str(tmp_path / "r.html")]) == 0
    assert (tmp_path / "r.html").read_text().startswith("<!doctype html>")
    assert "calibrated" in capsys.readouterr().out


def test_study_command(tmp_path):
    assert main(["study", "--out", str(tmp_path / "s"), "--bootstrap", "50"]) == 0
    for f in ("validation.png", "model_card_core.md", "model_card_full.md", "validation_core.csv", "study.json"):
        assert (tmp_path / "s" / f).exists()
