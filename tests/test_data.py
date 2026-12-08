import numpy as np

from trustcard.data import CORE, FULL, PRESETS, SITES, TARGET, clean, load_all, load_site, site_summary


def test_all_four_sites_load_with_the_same_columns():
    data = load_all()
    assert set(data) == set(SITES)
    assert {s: len(d) for s, d in data.items()} == {"cleveland": 303, "budapest": 294, "long_beach": 200, "switzerland": 123}
    for d in data.values():
        assert list(d.columns) == FULL + [TARGET]
        assert set(d[TARGET].unique()) <= {0, 1}


def test_impossible_values_become_missing():
    import pandas as pd
    df = pd.DataFrame({"fluoroscopy_vessels": [0, 9], "serum_cholesterol": [0, 200], "resting_blood_pressure": [0, 120],
                       TARGET: [0, 1]})
    c = clean(df)
    assert np.isnan(c.loc[1, "fluoroscopy_vessels"]) and np.isnan(c.loc[0, "serum_cholesterol"])
    assert np.isnan(c.loc[0, "resting_blood_pressure"]) and c["age"].isna().all()


def test_switzerland_has_no_cholesterol_and_presets_are_consistent():
    assert load_site("switzerland")["serum_cholesterol"].isna().all()
    assert set(CORE) < set(FULL) and len(CORE) == 9 and len(FULL) == 13
    assert PRESETS["core"][1] == CORE
    s = site_summary(load_all())
    assert "Thallium stress test" in s.loc[s.site.str.contains("Budapest"), "features mostly missing"].iloc[0]
