import numpy as np
import pandas as pd

from p1 import TARGET, split, summary


def test_split_is_stratified_and_deterministic():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"ID": range(1000), TARGET: (rng.random(1000) < 0.22).astype(int)})
    a, b = split(df), split(df)
    assert a.equals(b)
    assert a.value_counts().to_dict() == {"dev": 600, "validation": 200, "test": 200}
    for part in ["dev", "validation", "test"]:
        assert abs(df.loc[a == part, TARGET].mean() - df[TARGET].mean()) < 0.01


def test_metrics_on_known_scores():
    y = np.array([0, 0, 1, 1])
    assert summary(y, np.array([0.1, 0.2, 0.8, 0.9])) == {"AUC": 1.0, "Gini": 1.0, "KS": 1.0}
    flat = summary(y, np.zeros(4))
    assert flat["AUC"] == 0.5 and flat["KS"] == 0.0
