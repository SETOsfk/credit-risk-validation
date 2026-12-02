import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import model as M


def test_numeric_bins_are_monotone():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=5000))
    y = pd.Series((rng.random(5000) < 1 / (1 + np.exp(-x))).astype(int))
    rate = y.groupby(pd.cut(x, M.bin_numeric(x, y)["cuts"]), observed=True).mean()
    assert len(rate) > 2 and (rate.diff().dropna() > 0).all()


def test_points_add_up_to_the_score_and_scaling_holds():
    rng = np.random.default_rng(1)
    n = 4000
    df = pd.DataFrame({"LIMIT_BAL": rng.integers(10, 500, n) * 1000, "PAY_1": rng.choice([-2, -1, 0, 1, 2], n)})
    df["default"] = (rng.random(n) < 1 / (1 + np.exp(1.5 + df["LIMIT_BAL"] / 4e5 - 0.6 * df["PAY_1"]))).astype(int)
    sc = M.fit_scorecard(df, ["LIMIT_BAL", "PAY_1"])
    pts = M.scorecard_points(sc).set_index(["feature", "bin"])["points"]
    total = sum(M.labels(sc["specs"][f], df[f]).map(pts[f]) for f in sc["features"])
    assert np.allclose(total, M.score(sc, df)[0])
    factor, offset = M.scaling()  # 600 points at 50:1 good:bad, +20 points per doubling
    assert np.isclose(offset - factor * np.log(1 / 50), 600) and np.isclose(offset - factor * np.log(1 / 100), 620)


def test_psi_is_zero_for_same_data_and_large_under_shift():
    a = np.random.default_rng(2).normal(size=10000)
    assert M.psi(a, a) < 1e-9 and M.psi(a, a + 1) > 0.25


def test_delong_auc_matches_sklearn():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 2000)
    s1, s2 = y + rng.normal(size=2000), y + rng.normal(scale=2, size=2000)
    a1, a2, z, p = M.delong(y, s1, s2)
    assert np.isclose(a1, roc_auc_score(y, s1)) and np.isclose(a2, roc_auc_score(y, s2)) and z > 0 and p < 0.05


def test_hosmer_lemeshow_has_the_right_size_and_catches_halved_pds():
    rng = np.random.default_rng(4)
    pvals = []
    for _ in range(200):  # calibrated PDs: about 5% of runs should reject at 0.05
        p = rng.uniform(0.05, 0.6, 6000)
        y = (rng.random(6000) < p).astype(int)
        pvals.append(M.hosmer_lemeshow(y, p)[1])
    assert 0.02 < np.mean(np.array(pvals) < 0.05) < 0.09
    assert M.hosmer_lemeshow(y, p / 2)[1] < 1e-6
