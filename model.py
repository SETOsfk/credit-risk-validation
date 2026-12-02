"""P1 weeks 2–3: WoE scorecard (champion), LightGBM (challenger), independent validation on the frozen test set.

Usage: python model.py "data/raw/default of credit card clients.xls"
Writes reports/scorecard.csv and results.json (the report and the dashboard read it).
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # keeps `python -I model.py` working

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from p1 import BILL, PAY, PAY_AMT, ROOT, SEED, TARGET, boot_auc, load, split, summary

AUDIT_ONLY = ["SEX", "MARRIAGE", "AGE"]  # sub-group audit dimensions, never model inputs (decisions.md)
NUMERIC = ["LIMIT_BAL", *BILL, *PAY_AMT, "UTIL_1", "PAYR_1"]
CANDIDATES = ["EDUCATION", *PAY, *NUMERIC]
MIN_BIN, MIN_CAT, MIN_IV, MAX_CORR = 0.05, 0.02, 0.02, 0.7
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50  # 600 points at 50:1 good:bad; +20 points doubles the odds
LGD = 0.45  # assumption for the business view only (Basel foundation-IRB value for senior unsecured claims)


def add_features(df):
    df = df.copy()
    df["UTIL_1"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
    df["PAYR_1"] = np.where(df["BILL_AMT2"] > 0, df["PAY_AMT1"] / df["BILL_AMT2"].clip(lower=1), np.nan)
    return df


# ---------------------------------------------------------------- WoE binning
def _rates(codes, y):
    g = pd.DataFrame({"b": codes, "y": np.asarray(y)}).groupby("b", sort=True)["y"]
    return g.size(), g.mean()


def bin_numeric(x, y, n_start=20):
    """Quantile start bins, then merge neighbours until the bad rate is monotone and every bin has ≥ 5% of rows."""
    s, ys = x.dropna(), y[x.notna()]
    direction = np.sign(stats.spearmanr(s, ys).statistic) or 1.0
    cuts = [-np.inf, *np.unique(np.quantile(s, np.linspace(0, 1, n_start + 1))[1:-1]), np.inf]
    while len(cuts) > 2:
        size, rate = _rates(pd.cut(s, cuts, labels=False), ys)
        if len(size) < len(cuts) - 1:  # an empty bin: drop one of its edges
            empty = sorted(set(range(len(cuts) - 1)) - set(size.index))[0]
            cuts.pop(empty + 1 if empty + 1 < len(cuts) - 1 else empty)
            continue
        r, n = rate.to_numpy(), size.to_numpy()
        bad_steps = np.where(np.diff(r) * direction <= 0)[0]  # ties merge too: same WoE, same points
        small = np.where(n < MIN_BIN * len(y))[0]
        if len(bad_steps):
            i = bad_steps[np.argmin(np.abs(np.diff(r))[bad_steps])]
        elif len(small):
            j = small[np.argmin(n[small])]
            i = 0 if j == 0 else j - 1 if j == len(r) - 1 or abs(r[j] - r[j - 1]) <= abs(r[j + 1] - r[j]) else j
        else:
            break
        cuts.pop(i + 1)
    return {"kind": "numeric", "cuts": cuts}


def bin_categorical(x, y, ordered):
    """Codes below 2% of rows join a neighbour (ordered) or the group with the closest bad rate (nominal)."""
    groups = [[v] for v in sorted(x.unique())]
    while len(groups) > 1:
        size, rate = _rates(x.map({v: k for k, g in enumerate(groups) for v in g}), y)
        n, r = size.to_numpy(), rate.to_numpy()
        small = np.where(n < MIN_CAT * len(y))[0]
        if not len(small):
            break
        j = small[np.argmin(n[small])]
        cand = [k for k in (j - 1, j + 1) if 0 <= k < len(groups)] if ordered else [k for k in range(len(groups)) if k != j]
        k = min(cand, key=lambda c: abs(r[c] - r[j]))
        groups[min(j, k)] = sorted(groups[j] + groups[k])
        del groups[max(j, k)]
    return {"kind": "categorical", "groups": groups}


def _fmt(v):
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"


def bin_names(spec):
    """Bin labels in their natural order."""
    if spec["kind"] == "categorical":
        return ["/".join(map(str, g)) for g in spec["groups"]] + ["unseen"]
    c = spec["cuts"]
    if len(c) == 2:
        return ["all", "missing"]
    names = [f"≤{_fmt(c[1])}"] + [f"{_fmt(a)} – {_fmt(b)}" for a, b in zip(c[1:-2], c[2:-1])] + [f">{_fmt(c[-2])}"]
    return names + ["missing"]


def labels(spec, x):
    names = bin_names(spec)
    if spec["kind"] == "numeric":
        out = pd.cut(x, spec["cuts"], labels=names[:-1]).astype(object)
        return out.where(x.notna(), "missing")
    return x.map({v: name for g, name in zip(spec["groups"], names) for v in g}).fillna("unseen")


def woe_table(lab, y, order):
    t = pd.DataFrame({"bin": lab, "y": np.asarray(y)}).groupby("bin")["y"].agg(n="size", bad="sum")
    t = t.reindex([b for b in order if b in t.index])
    t["good"] = t["n"] - t["bad"]
    B, G = t["bad"].sum(), t["good"].sum()
    t["bad_rate"] = t["bad"] / t["n"]
    t["woe"] = np.log(((t["bad"] + 0.5) / B) / ((t["good"] + 0.5) / G))  # higher = riskier
    t["iv"] = (t["bad"] / B - t["good"] / G) * t["woe"]
    return t


def fit_bins(dev, features):
    specs = {}
    for f in features:
        y = dev[TARGET]
        spec = bin_numeric(dev[f], y) if f in NUMERIC else bin_categorical(dev[f], y, ordered=f in PAY)
        spec["table"] = woe_table(labels(spec, dev[f]), y, bin_names(spec))
        specs[f] = spec
    return specs


def woe(specs, df, features):
    return pd.DataFrame({f: labels(specs[f], df[f]).map(specs[f]["table"]["woe"]).fillna(0.0).astype(float)
                         for f in features}, index=df.index)


# ---------------------------------------------------------------- champion
def fit_scorecard(dev, features):
    specs = fit_bins(dev, features)
    iv = pd.Series({f: specs[f]["table"]["iv"].sum() for f in features}).sort_values(ascending=False)
    dropped = {f: f"IV {iv[f]:.3f} < {MIN_IV}" for f in iv.index if iv[f] < MIN_IV}
    keep = [f for f in iv.index if f not in dropped]
    W = woe(specs, dev, keep)
    corr = W.corr()
    chosen = []
    for f in keep:  # highest IV first; drop anything too correlated with a kept feature
        clash = [g for g in chosen if abs(corr.loc[f, g]) > MAX_CORR]
        if clash:
            dropped[f] = f"WoE correlation {corr.loc[f, clash[0]]:.2f} with {clash[0]}"
        else:
            chosen.append(f)
    while True:  # in WoE space every coefficient must be positive
        lr = LogisticRegression(C=1e6, max_iter=5000).fit(W[chosen], dev[TARGET])
        coef = pd.Series(lr.coef_[0], index=chosen)
        if (coef > 0).all():
            break
        dropped[coef.idxmin()] = f"coefficient {coef.min():.3f} has the wrong sign"
        chosen.remove(coef.idxmin())
    return {"specs": specs, "iv": iv, "features": chosen, "lr": lr, "coef": coef, "dropped": dropped}


def scaling():
    factor = PDO / np.log(2)
    return factor, BASE_SCORE - factor * np.log(BASE_ODDS)


def scorecard_points(sc):
    factor, offset = scaling()
    n, b0 = len(sc["features"]), sc["lr"].intercept_[0]
    rows = [{"feature": f, "bin": b, "n": int(r["n"]), "bad_rate": r["bad_rate"], "woe": r["woe"],
             "points": -factor * (sc["coef"][f] * r["woe"] + b0 / n) + offset / n}
            for f in sc["features"] for b, r in sc["specs"][f]["table"].iterrows()]
    return pd.DataFrame(rows)


def score(sc, df):
    """Scorecard points and PD for each row."""
    factor, offset = scaling()
    W = woe(sc["specs"], df, sc["features"])
    logit = sc["lr"].intercept_[0] + W.to_numpy() @ sc["coef"].to_numpy()
    return offset - factor * logit, 1 / (1 + np.exp(-logit))


# ---------------------------------------------------------------- challenger
def fit_lgbm(dev, val, cols):
    X = lambda d: d[cols].astype({"EDUCATION": "category"})
    mono = [-1 if c == "LIMIT_BAL" else 1 if c == "UTIL_1" else 0 for c in cols]
    best = None
    for leaves in (15, 31, 63):
        for mcs in (50, 200):
            for l2 in (0.0, 5.0):
                m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=leaves, min_child_samples=mcs,
                                       reg_lambda=l2, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                       monotone_constraints=mono, random_state=SEED, verbose=-1)
                m.fit(X(dev), dev[TARGET], eval_X=X(val), eval_y=val[TARGET], eval_metric="auc",
                      callbacks=[lgb.early_stopping(100, verbose=False)])
                auc = roc_auc_score(val[TARGET], m.predict_proba(X(val))[:, 1])
                if best is None or auc > best[0]:
                    best = (auc, m, {"num_leaves": leaves, "min_child_samples": mcs, "reg_lambda": l2,
                                     "trees": int(m.best_iteration_), "validation_auc": auc})
    return best[1], X, best[2]


# ---------------------------------------------------------------- validation statistics
def delong(y, s1, s2):
    """DeLong test for two correlated AUCs on the same rows (fast midrank version, Sun & Xu 2014)."""
    y = np.asarray(y).astype(bool)

    def parts(s):
        s = np.asarray(s, dtype=float)
        pos, neg = s[y], s[~y]
        m, n = len(pos), len(neg)
        r = stats.rankdata(np.concatenate([pos, neg]))
        v10 = (r[:m] - stats.rankdata(pos)) / n
        v01 = 1 - (r[m:] - stats.rankdata(neg)) / m
        return v10.mean(), v10, v01

    a1, p10, p01 = parts(s1)
    a2, q10, q01 = parts(s2)
    S = np.cov(np.vstack([p10, q10])) / len(p10) + np.cov(np.vstack([p01, q01])) / len(p01)
    z = (a1 - a2) / np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return float(a1), float(a2), float(z), float(2 * stats.norm.sf(abs(z)))


def hosmer_lemeshow(y, p, g=10):
    """Out-of-sample HL: the PDs were not fitted on these rows, so df = number of groups (not groups − 2)."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["g"] = pd.qcut(d["p"], g, labels=False, duplicates="drop")
    t = d.groupby("g").agg(n=("y", "size"), obs=("y", "sum"), exp=("p", "sum"), mean_p=("p", "mean"), rate=("y", "mean"))
    chi2 = float((((t["obs"] - t["exp"]) ** 2) / (t["exp"] * (1 - t["exp"] / t["n"]))).sum())
    return chi2, float(stats.chi2.sf(chi2, len(t))), t


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibration(y, p):
    chi2, hp, t = hosmer_lemeshow(y, p)
    cal = LogisticRegression(C=1e6).fit(logit(p), y)
    return {"brier": float(brier_score_loss(y, p)), "hl_chi2": chi2, "hl_p": hp, "mean_pd": float(np.mean(p)),
            "slope": float(cal.coef_[0, 0]), "intercept": float(cal.intercept_[0]),
            "deciles": t[["n", "mean_p", "rate"]].round(4).to_dict("records")}


def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.clip(np.histogram(expected, edges)[0] / len(expected), 1e-6, None)
    a = np.clip(np.histogram(actual, edges)[0] / len(actual), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def csi(dev_lab, test_lab):
    e = dev_lab.value_counts(normalize=True)
    a = test_lab.value_counts(normalize=True).reindex(e.index).fillna(1e-6).clip(lower=1e-6)
    return float(((a - e) * np.log(a / e)).sum())


def pd_gap(y, p):
    """Predicted minus observed default rate (pp) and its z-score under the model's own binomial variance."""
    y, p = np.asarray(y), np.asarray(p)
    return float((p.mean() - y.mean()) * 100), float((p.sum() - y.sum()) / np.sqrt((p * (1 - p)).sum()))


def cutoffs(y, pd_, ead, rates, scores=None):
    y, pd_, ead = map(np.asarray, (y, pd_, ead))
    order = np.argsort(pd_, kind="stable")
    rows = []
    for r in rates:
        approved = np.zeros(len(y), bool)
        approved[order[: int(round(r * len(y)))]] = True
        row = {"approval_rate": float(r), "bad_rate_approved": float(y[approved].mean()),
               "defaults_rejected": float(y[~approved].sum() / y.sum()),
               "expected_loss_m": float((pd_[approved] * LGD * ead[approved]).sum() / 1e6),
               "realised_loss_m": float((y[approved] * LGD * ead[approved]).sum() / 1e6)}
        if scores is not None:
            row["cutoff_score"] = float(np.asarray(scores)[approved].min())
        rows.append(row)
    return rows


def roc_points(y, p, points=101):
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.unique(np.linspace(0, len(fpr) - 1, points).astype(int))
    return [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idx]


# ---------------------------------------------------------------- run
def main(path):
    df = add_features(load(path))
    s = split(df)
    dev, val, test = df[s == "dev"], df[s == "validation"], df[s == "test"]
    frozen = (ROOT / "data/test_ids.sha256").read_text().strip()
    assert hashlib.sha256(",".join(map(str, sorted(test["ID"]))).encode()).hexdigest() == frozen, "test set changed"

    sc = fit_scorecard(dev, CANDIDATES)
    pts = scorecard_points(sc)
    pts.round({"bad_rate": 4, "woe": 4, "points": 2}).to_csv(ROOT / "reports/scorecard.csv", index=False)
    gbm, X, params = fit_lgbm(dev, val, CANDIDATES)

    probs = {name: (*score(sc, d), gbm.predict_proba(X(d))[:, 1]) for name, d in (("dev", dev), ("validation", val), ("test", test))}
    res = {"rows": int(len(df)), "champion": {"features": sc["features"], "coef": sc["coef"].round(4).to_dict(), "dropped": sc["dropped"],
                        "iv": sc["iv"].round(4).to_dict()},
           "challenger": params,
           "discrimination": {name: {"scorecard": summary(d[TARGET], probs[name][1]), "lightgbm": summary(d[TARGET], probs[name][2]),
                                     "one_rule": summary(d[TARGET], d["PAY_1"])}
                              for name, d in (("dev", dev), ("validation", val), ("test", test))}}

    y = test[TARGET].to_numpy()
    sc_score, sc_p, g_p = probs["test"]
    _, sc_pv, g_pv = probs["validation"]
    yv = val[TARGET].to_numpy()
    a1, a2, z, pval = delong(y, g_p, sc_p)
    res["test"] = {"n": int(len(y)), "defaults": int(y.sum()), "default_rate": float(y.mean()),
                   "gini_ci": {k: [2 * v - 1 for v in boot_auc(y, p, n=2000)]
                               for k, p in (("scorecard", sc_p), ("lightgbm", g_p), ("one_rule", test["PAY_1"]))},
                   "delong": {"auc_lightgbm": a1, "auc_scorecard": a2, "z": z, "p": pval}}

    res["calibration"] = {"base_brier": float(brier_score_loss(y, np.full(len(y), dev[TARGET].mean())))}
    for k, p, pv in (("scorecard", sc_p, sc_pv), ("lightgbm", g_p, g_pv)):
        recal = LogisticRegression(C=1e6).fit(logit(pv), yv)  # two-parameter fix fitted on validation, judged on test
        res["calibration"][k] = calibration(y, p) | {"hl_p_validation": hosmer_lemeshow(yv, pv)[1]}
        res["calibration"][k + "_recalibrated"] = calibration(y, recal.predict_proba(logit(p))[:, 1])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(sc_pv, yv)  # tried, not adopted (decisions.md)
    res["calibration"]["scorecard_isotonic"] = calibration(y, iso.predict(sc_p))
    cuts = bin_numeric(pd.Series(sc_pv), pd.Series(yv))["cuts"]  # the WoE binning applied to the PD itself: a master scale
    band_pd = pd.Series(yv).groupby(pd.cut(sc_pv, cuts, labels=False)).agg(["mean", "size"])
    res["calibration"]["scorecard_bands"] = calibration(y, band_pd["mean"].reindex(pd.cut(sc_p, cuts, labels=False)).to_numpy())
    f, o = scaling()
    to_score = lambda q: None if not 0 < q < 1 else float(o - f * np.log(q / (1 - q)))
    res["pd_bands"] = [{"score_min": to_score(cuts[i + 1]), "score_max": to_score(cuts[i]), "pd": float(r["mean"]), "n": int(r["size"])}  # [min, max); None = open
                       for i, r in band_pd.iterrows()]

    dev_score, _, dev_g = probs["dev"]
    top = sc["iv"][sc["features"]].sort_values(ascending=False).index[:5]
    shift = (test["LIMIT_BAL"] <= 50000).to_numpy()
    res["stability"] = {
        "psi_score_validation": psi(dev_score, probs["validation"][0]), "psi_score_test": psi(dev_score, sc_score),
        "psi_lgbm_test": psi(dev_g, g_p),
        "csi_test": {f: csi(labels(sc["specs"][f], dev[f]), labels(sc["specs"][f], test[f])) for f in top},
        "shift_scenario": {"name": "Test clients with a credit limit of 50,000 NT$ or less", "n": int(shift.sum()),
                           "default_rate": float(y[shift].mean()), "psi_score": psi(dev_score, sc_score[shift]),
                           "gini_scorecard": summary(y[shift], sc_p[shift])["Gini"],
                           "gini_lightgbm": summary(y[shift], g_p[shift])["Gini"],
                           "mean_pd_scorecard": float(sc_p[shift].mean()), "mean_pd_lightgbm": float(g_p[shift].mean())}}

    groups = {"Men": test["SEX"] == 1, "Women": test["SEX"] == 2, "Age 21–30": test["AGE"] <= 30,
              "Age 31–45": test["AGE"].between(31, 45), "Age 46+": test["AGE"] >= 46}
    res["subgroups"] = []
    for k, m in groups.items():
        m = m.to_numpy()
        row = {"group": k, "n": int(m.sum()), "default_rate": float(y[m].mean())}
        for name, p in (("scorecard", sc_p), ("lightgbm", g_p)):
            gap, gz = pd_gap(y[m], p[m])
            row |= {f"gini_{name}": summary(y[m], p[m])["Gini"], f"pd_gap_pp_{name}": gap, f"pd_gap_z_{name}": gz}
        res["subgroups"].append(row)

    dup = df.drop(columns="ID").duplicated(keep=False)
    sens = {"baseline": summary(y, sc_p)["Gini"]}
    for name, d, feats in (("without_duplicate_rows", dev[~dup[dev.index]], CANDIDATES),
                           ("without_engineered_features", dev, [f for f in CANDIDATES if f not in ("UTIL_1", "PAYR_1")]),
                           ("without_education", dev, [f for f in CANDIDATES if f != "EDUCATION"])):
        sens[name] = summary(y, score(fit_scorecard(d, feats), test)[1])["Gini"]
    res["sensitivity"] = sens

    ead = test["BILL_AMT1"].clip(lower=0)
    rates = np.round(np.arange(0.30, 0.951, 0.01), 2)
    res["cutoffs"] = {"scorecard": cutoffs(y, sc_p, ead, rates, sc_score), "lightgbm": cutoffs(y, g_p, ead, rates)}
    res["roc"] = {"scorecard": roc_points(y, sc_p), "lightgbm": roc_points(y, g_p), "one_rule": roc_points(y, test["PAY_1"])}
    edges = np.arange(np.floor(sc_score.min() / 10) * 10, np.ceil(sc_score.max() / 10) * 10 + 1, 10)
    res["score_hist"] = {"edges": edges.tolist(),
                         "good": np.histogram(sc_score[y == 0], edges)[0].tolist(), "bad": np.histogram(sc_score[y == 1], edges)[0].tolist()}
    imp = pd.Series(gbm.booster_.feature_importance("gain"), index=CANDIDATES)
    res["lgbm_importance"] = (imp / imp.sum()).sort_values(ascending=False).round(4).to_dict()
    res["scorecard"] = pts.round({"bad_rate": 4, "woe": 4, "points": 2}).to_dict("records")
    factor, offset = scaling()
    res["scaling"] = {"pdo": PDO, "base_score": BASE_SCORE, "base_odds": BASE_ODDS, "factor": factor, "offset": offset,
                      "intercept": float(sc["lr"].intercept_[0])}
    (ROOT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    print(json.dumps({k: r[k] for k in ("champion", "challenger", "test", "sensitivity", "stability", "subgroups")}, indent=1, ensure_ascii=False))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "deciles"} if isinstance(v, dict) else v
                      for k, v in r["calibration"].items()}, indent=1))
