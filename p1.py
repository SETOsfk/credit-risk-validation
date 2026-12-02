"""P1 — credit risk scorecard + independent model validation.

Week 1: data quality audit, frozen dev/validation/test split, baselines.
Usage: python p1.py "data/raw/default of credit card clients.xls"
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

SEED = 2026
TARGET = "default"
PAY = [f"PAY_{i}" for i in range(1, 7)]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]
ROOT = Path(__file__).parent


def load(path):
    df = pd.read_excel(path, header=1)  # first row holds the X1..X23 labels
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET})
    assert df.shape == (30000, 25) and df["ID"].is_unique, df.shape
    return df


def audit(df):
    """(check, expected, rows affected) — counts only, nothing is changed."""
    documented_pay = [-1, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    dup = df.drop(columns="ID").duplicated(keep=False)
    inactive = (df[BILL] == 0).all(axis=1) & (df[PAY_AMT] == 0).all(axis=1)
    rows = [
        ("Missing values (any column)", "0", int(df.isna().any(axis=1).sum())),
        ("EDUCATION code 0, 5 or 6", "codes 1–4 only", int(df["EDUCATION"].isin([0, 5, 6]).sum())),
        ("MARRIAGE code 0", "codes 1–3 only", int((df["MARRIAGE"] == 0).sum())),
    ]
    rows += [(f"{c} code −2 or 0", "−1 (paid duly) or 1–9 (months late)",
              int((~df[c].isin(documented_pay)).sum())) for c in PAY]
    rows += [(f"{c} code 1 (one month late)", "similar counts across months", int((df[c] == 1).sum())) for c in PAY]
    rows += [
        ("Negative bill amount (any month)", "credit balance is possible", int((df[BILL] < 0).any(axis=1).sum())),
        ("Negative payment amount (any month)", "0", int((df[PAY_AMT] < 0).any(axis=1).sum())),
        ("AGE outside 18–100", "0", int((~df["AGE"].between(18, 100)).sum())),
        ("LIMIT_BAL ≤ 0", "0", int((df["LIMIT_BAL"] <= 0).sum())),
        ("Rows identical to another row except ID", "0", int(dup.sum())),
        ("… of which no bills and no payments in 6 months", "—", int((dup & inactive).sum())),
    ]
    return rows


def split(df, seed=SEED):
    """Stratified 60/20/20; returns a Series of 'dev' / 'validation' / 'test' aligned to df."""
    y = df[TARGET]
    dev, rest = train_test_split(df.index, test_size=0.4, stratify=y, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=y.loc[rest], random_state=seed)
    s = pd.Series("dev", index=df.index)
    s.loc[val], s.loc[test] = "validation", "test"
    return s


def summary(y, score):
    auc = float(roc_auc_score(y, score))
    fpr, tpr, _ = roc_curve(y, score)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": float(np.max(tpr - fpr))}


def boot_auc(y, score, n=1000, seed=SEED):
    """Percentile 95% CI for AUC. ponytail: plain bootstrap; DeLong comes with the model comparison."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    aucs = [roc_auc_score(y[i], score[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(aucs, [2.5, 97.5])


def rule_stats(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    return {"accuracy": float((pred == y).mean()),
            "precision": tp / pred.sum() if pred.sum() else float("nan"),
            "recall": tp / y.sum()}


def main(path):
    raw = Path(path)
    df = load(raw)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)

    sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    lines = ["# Data quality audit", "",
             f"Source: UCI #350, `{raw.name}`, SHA-256 `{sha}`. "
             f"{len(df):,} rows; default rate {df[TARGET].mean():.2%}. Counts only; nothing was changed.", "",
             "| Check | Expected | Rows affected |", "|---|---|---|"]
    lines += [f"| {c} | {e} | {n:,} |" for c, e, n in audit(df)]
    (ROOT / "reports/data_quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    s = split(df)
    pd.DataFrame({"ID": df["ID"], "split": s}).to_csv(ROOT / "data/splits.csv", index=False)
    test_ids = ",".join(map(str, sorted(df.loc[s == "test", "ID"])))
    (ROOT / "data/test_ids.sha256").write_text(hashlib.sha256(test_ids.encode()).hexdigest() + "\n")

    out = ["# Baselines (test set untouched)", "",
           "| Part | n | Default rate | Model | AUC (95% CI) | Gini | KS | Accuracy | Precision | Recall |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for part in ["dev", "validation"]:
        d = df[s == part]
        y = d[TARGET]
        flat = summary(y, np.zeros(len(d)))
        r0 = rule_stats(y, np.zeros(len(d), dtype=int))
        out.append(f"| {part} | {len(d):,} | {y.mean():.1%} | Always \"no default\" | {flat['AUC']:.3f} | "
                   f"{flat['Gini']:.3f} | {flat['KS']:.3f} | {r0['accuracy']:.3f} | — | {r0['recall']:.3f} |")
        one = summary(y, d["PAY_1"])
        lo, hi = boot_auc(y, d["PAY_1"])
        r1 = rule_stats(y, (d["PAY_1"] >= 1).astype(int))
        out.append(f"| {part} | {len(d):,} | {y.mean():.1%} | One rule: PAY_1 (score); late ≥ 1 month (rule) | "
                   f"{one['AUC']:.3f} ({lo:.3f}–{hi:.3f}) | {one['Gini']:.3f} | {one['KS']:.3f} | "
                   f"{r1['accuracy']:.3f} | {r1['precision']:.3f} | {r1['recall']:.3f} |")
    (ROOT / "reports/baselines.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(lines[4:] + [""] + out[2:]))


if __name__ == "__main__":
    main(sys.argv[1])
