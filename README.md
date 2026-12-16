# Credit risk scorecard + bank-style model validation

**Who it is for:** lenders and model-risk teams who must decide whether a credit model is safe to go live, and whether a black-box model earns its extra complexity.

Can a transparent WoE/IV logistic scorecard hold its own against a LightGBM challenger, and does it pass a validation of the kind a bank runs before a model goes live?

**Interactive dashboard:** [setosfk.github.io/projects/credit-risk-validation](https://setosfk.github.io/projects/credit-risk-validation/) · **Full report:** [`reports/validation_report.md`](reports/validation_report.md)

![Interactive dashboard: pick an approval rate and see what each model would do](docs/dashboard.png)

## Result (test set: 6,000 clients, 22.1% default rate, never used for fitting or tuning)

| Model | Test Gini (95% CI) | KS | Brier | Hosmer–Lemeshow p |
|---|---|---|---|---|
| One rule: latest repayment status | 0.423 (0.389–0.457) | 0.403 | – | – |
| WoE scorecard, 15 characteristics (champion) | 0.560 (0.529–0.589) | 0.426 | 0.1343 | 0.003 |
| LightGBM, monotone constraints (challenger) | 0.577 (0.546–0.605) | 0.443 | 0.1331 | 0.024 |

![Test Gini with 95% confidence intervals](docs/gini.png)

- **The challenger wins on paper, barely in practice.** DeLong p = 0.027 for the AUC gap, but at approval rates of 50–90% LightGBM rejects at most 1.9 pp more of the defaults, and at 80% approval it rejects 0.8 pp fewer.
- **The scorecard's weak point is calibration, not ranking.** Hosmer–Lemeshow rejects its PDs (p 0.003): too high for the safest clients (decile 2: 9.4% predicted, 6.2% observed), too low in deciles 5–6. Mapping scores to PDs through 10 score bands fitted on the validation set fixes it (p 0.771) without changing the ranking.
- **Stable where it should be, flagged where it should be.** Score PSI from development to test is 0.002; in a labelled stress segment (credit limit ≤ 50,000 NT$) PSI jumps to 0.96 and Gini falls to 0.471, so a 0.25 alarm would fire.
- **Sub-groups:** sex and age are not model inputs and are used only for this check. Clients aged 46+ have the lowest Gini (0.508) and PDs 2.7 pp below their observed default rate (z = −2.2, not significant after correcting for 5 groups): flagged for monitoring.
- **Sensitivity:** dropping the 35 duplicate pairs, the two engineered features or EDUCATION changes test Gini by at most 0.006.

Verdict: the scorecard is fit for ranking; its PDs need the score-band map before any PD use; LightGBM stays a benchmark. The five findings, with actions, are in the report.

## What did not work

- **A significant AUC gain that barely changes decisions.** LightGBM beats the scorecard on AUC (p = 0.027), yet at 50–90% approval the two reject almost the same share of defaults.
- **Two recalibrations.** Slope and intercept were already close to 1 and 0, so fitting them again left Hosmer–Lemeshow at p 0.004: the error is in the shape. Isotonic regression passed (p 0.320) but gave the safest validation block, where nobody defaulted, a PD of 0.01%. The score bands replaced both.
- **The second-strongest variable had to go.** PAY_2 has IV 0.54, but next to PAY_1 its coefficient turned negative (−0.05), and a scorecard cannot reward being late.
- **My first Hosmer–Lemeshow test was wrong.** It used groups − 2 degrees of freedom, which fits in-sample PDs. In a simulation with correctly calibrated PDs it rejected 12% of the time instead of 5%; it now uses as many degrees of freedom as groups, and `test_model.py` checks the rejection rate.
- **EDUCATION earns nothing.** Without it, test Gini moves from 0.5603 to 0.5601.

I built and validated both models myself. "Independent" here means the test IDs were hashed before any model was fitted and every check was listed in [`PLAN.md`](PLAN.md) beforehand, not that a separate team reviewed it.

## Data quality, before any model

Full table: [`reports/data_quality.md`](reports/data_quality.md). Every choice is in [`decisions.md`](decisions.md).

- **Undocumented codes:** EDUCATION 0/5/6 (345 rows), MARRIAGE 0 (54), and repayment status −2 or 0 in 17,496–21,493 rows per month (the documentation lists only −1 and 1–9).
- **The months are not coded the same way:** code 1 ("one month late") appears 3,688 times in the latest month but 28, 4, 2, 0 and 0 times in the five earlier months, so repayment status is binned per month.
- **Negative bills** in 1,930 rows (credit balances after overpayment, kept) and **35 duplicate pairs** (kept; removing them moves test Gini by 0.0008).

## Data

UCI *Default of Credit Card Clients*: Yeh, I.-C. (2009), [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H), CC BY 4.0. 30,000 credit-card clients in Taiwan, April–September 2005; target = default next month. The raw file is not in the repository: download it from the DOI page into `data/raw/`. Its SHA-256 is in the data quality report. Code: MIT ([`LICENSE`](LICENSE)).

## Run

```bash
pip install -r requirements.txt
python p1.py "data/raw/default of credit card clients.xls"     # audit, split, baselines
python model.py "data/raw/default of credit card clients.xls"  # models + validation -> results.json, reports/scorecard.csv
python report.py                                               # reports/validation_report.md
python -m pytest -q
```

The split is fixed (`data/splits.csv`, stratified 60/20/20, seed 2026) and `model.py` stops if the test IDs no longer match `data/test_ids.sha256`.

## Files

| File | What it holds |
|---|---|
| `p1.py` | Loading, data quality audit, split, baselines |
| `model.py` | WoE binning, scorecard, LightGBM, every validation statistic (DeLong, Hosmer–Lemeshow, PSI/CSI, sub-groups, cut-offs) |
| `report.py` | Writes the validation report from `results.json` |
| `results.json` | Every number in the report and the dashboard |
| `reports/scorecard.csv` | Points table: characteristic, bin, rows, default rate, WoE, points |
| `test_p1.py`, `test_model.py` | Split, metrics, monotone bins, points add up to the score, PSI, DeLong vs scikit-learn, Hosmer–Lemeshow size |
