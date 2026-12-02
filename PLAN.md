# P1 — Credit risk scorecard + independent model validation

Started 2026-11-30. Gap it closes (see `17_ik_gozunden.md` §4–5): banking/finance/insurance is 28% of the Turkish data postings measured on 2026-11-30, banks hire for model risk & validation, and the portfolio has no banking project.

## Question

Can a transparent WoE/IV logistic scorecard match a LightGBM challenger on discrimination — and which one survives an independent validation (calibration, stability, sub-groups)?

## Data

UCI *Default of Credit Card Clients* — Yeh, I. (2009), https://doi.org/10.24432/C55S3H · **CC BY 4.0** (checked 2026-11-30).
30,000 clients, 23 features, monthly repayment status / bill / payment history for Apr–Sep 2005; target = default next month.

Known limits, stated up front: no calendar date, so no true out-of-time test. Stability is measured dev vs. hold-out plus an explicit, labeled shift scenario. Real time drift (e.g. HMDA, public domain) is phase 2 only if the report needs it.

## Design

1. **Data quality first:** undocumented category codes, negative bills, impossible values — counts in a table before any model.
2. **Split:** stratified 60/20/20 dev / validation / test, fixed seed; test frozen until the end.
3. **Baselines:** always-"no default"; one-rule on latest repayment status.
4. **Champion:** monotonic WoE binning + logistic scorecard (points to double the odds).
5. **Challenger:** LightGBM with monotone constraints, tuned on validation only.
6. **Validation report (bank-style):** Gini / KS / AUC with bootstrap CIs and DeLong test · calibration curve, Brier, Hosmer–Lemeshow · PSI on score, CSI on top features · sub-groups (sex, age bands) · sensitivity · limitations · verdict.
7. **Business view:** cut-off → approval rate → bad rate; expected-loss table with LGD/EAD clearly marked as assumptions.

## Deliverables

- Repo `credit-risk-validation` (English README, results table on the first screen, negative results under their own heading)
- `validation_report.md` + an interactive dashboard that walks through the whole analysis, embedded in the portfolio (rule 26)
- `BILMEN_GEREKENLER.md` (Turkish, 5 interview questions)
- Portfolio card · 2 LinkedIn drafts (D1 technical lesson + C sector note)
- CV line **only after measurement**
- Optional: FastAPI scoring endpoint + Docker, only if Docker is verified on Sertan's Mac

## Tests (pytest, minimal)

WoE bins monotonic · PSI = 0 for identical distributions and > 0 for a known shift · scorecard points reproduce logistic odds.

## Timeline

- W49: setup, data quality audit, baselines
- W50: champion + challenger, validation metrics
- W51: report, README, portfolio card, LinkedIn drafts

Decisions go to `decisions.md`, one line each: date · decision · rejected alternative · why.
