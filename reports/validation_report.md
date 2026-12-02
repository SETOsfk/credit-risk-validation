# Validation report: credit-card default scorecard

Champion: WoE/IV logistic scorecard (15 characteristics). Challenger: LightGBM with monotone constraints.
Hold-out test set: 6,000 clients, 1,327 defaults (22.1%). Its IDs were hashed before any model was fitted, and every check below was listed in `PLAN.md` before modelling.
Both models were built and validated by the same person; "independent" here means a frozen hold-out and pre-listed checks, not a separate team.

## Verdict

- **Ranking: fit for use.** Test Gini 0.560 (0.529–0.589), +0.137 over the one-rule baseline, and no drop from development (0.534) to test.
- **PDs: not fit for use as they are.** Hosmer–Lemeshow rejects on validation (p < 0.001) and test (p 0.003). Mapping scores to PDs through 10 score bands fitted on the validation set fixes it (p 0.771) without changing the ranking. Condition for PD use: apply that map.
- **Challenger: better, but not by enough to replace a transparent model.** Gini 0.577 (0.546–0.605), DeLong p = 0.027. At approval rates of 50–90% it rejects at most 1.9 pp more of the defaults (at 69% approval: about 25 of 1,327).

## Findings

| # | Severity | Finding | Action |
|---|---|---|---|
| F1 | Medium | Scorecard PDs are too high for the safest clients (decile 2: 9.4% predicted, 6.2% observed) and too low in deciles 5–6. Slope and intercept are fine (1.03, -0.02), so a two-parameter recalibration does not help (HL p 0.004); the error is in the shape. | Use the 10-band PD map (HL p 0.771) before any PD use. |
| F2 | Low | Clients aged 46+ (n = 896): lowest Gini (0.508) and PDs 2.7 pp below the observed default rate (z = -2.2). Not significant after correcting for 5 groups (|z| > 2.58). | Track this segment's realised default rate each quarter. |
| F3 | Low | EDUCATION adds nothing (Gini 0.5603 → 0.5601 without it) and its undocumented codes 0/5/6 were binned with "graduate school". | Drop it at the next redevelopment. |
| F4 | Info | The challenger is significantly better on AUC, but the gain is small in decisions: at 80% approval it rejects 0.8 pp *fewer* defaults than the scorecard. | Keep LightGBM as a benchmark, not as a replacement. |
| F5 | Info | Scores are stable from development to test (PSI 0.002). In the stress segment (credit limit ≤ 50,000 NT$) PSI is 0.96 and Gini falls to 0.471. | Monitor PSI monthly: 0.10 warn, 0.25 act. |

## 1. Discrimination

| Model | Dev Gini | Validation Gini | Test Gini (95% CI) | Test KS |
|---|---|---|---|---|
| One rule: latest repayment status | 0.361 | 0.390 | 0.423 (0.389–0.457) | 0.403 |
| WoE scorecard (champion) | 0.534 | 0.561 | 0.560 (0.529–0.589) | 0.426 |
| LightGBM (challenger) | 0.644 | 0.584 | 0.577 (0.546–0.605) | 0.443 |

CIs: 2,000 bootstrap resamples of the test set. DeLong test, LightGBM vs scorecard: AUC 0.7883 vs 0.7801, z = 2.22, p = 0.027. LightGBM loses 0.068 Gini from development to test; the scorecard loses none.

## 2. What the difference means for decisions

Approve the lowest-PD share of applicants, reject the rest.

| Approval rate | Bad rate among approved: scorecard | LightGBM | Defaults rejected: scorecard | LightGBM |
|---|---|---|---|---|
| 50% | 9.3% | 9.0% | 79.1% | 79.6% |
| 60% | 10.7% | 10.5% | 71.1% | 71.5% |
| 70% | 12.0% | 11.5% | 61.9% | 63.7% |
| 80% | 13.3% | 13.5% | 52.0% | 51.2% |
| 90% | 16.8% | 16.8% | 31.5% | 31.7% |

Loss view at 70% approval, **with assumed LGD 45% and EAD = latest bill**: expected loss 11.8 M NT$ vs realised 12.3 M (scorecard), 13.2 M vs 12.3 M (LightGBM). The data has neither LGD nor EAD, so these numbers do not enter the verdict.

## 3. Calibration (test set)

| PDs | Brier | HL χ² | HL p | Slope | Intercept |
|---|---|---|---|---|---|
| Scorecard | 0.1343 | 26.7 | 0.003 | 1.03 | -0.02 |
| Scorecard, slope/intercept recalibration | 0.1343 | 25.5 | 0.004 | 0.99 | -0.05 |
| Scorecard, isotonic regression (not adopted) | 0.1341 | 10.4 | 0.320 | 0.94 | -0.10 |
| Scorecard, {len(r['pd_bands'])}-band PD map (adopted) | 0.1342 | 4.1 | 0.771 | 0.98 | -0.06 |
| LightGBM | 0.1331 | 20.6 | 0.024 | 1.12 | +0.09 |
| LightGBM, slope/intercept recalibration | 0.1328 | 13.5 | 0.198 | 0.99 | -0.04 |

A constant PD at the development default rate scores Brier 0.1723. Recalibrations were fitted on the validation set and judged on the test set. HL uses 10 groups and, because the PDs were not fitted on these rows, as many degrees of freedom as groups.

Scorecard by decile of predicted PD:

| Decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Predicted | 7.1% | 9.4% | 10.8% | 12.4% | 14.0% | 15.8% | 18.6% | 25.0% | 43.1% | 71.5% |
| Observed | 4.7% | 6.2% | 10.0% | 9.7% | 15.8% | 17.7% | 20.2% | 22.0% | 45.3% | 69.7% |

PD map adopted for the scorecard: the same monotone binning used for the characteristics, applied to the PD on the validation set (bands of at least 5% of rows; PD = the band's observed default rate).

| Score band | ≥ 560 | 550–560 | 541–550 | 531–541 | 521–531 | 511–521 | 502–511 | 483–502 | 462–483 | < 462 |
|---|---|---|---|---|---|---|---|---|---|---|
| PD | 4.3% | 5.3% | 9.6% | 17.5% | 21.2% | 24.0% | 40.0% | 52.3% | 64.3% | 73.0% |
| Validation rows | 300 | 901 | 1,200 | 1,499 | 600 | 300 | 300 | 300 | 300 | 300 |

## 4. Stability

PSI of the score, development → validation 0.0022, → test 0.0021 (LightGBM 0.0022). CSI of the five strongest characteristics on test: PAY_1 0.0012, PAY_3 0.0001, PAY_4 0.0004, PAY_5 0.0011, PAY_6 0.0008.
The split is random, so stability here is expected; the real test is the stress segment.

**Stress segment (labelled scenario, not a time shift).** Test clients with a credit limit of 50,000 NT$ or less: n = 1,558, default rate 31.5%. PSI 0.96. Gini: scorecard 0.471, LightGBM 0.482. Mean PD: scorecard 32.7%, LightGBM 31.8%. Ranking weakens inside the segment, but the average PD stays close to the observed rate.

## 5. Sub-groups (test set)

Sex and age are not model inputs; they are used only here.

| Group | n | Default rate | Gini: scorecard | LightGBM | PD − observed (pp): scorecard | LightGBM |
|---|---|---|---|---|---|---|
| Men | 2,384 | 23.9% | 0.558 | 0.552 | +0.3 (z +0.3) | +0.0 (z +0.0) |
| Women | 3,616 | 21.0% | 0.559 | 0.591 | +0.9 (z +1.5) | +0.7 (z +1.2) |
| Age 21–30 | 2,221 | 22.2% | 0.578 | 0.592 | +1.4 (z +1.8) | +1.1 (z +1.3) |
| Age 31–45 | 2,883 | 20.7% | 0.562 | 0.582 | +1.1 (z +1.6) | +0.9 (z +1.3) |
| Age 46+ | 896 | 26.5% | 0.508 | 0.518 | -2.7 (z -2.2) | -2.6 (z -2.1) |

## 6. Sensitivity (scorecard refitted, test Gini)

| Variant | Test Gini | Change |
|---|---|---|
| As built | 0.5603 | +0.0000 |
| Without the 35 duplicate pairs | 0.5595 | -0.0008 |
| Without engineered features (utilisation, payment ratio) | 0.5543 | -0.0060 |
| Without EDUCATION | 0.5601 | -0.0002 |

## 7. Model description

**Champion.** Monotone WoE bins (20 quantile start bins, merged until the default rate is monotone and each bin holds ≥ 5% of development rows); characteristics with IV < 0.02 dropped, then any with WoE correlation > 0.7 to a stronger one, then any with a wrong-sign coefficient. Points: 600 at 50:1 good:bad odds, +20 per doubling. Kept: PAY_1, PAY_3, PAY_4, PAY_5, PAY_6, PAYR_1, LIMIT_BAL, PAY_AMT2, PAY_AMT1, PAY_AMT3, PAY_AMT4, PAY_AMT6, PAY_AMT5, UTIL_1, EDUCATION. Dropped: BILL_AMT1 (IV 0.009 < 0.02); BILL_AMT3 (IV 0.006 < 0.02); BILL_AMT2 (IV 0.006 < 0.02); BILL_AMT5 (IV 0.005 < 0.02); BILL_AMT4 (IV 0.004 < 0.02); BILL_AMT6 (IV 0.003 < 0.02); PAY_2 (coefficient -0.054 has the wrong sign). Full points table: [`scorecard.csv`](scorecard.csv).

**Challenger.** LightGBM on the same 22 candidate variables, monotone constraints on credit limit (down) and utilisation (up), 12-point grid tuned on the validation set with early stopping: 63 leaves, min. 200 rows per leaf, 86 trees.

## Limitations

- One snapshot (April–September 2005, Taiwan); no out-of-time sample, so stability is tested with a labelled stress segment instead.
- No LGD or EAD in the data; the loss view rests on assumptions and is reported for illustration only.
- The same person built and validated the models.
