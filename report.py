"""Writes reports/validation_report.md from results.json (run model.py first)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
r = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
t, cal, st, sens = r["test"], r["calibration"], r["stability"], r["sensitivity"]
d = {k: {m: v["Gini"] for m, v in x.items()} for k, x in r["discrimination"].items()}
cut = {m: {c["approval_rate"]: c for c in r["cutoffs"][m]} for m in ("scorecard", "lightgbm")}
band = [a for a in cut["scorecard"] if 0.5 <= a <= 0.9]
gap = {a: (cut["lightgbm"][a]["defaults_rejected"] - cut["scorecard"][a]["defaults_rejected"]) * 100 for a in band}
amax = max(gap, key=gap.get)
age = next(g for g in r["subgroups"] if g["group"] == "Age 46+")
sc_dec = cal["scorecard"]["deciles"]


def ci(m):
    lo, hi = t["gini_ci"][m]
    return f"{d['test'][m]:.3f} ({lo:.3f}–{hi:.3f})"


def p(x):
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


rows = lambda items: "\n".join("| " + " | ".join(map(str, i)) + " |" for i in items)

md = f"""# Validation report: credit-card default scorecard

Champion: WoE/IV logistic scorecard ({len(r['champion']['features'])} characteristics). Challenger: LightGBM with monotone constraints.
Hold-out test set: {t['n']:,} clients, {t['defaults']:,} defaults ({t['default_rate']:.1%}). Its IDs were hashed before any model was fitted, and every check below was listed in `PLAN.md` before modelling.
Both models were built and validated by the same person; "independent" here means a frozen hold-out and pre-listed checks, not a separate team.

## Verdict

- **Ranking: fit for use.** Test Gini {ci('scorecard')}, {d['test']['scorecard'] - d['test']['one_rule']:+.3f} over the one-rule baseline, and no drop from development ({d['dev']['scorecard']:.3f}) to test.
- **PDs: not fit for use as they are.** Hosmer–Lemeshow rejects on validation (p {p(cal['scorecard']['hl_p_validation'])}) and test (p {p(cal['scorecard']['hl_p'])}). Mapping scores to PDs through {len(r['pd_bands'])} score bands fitted on the validation set fixes it (p {p(cal['scorecard_bands']['hl_p'])}) without changing the ranking. Condition for PD use: apply that map.
- **Challenger: better, but not by enough to replace a transparent model.** Gini {ci('lightgbm')}, DeLong p = {t['delong']['p']:.3f}. At approval rates of 50–90% it rejects at most {gap[amax]:.1f} pp more of the defaults (at {amax:.0%} approval: about {gap[amax] / 100 * t['defaults']:.0f} of {t['defaults']:,}).

## Findings

| # | Severity | Finding | Action |
|---|---|---|---|
| F1 | Medium | Scorecard PDs are too high for the safest clients (decile 2: {sc_dec[1]['mean_p']:.1%} predicted, {sc_dec[1]['rate']:.1%} observed) and too low in deciles 5–6. Slope and intercept are fine ({cal['scorecard']['slope']:.2f}, {cal['scorecard']['intercept']:+.2f}), so a two-parameter recalibration does not help (HL p {p(cal['scorecard_recalibrated']['hl_p'])}); the error is in the shape. | Use the {len(r['pd_bands'])}-band PD map (HL p {p(cal['scorecard_bands']['hl_p'])}) before any PD use. |
| F2 | Low | Clients aged 46+ (n = {age['n']}): lowest Gini ({age['gini_scorecard']:.3f}) and PDs {abs(age['pd_gap_pp_scorecard']):.1f} pp below the observed default rate (z = {age['pd_gap_z_scorecard']:.1f}). Not significant after correcting for 5 groups (|z| > 2.58). | Track this segment's realised default rate each quarter. |
| F3 | Low | EDUCATION adds nothing (Gini {sens['baseline']:.4f} → {sens['without_education']:.4f} without it) and its undocumented codes 0/5/6 were binned with "graduate school". | Drop it at the next redevelopment. |
| F4 | Info | The challenger is significantly better on AUC, but the gain is small in decisions: at 80% approval it rejects {abs(gap[0.8]):.1f} pp *fewer* defaults than the scorecard. | Keep LightGBM as a benchmark, not as a replacement. |
| F5 | Info | Scores are stable from development to test (PSI {st['psi_score_test']:.3f}). In the stress segment (credit limit ≤ 50,000 NT$) PSI is {st['shift_scenario']['psi_score']:.2f} and Gini falls to {st['shift_scenario']['gini_scorecard']:.3f}. | Monitor PSI monthly: 0.10 warn, 0.25 act. |

## 1. Discrimination

| Model | Dev Gini | Validation Gini | Test Gini (95% CI) | Test KS |
|---|---|---|---|---|
{rows([(n, f"{d['dev'][m]:.3f}", f"{d['validation'][m]:.3f}", ci(m), f"{r['discrimination']['test'][m]['KS']:.3f}")
       for n, m in (("One rule: latest repayment status", "one_rule"), ("WoE scorecard (champion)", "scorecard"), ("LightGBM (challenger)", "lightgbm"))])}

CIs: 2,000 bootstrap resamples of the test set. DeLong test, LightGBM vs scorecard: AUC {t['delong']['auc_lightgbm']:.4f} vs {t['delong']['auc_scorecard']:.4f}, z = {t['delong']['z']:.2f}, p = {t['delong']['p']:.3f}. LightGBM loses {d['dev']['lightgbm'] - d['test']['lightgbm']:.3f} Gini from development to test; the scorecard loses none.

## 2. What the difference means for decisions

Approve the lowest-PD share of applicants, reject the rest.

| Approval rate | Bad rate among approved: scorecard | LightGBM | Defaults rejected: scorecard | LightGBM |
|---|---|---|---|---|
{rows([(f"{a:.0%}", f"{cut['scorecard'][a]['bad_rate_approved']:.1%}", f"{cut['lightgbm'][a]['bad_rate_approved']:.1%}",
        f"{cut['scorecard'][a]['defaults_rejected']:.1%}", f"{cut['lightgbm'][a]['defaults_rejected']:.1%}") for a in (0.5, 0.6, 0.7, 0.8, 0.9)])}

Loss view at 70% approval, **with assumed LGD 45% and EAD = latest bill**: expected loss {cut['scorecard'][0.7]['expected_loss_m']:.1f} M NT$ vs realised {cut['scorecard'][0.7]['realised_loss_m']:.1f} M (scorecard), {cut['lightgbm'][0.7]['expected_loss_m']:.1f} M vs {cut['lightgbm'][0.7]['realised_loss_m']:.1f} M (LightGBM). The data has neither LGD nor EAD, so these numbers do not enter the verdict.

## 3. Calibration (test set)

| PDs | Brier | HL χ² | HL p | Slope | Intercept |
|---|---|---|---|---|---|
{rows([(n, f"{cal[k]['brier']:.4f}", f"{cal[k]['hl_chi2']:.1f}", p(cal[k]['hl_p']), f"{cal[k]['slope']:.2f}", f"{cal[k]['intercept']:+.2f}")
       for n, k in (("Scorecard", "scorecard"), ("Scorecard, slope/intercept recalibration", "scorecard_recalibrated"),
                    ("Scorecard, isotonic regression (not adopted)", "scorecard_isotonic"),
                    ("Scorecard, {len(r['pd_bands'])}-band PD map (adopted)", "scorecard_bands"), ("LightGBM", "lightgbm"),
                    ("LightGBM, slope/intercept recalibration", "lightgbm_recalibrated"))])}

A constant PD at the development default rate scores Brier {cal['base_brier']:.4f}. Recalibrations were fitted on the validation set and judged on the test set. HL uses 10 groups and, because the PDs were not fitted on these rows, as many degrees of freedom as groups.

Scorecard by decile of predicted PD:

| Decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Predicted | {" | ".join(f"{x['mean_p']:.1%}" for x in sc_dec)} |
| Observed | {" | ".join(f"{x['rate']:.1%}" for x in sc_dec)} |

PD map adopted for the scorecard: the same monotone binning used for the characteristics, applied to the PD on the validation set (bands of at least 5% of rows; PD = the band's observed default rate).

| Score band | {" | ".join(f"≥ {b['score_min']:.0f}" if b['score_max'] is None else f"< {b['score_max']:.0f}" if b['score_min'] is None else f"{b['score_min']:.0f}–{b['score_max']:.0f}" for b in r['pd_bands'])} |
|---|{"---|" * len(r['pd_bands'])}
| PD | {" | ".join(f"{b['pd']:.1%}" for b in r['pd_bands'])} |
| Validation rows | {" | ".join(f"{b['n']:,}" for b in r['pd_bands'])} |

## 4. Stability

PSI of the score, development → validation {st['psi_score_validation']:.4f}, → test {st['psi_score_test']:.4f} (LightGBM {st['psi_lgbm_test']:.4f}). CSI of the five strongest characteristics on test: {", ".join(f"{k} {v:.4f}" for k, v in st['csi_test'].items())}.
The split is random, so stability here is expected; the real test is the stress segment.

**Stress segment (labelled scenario, not a time shift).** {st['shift_scenario']['name']}: n = {st['shift_scenario']['n']:,}, default rate {st['shift_scenario']['default_rate']:.1%}. PSI {st['shift_scenario']['psi_score']:.2f}. Gini: scorecard {st['shift_scenario']['gini_scorecard']:.3f}, LightGBM {st['shift_scenario']['gini_lightgbm']:.3f}. Mean PD: scorecard {st['shift_scenario']['mean_pd_scorecard']:.1%}, LightGBM {st['shift_scenario']['mean_pd_lightgbm']:.1%}. Ranking weakens inside the segment, but the average PD stays close to the observed rate.

## 5. Sub-groups (test set)

Sex and age are not model inputs; they are used only here.

| Group | n | Default rate | Gini: scorecard | LightGBM | PD − observed (pp): scorecard | LightGBM |
|---|---|---|---|---|---|---|
{rows([(g['group'], f"{g['n']:,}", f"{g['default_rate']:.1%}", f"{g['gini_scorecard']:.3f}", f"{g['gini_lightgbm']:.3f}",
        f"{g['pd_gap_pp_scorecard']:+.1f} (z {g['pd_gap_z_scorecard']:+.1f})", f"{g['pd_gap_pp_lightgbm']:+.1f} (z {g['pd_gap_z_lightgbm']:+.1f})") for g in r['subgroups']])}

## 6. Sensitivity (scorecard refitted, test Gini)

| Variant | Test Gini | Change |
|---|---|---|
{rows([(n, f"{sens[k]:.4f}", f"{sens[k] - sens['baseline']:+.4f}") for n, k in (("As built", "baseline"), ("Without the 35 duplicate pairs", "without_duplicate_rows"),
       ("Without engineered features (utilisation, payment ratio)", "without_engineered_features"), ("Without EDUCATION", "without_education"))])}

## 7. Model description

**Champion.** Monotone WoE bins (20 quantile start bins, merged until the default rate is monotone and each bin holds ≥ 5% of development rows); characteristics with IV < 0.02 dropped, then any with WoE correlation > 0.7 to a stronger one, then any with a wrong-sign coefficient. Points: 600 at 50:1 good:bad odds, +20 per doubling. Kept: {", ".join(r['champion']['features'])}. Dropped: {"; ".join(f"{k} ({v})" for k, v in r['champion']['dropped'].items())}. Full points table: [`scorecard.csv`](scorecard.csv).

**Challenger.** LightGBM on the same {len(r['lgbm_importance'])} candidate variables, monotone constraints on credit limit (down) and utilisation (up), 12-point grid tuned on the validation set with early stopping: {r['challenger']['num_leaves']} leaves, min. {r['challenger']['min_child_samples']} rows per leaf, {r['challenger']['trees']} trees.

## Limitations

- One snapshot (April–September 2005, Taiwan); no out-of-time sample, so stability is tested with a labelled stress segment instead.
- No LGD or EAD in the data; the loss view rests on assumptions and is reported for illustration only.
- The same person built and validated the models.
"""
(ROOT / "reports/validation_report.md").write_text(md, encoding="utf-8")
print(md)
