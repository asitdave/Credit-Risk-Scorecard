# Model governance note: behavioural PD scorecard (champion) and XGBoost (challenger)

This is a model-documentation summary in the format a model-validation team would expect. All numbers come from
`reports/metrics.json`, produced by `run_all.sh` (seed 42).

## 1. Purpose and scope

| | |
|---|---|
| Model type | Probability of default (PD), behavioural / account-management |
| Population | 30,000 existing credit-card holders of a Taiwanese bank, statements April to September 2005 |
| Target | `default = 1` if the client defaulted on the payment due in October 2005 (1-month outcome window) |
| Intended use (illustrative) | rank accounts by risk to keep or extend the credit line versus restrict it; the same mechanics apply to origination |
| Not intended for | IFRS 9 ECL staging or Basel IRB capital (these need a 12-month or lifetime PD, through-the-cycle calibration and default-definition alignment such as 90 DPD / unlikeliness to pay); application decisions on new-to-bank customers |
| Champion | WoE logistic-regression scorecard: 12 characteristics, points scale 600 at 50:1, PDO 20 |
| Proposed replacement | The same scorecard method without credit-limit information or EDUCATION: 10 characteristics (section 6) |
| Challenger | XGBoost with 16 monotone constraints, 49 features |

## 2. Data and key assumptions

1. **Labels are taken as given.** The dataset's "default payment next month" flag is assumed to be correct and consistent. Its exact definition (days past due, materiality threshold) is not documented.
2. **Undocumented codes** are interpreted as follows (see notebook 01):
   - EDUCATION codes 0, 5 and 6 are grouped with 4 as `other`.
   - MARRIAGE code 0 is grouped with 3 as `other`.
   - PAY_* codes: −2 = no balance, −1 = paid in full, 0 = revolving and not late, k ≥ 1 = k months past due.
3. **Known data-quality limitations, not repaired:**
   - 495 accounts show "late" status with no bill and no payment.
   - PAY code 1 almost never appears outside the most recent month (3,688 times in PAY_0, but only 28 / 4 / 2 / 0 / 0 times in the older months). This suggests the encoding changed over time.
   - 35 rows duplicate another row's full feature vector (they are kept).
4. **Split.** Stratified random 60/20/20 split: 18,000 / 6,000 / 6,000 rows, each with a 22.12% default rate. The data has **no per-row date, so out-of-time validation is impossible here.** Random-split performance is therefore optimistic relative to OOT.
5. **Cut-off economics are assumptions, not bank data.** An approved good account earns +1, an approved bad account loses −5 (unit exposure), so the break-even PD is 16.7%.

## 3. Methodology summary

**Scorecard**
- Coarse classing: monotonic fine-to-coarse merging, each class ≥ 5% of train, at most 6 classes.
- Selection funnel: IV ≥ 0.02 → |r| ≤ 0.70 between WoE columns → VIF ≤ 5 → every coefficient negative (WoE = ln(%good/%bad)) → Wald p < 0.05.
- Maximum VIF in the final model: 2.89.

**Challenger**
- Random search over 40 hyper-parameter sets. Each set early-stops on validation log-loss; the winner is chosen on validation AUC.
- No class re-weighting.
- Monotonicity is checked empirically: 0 violations.

**Calibration**
- Pre-registered rule: apply Platt recalibration, fitted on validation, only if the validation Hosmer–Lemeshow test gives p < 0.05.
- Neither model triggered it (validation HL p = 0.136 for the scorecard, 0.574 for XGBoost).

## 4. Performance (test set, n = 6,000, bootstrap 95% CI)

| Metric | Scorecard | XGBoost |
|---|---|---|
| ROC-AUC | 0.760 [0.744, 0.775] | 0.780 [0.766, 0.794] |
| Gini | 0.519 [0.489, 0.550] | 0.560 [0.532, 0.588] |
| KS | 0.391 [0.371, 0.425] | 0.427 [0.402, 0.457] |
| PR-AUC (base rate 0.221) | 0.525 [0.495, 0.557] | 0.561 [0.533, 0.590] |
| Brier | 0.139 [0.133, 0.145] | 0.135 [0.129, 0.141] |
| ECE (deciles) | 0.017 | 0.016 |
| 5-fold CV AUC on train (mean ± sd) | 0.778 ± 0.005 | 0.787 ± 0.003 |
| PSI of the score, train → test | 0.002 | 0.002 |

- **AUC difference (XGBoost − scorecard):** +0.020, paired-bootstrap 95% CI [0.013, 0.028], so XGBoost is significantly better (its Gini is 0.041 higher).
- **Scorecard test AUC sits below its CV mean** (0.760 vs 0.778). This is within the range that resampling noise can produce on a 6,000-row test set. The validator should note it, and it is another reason to require OOT evidence before go-live.

## 5. Use: the cut-off

The cut-off is chosen on validation to maximise expected profit, then applied once to test:

| | Scorecard | XGBoost |
|---|---|---|
| Cut-off (points) | 539 (PD ≈ 14.2%) | 536 (PD ≈ 15.6%) |
| Test approval rate | 57.3% | 53.0% |
| Bad rate, approved accounts | 10.9% | 9.9% |
| Bad rate, declined accounts | 37.1% | 35.9% |
| Share of all defaults declined | 71.7% | 76.4% |
| Share of goods declined | 34.5% | 38.7% |
| Profit per applicant (approve-all = −0.327) | +0.198 | +0.217 |

Both cut-offs sit below the 16.7% break-even PD. Profit is maximised over observed outcomes, not predicted PDs, and the two differ slightly.

## 6. Fairness and protected attributes

- **Policy.** SEX, MARRIAGE and AGE are not model inputs.
  - SEX: gender-based differentiation in financial services is restricted in the EU (Directive 2004/113/EC), and its IV is only 0.008.
  - MARRIAGE: marital status is a protected ground in many regimes, and its IV is 0.003.
  - AGE: its IV (0.015) is below the selection threshold anyway. Using age in credit decisions needs strong justification under EU equal-treatment and consumer-credit rules, so it is excluded as a conservative choice.
- **Disparity by SEX at the cut-off: no issue found.**
  - Scorecard approval rate: female 57.7%, male 56.6% (adverse impact ratio, AIR, 0.98).
  - XGBoost approval rate: female 54.0%, male 51.3% (AIR 0.95).
  - Approval rates among goods are almost equal (scorecard 65.5% vs 65.4%), and within-group AUCs are similar.
- **Disparity by AGE: finding to escalate.**
  - Applicants aged ≤ 25 are approved at 42.4% (scorecard) and 38.7% (XGBoost), against 60.6% and 57.2% for ages 26–35. That is an AIR of **0.70 and 0.68**, below the four-fifths threshold.
  - Part of the gap is explained by risk: the observed default rate is 25.6% for ages ≤ 25 versus 19.7% for 26–35.
  - But **goods** aged ≤ 25 are also approved much less often (50% vs 68% for the scorecard). This points to proxy effects, most plausibly LIMIT_BAL, since young customers get low limits.
  - Excluding age as an input therefore does not remove age disparity.
- **Less-discriminatory alternative (notebook 06).** The scorecard was rebuilt without LIMIT_BAL, then also without the limit-relative features, then also without EDUCATION, which enters once the limit is removed.
  - Median credit limit is 50k for ages ≤ 25 versus 150k for ages 26–35, so the limit is a strong age proxy.
  - Dropping LIMIT_BAL alone raises the test AIR to only 0.78, because the limit still enters through utilisation and the payment/limit ratios.
  - Dropping **all limit information plus EDUCATION** gives an AIR of 0.87 on validation and **0.85 [0.79, 0.91] on test**. At the champion's 57.3% approval rate the AIR is 0.82, with the same 10.9% bad rate among approved accounts.
  - The AUC cost is −0.004 (paired-bootstrap CI [−0.009, +0.001]), not significant.
  - Sex AIR stays at 0.985.
  - **This variant is the documented less-discriminatory alternative.** It discriminates about as well and approves equally safe accounts at the same rate, so the business-necessity case for keeping LIMIT_BAL is weak.
  - Open items:
    - apply the same treatment to the XGBoost challenger, which still uses the limit;
    - confirm the result out-of-time, given only 767 test applicants aged ≤ 25.
- These are quick checks, not a full fairness assessment.

## 7. Explainability

- **Scorecard.** The score is a sum of attribute points (`reports/scorecard_points.csv`). The reason codes are the three characteristics where the applicant lost the most points compared with the best attribute of that characteristic.
- **XGBoost.** Exact TreeSHAP gives the contribution of each feature to the log-odds. The reason codes are the top-3 positive contributions, de-duplicated by reason text, so each applicant gets three distinct reasons.
  - Global drivers, in order: current delay, max delinquency, months delinquent, latest bill, limit, utilisation.
  - Monotone constraints guarantee, for example, that additional delinquency can never *improve* the score. This keeps reason codes coherent.
- **Decisions mostly agree.** On test, the two models agree on 85% of decisions (2,869 approved by both, 2,257 declined by both).
  - The 308 accounts only XGBoost approves default at 17.5%.
  - The 566 accounts only the scorecard approves default at 20.5%.

## 8. Limitations

- No out-of-time or out-of-population validation, and the data is one bank in one 6-month period (2005, Taiwan's card-debt crisis), so its relevance to today's portfolios is limited.
- The outcome window is 1 month, not the 12 months standard for PD.
- There is no bureau data, application data or macro variables.
- The economics behind the cut-off are assumed.
- The scorecard's PAY_* attributes keep −2 / −1 / 0 as separate categories, and their risk is not ordered. In PAY_0, for example, "paid in full" (−1, 16.5% bad rate) is riskier than "revolving" (0, 12.6%). This is faithful to the data but needs a business explanation for reviewers.
- The fairness assessment covers only SEX and AGE (MARRIAGE was not checked) and uses simple outcome metrics.

## 9. Monitoring plan

| What | Frequency | Threshold / action |
|---|---|---|
| Score PSI (reference = development sample vs. each month's population) | monthly | < 0.10 OK · 0.10–0.25 investigate · > 0.25 escalate |
| CSI per scorecard characteristic (per attribute) | monthly | > 0.10 investigate the driver |
| Gini on matured outcomes | quarterly (needs the outcome window to elapse) | absolute drop > 0.05 vs development, or below 0.45 → review |
| Calibration: predicted vs. observed default rate per score band; binomial test per band; HL | quarterly | systematic miss in ≥ 3 bands, or portfolio PD off by > 10% relative → recalibrate |
| Bad rate by score band (rank-ordering holds) | quarterly | any inversion between adjacent deciles → review |
| Approval rate, overrides, cut-off profit | monthly | override rate > 5% or approval drift > 5 pp → review |
| Disparity (AIR by age band and sex) | quarterly | AIR < 0.80 → model-risk committee |
| Data quality (nulls, new codes, the PAY code-1 frequency) | every run | new / unseen codes → stop and investigate |

**Retraining / redevelopment triggers**
- Score PSI above 0.25 for two consecutive months.
- Gini falling below its tolerance band.
- Calibration failure that a recalibration cannot fix.
- A material product or policy change (limit-assignment policy, collections process).
- A change in the default definition.
- Otherwise, a scheduled annual review.

**Recalibration** (intercept/slope only) is the first remedy for calibration drift with stable ranking. A full rebuild follows when ranking itself degrades.

## 10. Regulatory context (EU)

- **EBA Guidelines on loan origination and monitoring (EBA/GL/2020/06).**
  - Automated creditworthiness models must be explainable, documented, validated and monitored, with human oversight, and their data must be fit for purpose.
  - The scorecard's additive points, the reason codes, this document and the monitoring plan address that.
- **GDPR Article 22 and Articles 13–15.** Individuals have the right not to be subject to a solely automated decision with legal or similarly significant effects. Where such decisions are allowed, they are entitled to meaningful information about the logic involved, and to human intervention and contestation.
  - The CJEU's *SCHUFA* judgment (C-634/21, Dec 2023) held that a credit score can itself be such a decision when it plays a determining role.
  - Hence the per-applicant reason codes and a human-review path for declines.
- **EU AI Act (Regulation 2024/1689), Annex III §5(b).** AI systems used to evaluate creditworthiness or establish credit scores of natural persons are **high-risk**. Fraud detection is excluded from this classification. High-risk status requires:
  - risk management;
  - data governance, including bias examination;
  - technical documentation and logging;
  - transparency;
  - human oversight;
  - accuracy, robustness and cybersecurity;
  - post-market monitoring.

  The XGBoost challenger falls squarely under this. Whether a classical logistic scorecard counts as an "AI system" is debatable, but treating it as in scope is the safe position.
- **Consumer Credit Directive (EU) 2023/2225.** It requires a thorough creditworthiness assessment and gives consumers the right to an explanation and human review of automated assessments. It also limits the data categories that may be used, excluding special-category data.
- **Prudential models (CRR / EBA IRB guidelines).** These would add requirements this model does not meet: a long-run-average PD, the 90-days-past-due default definition, a minimum 5-year data history, and margin of conservatism. This model is not an IRB model.

## 11. Champion / challenger recommendation

The challenger is better on every test metric: +0.041 Gini, with a confidence interval that excludes zero, lower Brier, and +0.019 profit per applicant (about +10% relative to the scorecard's +0.198). It has no worse disparity by sex, and slightly worse disparity by age.

**Recommendation**
- **Replace the champion with the less-discriminatory scorecard** (no credit-limit information, no EDUCATION; section 6).
  - Its loss in discrimination is not statistically significant (AUC −0.004).
  - It approves equally safe accounts at the same approval rate.
  - It clears the four-fifths test for age.
  - It is transparent and easy to defend under GDPR Art. 22 and the AI Act.
- Run XGBoost in **shadow mode**, scoring live traffic, to collect out-of-time evidence of the uplift.
- Promote XGBoost only if:
  - the uplift persists out-of-time;
  - a limit-free XGBoost variant also passes the age-disparity check;
  - the SHAP reason codes pass a review of whether customers can understand them.
