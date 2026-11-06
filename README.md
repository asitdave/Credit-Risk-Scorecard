# Credit-Risk PD Scorecard: champion–challenger on the Taiwan credit-card data

This project predicts whether an existing credit-card customer will default on next month's payment, in the form a bank or credit bureau model-validation team expects:

- data checks and a verified download;
- a WoE / Information Value logistic-regression **scorecard** with a points scale (the champion);
- a **monotone-constrained XGBoost** challenger;
- test-set evaluation with bootstrap confidence intervals, a profit-based cut-off, SHAP reason codes, and a fairness check;
- a [model governance note](docs/MODEL_GOVERNANCE.md).

All numbers below are copied from [`reports/metrics.json`](reports/metrics.json), which the notebooks write. Nothing is typed in by hand.

## Problem and target

- **Population.** 30,000 credit-card holders of a Taiwanese bank, observed over April–September 2005.
- **Target.** `default = 1` if the client defaulted on the payment due in **October 2005**. The overall default rate is 22.12% (6,636 clients).
- **No leakage from the history.** Every predictor comes from the six months *before* the outcome month.
- **Model type.** This is a **behavioural PD with a one-month outcome window**. The "approve / decline" cut-off should be read as an account-management action, such as keeping or extending the credit line. It is not a 12-month regulatory PD.

## Data

The dataset is Yeh & Lien (2009), *Default of Credit Card Clients*. Sources:
- [UCI id 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), licensed CC BY 4.0;
- OpenML id 42477, a mirror of the same data.

[`src/download_data.py`](src/download_data.py) downloads the data from OpenML, with UCI as a fallback. It then checks three things:
- 30,000 rows and the 25 expected columns;
- 6,636 defaults;
- a SHA-256 hash over a canonical CSV rendering. Both mirrors give the same hash: `f6c131c2…dcee2`.

The raw data is gitignored.

**Data quirks and the decisions taken** (details in notebook 01):

| Quirk | Decision |
|---|---|
| EDUCATION codes 0, 5, 6 are undocumented | grouped with 4 as `other` |
| MARRIAGE code 0 is undocumented | grouped with 3 as `other` |
| PAY_* codes −2 and 0 are undocumented | read as: −2 = no balance, −1 = paid in full, 0 = revolving (not late), k ≥ 1 = k months late |
| There is no `PAY_1` column | `PAY_0` = September, `PAY_6` = April |
| PAY code 1 almost vanishes in older months; 495 accounts show "late" with no activity | documented as an encoding limitation, not repaired |
| 35 rows duplicate another row's features (mostly dormant accounts) | kept |
| Negative bills (credit balances) | kept; floored at 0 when computing utilisation |

No rows are dropped and there are no nulls.

## Approach

| Step | What was done |
|---|---|
| Split | Stratified 60/20/20 split into train / validation / test: 18,000 / 6,000 / 6,000 rows, each with a 22.12% default rate. Seed 42. Everything is fitted on train. Validation is used only for GBM tuning, the calibration decision and the cut-off. Test is scored once. |
| Variance | 5-fold stratified CV on train. The **whole scorecard pipeline** (binning, selection, LR) is refitted inside each fold. |
| Out-of-time | Not possible, because the data has no per-row date. In production: develop on older snapshots and validate on the most recent months. |
| Features | Utilisation (bill / limit) and repayment ratio. The repayment ratio is the payment in month *k* divided by the bill of month *k+1*, clipped to [0, 1]; if nothing was owed, it is set to 1. Also: months delinquent, max delinquency, delinquency, utilisation and bill trends, months inactive / paid-in-full / zero-payment. All divisions are guarded. |
| Champion | Monotonic coarse classing (each bin ≥ 5% of train, at most 6 bins) → WoE → IV ≥ 0.02 → \|r\| ≤ 0.70 → VIF ≤ 5 → **all coefficients negative** → p < 0.05 → points. **12 characteristics.** |
| Points | 600 points = good:bad odds of 50:1, PDO = 20. Factor = 28.85, Offset = 487.12. Training scores range from 429 to 580. Points table: [`reports/scorecard_points.csv`](reports/scorecard_points.csv). |
| Challenger | XGBoost on 49 features with 16 monotone constraints. PD rises with delays and utilisation; it falls with limit and repayment ratios. Hyper-parameters: 40-candidate random search with early stopping on validation log-loss, ranked by validation AUC. The best has depth 6, learning rate 0.02, 503 trees, min_child_weight 50, subsample 0.6 and colsample 0.6. A sweep check confirms **0** monotonicity violations. |
| No class weights | The output is used as a PD. Re-weighting the classes would bias it. |
| Calibration | Rule fixed in advance: apply Platt scaling (fitted on validation) only if the validation Hosmer–Lemeshow p < 0.05. Neither model triggered it. Reliability plots before and after calibration are saved. |
| Fairness | SEX, MARRIAGE and AGE are excluded from both models. Outcome disparity is reported by sex and by age band. |

**Scorecard characteristics**, ordered by IV (train): PAY_0 (0.91), max_delinquency (0.78), PAY_3 (0.42), PAY_5 (0.33), months_zero_payment (0.27), LIMIT_BAL (0.20), PAY_AMT2 (0.15), PAY_AMT3 (0.13), util_avg (0.10), PAY_AMT5 (0.09), bill_trend_to_limit (0.08), pay_amt_avg_to_limit (0.05).

Every dropped candidate and the reason it was dropped is recorded in `metrics.json` → `scorecard_development.selection_log`.

## Results (test set, n = 6,000; 95% bootstrap CI over 1,000 resamples)

| Metric | Scorecard (champion) | XGBoost (challenger) |
|---|---|---|
| ROC-AUC | **0.760** [0.744, 0.775] | **0.780** [0.766, 0.794] |
| Gini | 0.519 [0.489, 0.550] | 0.560 [0.532, 0.588] |
| KS | 0.391 [0.371, 0.425] | 0.427 [0.402, 0.457] |
| PR-AUC (base rate 0.221) | 0.525 [0.495, 0.557] | 0.561 [0.533, 0.590] |
| Brier | 0.139 [0.133, 0.145] | 0.135 [0.129, 0.141] |
| ECE (PD deciles) | 0.017 | 0.016 |
| 5-fold CV AUC on train | 0.778 ± 0.005 | 0.787 ± 0.003 |
| Validation AUC | 0.768 | 0.788 |
| PSI of the score, train → test | 0.002 | 0.002 |
| **Cut-off** (chosen on validation) | 539 points (PD ≈ 14.2%) | 536 points (PD ≈ 15.6%) |
| Approval rate (test) | 57.3% | 53.0% |
| Bad rate among approved (test) | 10.9% (vs 22.1% if all approved) | 9.9% |
| Share of all defaults declined | 71.7% | 76.4% |
| Profit per applicant (approve-all = −0.327) | +0.198 | +0.217 |

- **Champion vs challenger.** XGBoost minus scorecard AUC is **+0.020**, paired-bootstrap 95% CI [0.013, 0.028]. XGBoost has the better AUC in 100% of the 1,000 resamples.
- **Same approval rate, fewer bads.** At a 70% approval rate, the bad rate among approved accounts is 12.6% for the scorecard and 11.7% for XGBoost.
- **Cut-off economics.** The cut-off uses unit economics: an approved good earns +1, an approved bad loses −5. That makes the break-even PD 16.7%.
- **Fairness by sex: no issue.** The adverse impact ratio (AIR) is 0.98 for the scorecard and 0.95 for XGBoost.
- **Fairness by age: flagged.** Applicants aged ≤ 25 have an AIR of 0.70 (scorecard) and 0.68 (XGBoost), even though age is excluded. Part of the gap is real risk (default rate 25.6% vs 19.7% for ages 26–35). But goods in this group are also approved less often, so there is a proxy effect, plausibly through LIMIT_BAL. It is escalated in the [governance note](docs/MODEL_GOVERNANCE.md).
- **Fix tested.** A scorecard without credit-limit information or EDUCATION brings the age ratio to 0.85 at no significant AUC cost (see the next section).
- **Recommendation.** Make that variant the champion. Run XGBoost in shadow mode until its uplift is confirmed out-of-time and it gets the same treatment.

## Fixing the age disparity: a scorecard without credit-limit information

The champion excludes AGE but still approves applicants aged ≤ 25 at 0.70× the rate of 26–35 year olds. The cause is the credit limit: it is set by the bank and grows with age (median limit 50k for ≤ 25 vs 150k for 26–35), and it also enters the scorecard through the ratios that divide by it. [Notebook 06](notebooks/06_less_discriminatory_alternative.ipynb) rebuilds the scorecard end-to-end with less limit information:

| Variant (each gets its own cut-off, chosen on validation) | Test AUC (Δ vs baseline, 95% CI) | AIR ≤ 25, validation | AIR ≤ 25, test (95% CI) | AIR / bad rate at the baseline's 57.3% approval rate | Profit per applicant at own cut-off |
|---|---|---|---|---|---|
| baseline (champion) | 0.760 | 0.70 | 0.70 [0.64, 0.77] | 0.70 / 10.9% | +0.198 |
| drop LIMIT_BAL (EDUCATION enters) | 0.762 (+0.002 [−0.001, +0.005]) | 0.80 | 0.78 [0.72, 0.84] | 0.74 / 11.0% | +0.197 |
| drop all limit information (EDUCATION enters) | 0.758 (−0.002 [−0.007, +0.003]) | 0.84 | 0.81 [0.75, 0.88] | 0.82 / 10.6% | +0.204 |
| **drop all limit information + EDUCATION** | **0.755 (−0.004 [−0.009, +0.001])** | **0.87** | **0.85 [0.79, 0.91]** | **0.82 / 10.9%** | +0.192 |

"All limit information" means LIMIT_BAL, util_1, util_avg, util_max, util_trend, pay_amt_avg_to_limit and bill_trend_to_limit.

- **Dropping LIMIT_BAL alone is not enough.** The limit still enters through the ratios.
- **The last variant is the candidate less-discriminatory alternative.**
  - It passes the four-fifths threshold on validation, on test, and at a matched approval rate.
  - Its AUC loss is not statistically significant (the CI includes 0).
  - At the same approval rate its bad rate is the same as the champion's (10.9%).
  - Its lower profit at its own cut-off comes from the cut-off landing on a flat stretch of the profit curve; at a matched approval rate the bad rate, and therefore the profit, is the same.
  - Sex disparity stays fine (AIR 0.985).
  - It has 10 characteristics, all delinquency and payment behaviour. Points table: [`reports/scorecard_points_no_limit_info_no_edu.csv`](reports/scorecard_points_no_limit_info_no_edu.csv).
- **Caveats.** Only 767 test applicants are aged ≤ 25, so the CIs are wide. The variant was chosen with validation as well as test evidence, but not out-of-time. The XGBoost challenger has not been given the same treatment yet.

The figures are in [`reports/figures/`](reports/figures):
- information value and WoE per characteristic;
- ROC and PR curves, KS;
- reliability before and after calibration;
- bad rate by decile, score distributions with the cut-off;
- profit and approval trade-off, PSI;
- age disparity vs AUC cost of the scorecard variants;
- SHAP beeswarm and a waterfall for a declined applicant.

The decile tables are in `reports/score_bands_*.csv`. Adverse-action reason codes for five declined test applicants, from both models, are in notebook 05 and in `metrics.json` → `explainability`.

## Repository layout

```
src/
  config.py           seed, paths, all thresholds and scaling constants
  download_data.py    download + row-count / default-count / SHA-256 verification
  data_validation.py  schema, nulls, duplicates, ranges, quirk tables, cleaning decisions
  features.py         behavioural ratios and trends (division-safe)
  data.py             load → validate → clean → features → stratified 60/20/20 split
  binning.py          monotonic coarse classing, WoE, IV
  scorecard.py        selection funnel, logistic regression, points, reason codes
  models.py           monotone XGBoost, tuning, monotonicity check
  cv.py               5-fold CV (full pipeline refit per fold)
  evaluation.py       AUC/Gini/KS/PR-AUC/Brier/ECE/HL, bootstrap CIs, deciles, PSI/CSI, Platt, profit cut-off
  explain.py          SHAP + adverse-action reason codes
  fairness.py         disparity table (approval rate, AIR, equal-opportunity view)
  lda.py              scorecard variants without limit information, compared on AUC / profit / age AIR
  plots.py, reporting.py
notebooks/            01 data → 02 scorecard → 03 XGBoost → 04 test evaluation → 05 explainability & fairness
                      → 06 less-discriminatory alternative
reports/              metrics.json, figures/, IV table, points table, decile tables
docs/MODEL_GOVERNANCE.md
```

## Reproduce

Requirements: Python 3.12. On macOS, XGBoost also needs the OpenMP runtime: either use the conda command below, or run `brew install libomp`.

```bash
conda create -y -p ./.env-credit -c conda-forge python=3.12 llvm-openmp
```

```bash
./.env-credit/bin/python -m pip install -r requirements.txt
```

```bash
PYTHON=./.env-credit/bin/python ./run_all.sh
```

`run_all.sh` downloads and verifies the data, then executes the six notebooks in place. On a laptop this takes a few minutes, mostly the 40-candidate XGBoost search and the bootstraps. The run is deterministic: two consecutive runs produced an identical `metrics.json`.

## Limitations

- **No out-of-time validation**, because the data has no per-row date. The random-split results are optimistic. The scorecard's test AUC (0.760) is also below its CV mean (0.778), which is plausible noise on a 6,000-row test set but is one more reason to require out-of-time evidence.
- **One bank, one 6-month window** (Taiwan, 2005, during its card-debt crisis), a **1-month outcome window**, and no bureau, application or macro data. The model cannot be transferred as it stands to a 12-month regulatory PD (IFRS 9 / IRB).
- **The label definition and the PAY_* encoding are undocumented.** The PAY code-1 drift suggests the encoding changed over time.
- **Assumed economics.** The profit figures depend on the assumed 1 : 5 gain-to-loss ratio.
- **Limited fairness checks.** They cover outcomes by sex and age only. The less-discriminatory-alternative search covers the scorecard only, along one proxy (the credit limit).
