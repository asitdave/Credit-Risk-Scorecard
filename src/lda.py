"""Less-discriminatory-alternative (LDA) search for the scorecard.

The baseline excludes AGE but still approves applicants aged <= 25 at ~0.70x the rate of 26-35 year olds,
mostly through LIMIT_BAL (median limit 50k for <= 25 vs 150k for 26-35) and the limit-relative features.
Each variant drops a set of candidate characteristics, is rebuilt end-to-end on train, gets its own
profit-maximising cut-off on validation, and is compared on test against the baseline: AUC (paired
bootstrap), profit, and the age-band adverse impact ratio (AIR), both at its own cut-off and at the
baseline's approval rate (which removes cut-off noise from the comparison).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BOOTSTRAP_N, SEED, TARGET
from src import evaluation as E
from src.fairness import disparity_table
from src.scorecard import CANDIDATES, WoEScorecard

LIMIT_INFO = ["LIMIT_BAL", "util_1", "util_avg", "util_max", "util_trend", "pay_amt_avg_to_limit", "bill_trend_to_limit"]
VARIANTS = {
    "baseline": [],
    "no_LIMIT_BAL": ["LIMIT_BAL"],
    "no_limit_info": LIMIT_INFO,
    "no_limit_info_no_edu": LIMIT_INFO + ["EDUCATION"],
}
AGE_BINS, AGE_LABELS = [0, 25, 35, 45, 55, 100], ["<=25", "26-35", "36-45", "46-55", "56+"]


def age_band(df: pd.DataFrame) -> pd.Series:
    return pd.cut(df["AGE"], AGE_BINS, labels=AGE_LABELS).astype(str)


def young_air(df: pd.DataFrame, approved: np.ndarray) -> float:
    """Approval rate of <= 25 relative to 26-35 (the highest-approval band in every variant here)."""
    a = np.asarray(approved)
    return float(a[(df["AGE"] <= 25).to_numpy()].mean() / a[df["AGE"].between(26, 35).to_numpy()].mean())


def _approve_top(score: np.ndarray, rate: float) -> np.ndarray:
    k = int(round(rate * len(score)))
    out = np.zeros(len(score), bool)
    out[np.argsort(-score, kind="stable")[:k]] = True
    return out


def compare_variants(train, valid, test, variants=VARIANTS, n_boot: int = BOOTSTRAP_N, seed: int = SEED):
    y = test[TARGET].to_numpy()
    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, len(test), len(test)) for _ in range(n_boot)]
    rows, models, tables = [], {}, {}
    base = None
    for name, drop in variants.items():
        sc = WoEScorecard(candidates={k: v for k, v in CANDIDATES.items() if k not in drop}).fit(
            train, train[TARGET], report_protected=False)
        cut = E.choose_cutoff(valid[TARGET], sc.score(valid))["cutoff"]
        s_te, p_te = sc.score(test), sc.predict_pd(test)
        appr = s_te >= cut
        at = E.apply_cutoff(y, s_te, cut)
        if base is None:
            base = {"p": p_te, "rate": at["approval_rate"]}
        appr_matched = _approve_top(s_te, base["rate"])
        diff = E.paired_bootstrap_auc_diff(y, base["p"], p_te, n=n_boot, seed=seed)
        airs = [young_air(test.iloc[i], appr[i]) for i in boots]
        rows.append({
            "variant": name, "dropped": drop, "n_features": len(sc.features), "features": sc.features,
            "test_auc": E.roc_auc_score(y, p_te), "test_gini": 2 * E.roc_auc_score(y, p_te) - 1,
            "auc_diff_vs_baseline": diff["auc_diff"], "auc_diff_ci95": diff["ci95"],
            "cutoff": cut, "test_approval_rate": at["approval_rate"], "test_bad_rate_approved": at["bad_rate_approved"],
            "test_profit_per_applicant": at["profit_per_applicant"],
            "valid_air_le25": young_air(valid, sc.score(valid) >= cut),
            "test_air_le25": young_air(test, appr), "test_air_le25_ci95": np.quantile(airs, [0.025, 0.975]).tolist(),
            "test_air_le25_at_baseline_approval_rate": young_air(test, appr_matched),
            "test_bad_rate_at_baseline_approval_rate": float(y[appr_matched].mean()),
        })
        models[name] = sc
        tables[name] = disparity_table(age_band(test), test[TARGET], p_te, appr)
    return pd.DataFrame(rows), models, tables
