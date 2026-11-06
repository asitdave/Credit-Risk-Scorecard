"""Challenger: XGBoost with economically motivated monotone constraints, tuned on the validation
split with early stopping. No class re-weighting: the output must be a calibrated PD, and
re-weighting would inflate it (and invert the meaning of the score) for no ranking gain."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler

from src.config import SEED
from src.data_validation import BILL, PAY_AMT, PAY_STATUS

# +1: PD may only rise with the feature; -1: only fall; 0: unconstrained.
MONOTONE = {
    **{f"delay_{c[-1]}": 1 for c in PAY_STATUS},
    "months_delinquent": 1, "max_delinquency": 1,
    "util_1": 1, "util_avg": 1, "util_max": 1,
    "LIMIT_BAL": -1, "pay_ratio_1": -1, "pay_ratio_avg": -1, "pay_ratio_min": -1,
    "pay_amt_avg_to_limit": -1,
}
UNCONSTRAINED = (
    [f"inactive_{c[-1]}" for c in PAY_STATUS] + [f"paid_full_{c[-1]}" for c in PAY_STATUS]
    + ["months_inactive", "months_paid_full", "delinq_trend", "util_trend", "bill_trend_to_limit",
       "months_zero_payment", "edu_graduate_school", "edu_university", "edu_high_school"]
    + BILL + PAY_AMT
)
GBM_FEATURES = list(MONOTONE) + UNCONSTRAINED

SEARCH_SPACE = {
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
    "min_child_weight": [1, 5, 10, 20, 50],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0],
    "reg_lambda": [0.5, 1, 2, 5, 10],
    "gamma": [0, 0.1, 0.5, 1],
}


def gbm_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Model matrix for the GBM. -2 ("no balance") and -1 ("paid in full") become flags so that the
    delay_k columns can carry a clean monotone constraint."""
    X = df.copy()
    for c in PAY_STATUS:
        X[f"inactive_{c[-1]}"] = (df[c] == -2).astype(int)
        X[f"paid_full_{c[-1]}"] = (df[c] == -1).astype(int)
    for e in ["graduate_school", "university", "high_school"]:
        X[f"edu_{e}"] = (df["EDUCATION"] == e).astype(int)
    return X[GBM_FEATURES].astype(float)


def _model(params: dict, n_estimators: int, early_stopping: int | None) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=n_estimators, objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", early_stopping_rounds=early_stopping, random_state=SEED, n_jobs=4,
        monotone_constraints=tuple(MONOTONE.get(f, 0) for f in GBM_FEATURES), **params)


def tune(X_tr, y_tr, X_va, y_va, n_iter: int = 40, seed: int = SEED):
    """Random search; each candidate early-stops on validation log-loss, candidates are ranked by
    validation AUC. Returns (best_model, best_params, trials)."""
    trials, best = [], None
    for i, params in enumerate(ParameterSampler(SEARCH_SPACE, n_iter=n_iter, random_state=seed)):
        m = _model(params, n_estimators=3000, early_stopping=100)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        p = m.predict_proba(X_va)[:, 1]
        rec = {**params, "trial": i, "best_iteration": int(m.best_iteration),
               "val_auc": roc_auc_score(y_va, p), "val_logloss": log_loss(y_va, p)}
        trials.append(rec)
        if best is None or rec["val_auc"] > best[1]["val_auc"]:
            best = (m, rec)
    trials = pd.DataFrame(trials).sort_values("val_auc", ascending=False, ignore_index=True)
    params = {k: best[1][k] for k in SEARCH_SPACE}
    return best[0], params, trials


def fixed_model(params: dict, n_estimators: int) -> xgb.XGBClassifier:
    """Same configuration with a fixed number of trees (for CV, where there is no validation set)."""
    return _model(params, n_estimators=n_estimators, early_stopping=None)


def check_monotonicity(model, X: pd.DataFrame, n_rows: int = 300, grid: int = 25, seed: int = SEED) -> dict:
    """Empirical check: sweep each constrained feature over its range for sampled rows and count
    any PD move in the forbidden direction."""
    rows = X.sample(n_rows, random_state=seed)
    out = {}
    for f, sgn in MONOTONE.items():
        vals = np.unique(np.quantile(X[f], np.linspace(0, 1, grid)))
        preds = []
        for v in vals:
            Z = rows.copy()
            Z[f] = v
            preds.append(model.predict_proba(Z)[:, 1])
        d = np.diff(np.vstack(preds), axis=0) * sgn
        out[f] = int((d < -1e-9).sum())
    return out
