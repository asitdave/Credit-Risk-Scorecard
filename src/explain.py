"""SHAP explanations and adverse-action reason codes for the GBM challenger."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

REASON_TEXT = {
    "delay": "Recent payment(s) past due",
    "months_delinquent": "Number of months with a late payment",
    "max_delinquency": "Severity of past delinquency",
    "inactive": "Account inactivity / no balance pattern",
    "paid_full": "Repayment pattern (full vs. revolving)",
    "months_inactive": "Account inactivity / no balance pattern",
    "months_paid_full": "Repayment pattern (full vs. revolving)",
    "util": "High utilisation of the credit limit",
    "LIMIT_BAL": "Size of the credit line",
    "pay_ratio": "Low share of statement balance repaid",
    "pay_amt_avg_to_limit": "Low repayment amounts relative to the limit",
    "PAY_AMT": "Low recent payment amounts",
    "BILL_AMT": "Statement balance level",
    "bill_trend_to_limit": "Change in balance over 6 months",
    "delinq_trend": "Worsening delinquency trend",
    "months_zero_payment": "Months with no payment made",
    "edu": "Education category",
}


def reason_text(feature: str) -> str:
    for key, text in REASON_TEXT.items():
        if feature.startswith(key):
            return text
    return feature


def shap_values(model, X: pd.DataFrame) -> shap.Explanation:
    """Exact TreeSHAP in log-odds space (contributions sum to the model margin)."""
    return shap.TreeExplainer(model)(X)


def gbm_reason_codes(expl: shap.Explanation, X: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Top-n features pushing the PD *up* (positive SHAP), deduplicated by reason text so the
    applicant gets three distinct reasons."""
    rows = []
    for i in range(len(X)):
        contrib = pd.Series(expl.values[i], index=X.columns).sort_values(ascending=False)
        seen, reasons = set(), []
        for f, v in contrib.items():
            if v <= 0 or len(reasons) == n:
                break
            t = reason_text(f)
            if t in seen:
                continue
            seen.add(t)
            reasons.append(f"{t} [{f}={X.iloc[i][f]:.3g}, +{v:.2f} log-odds]")
        rows.append({f"reason_{j + 1}": r for j, r in enumerate(reasons)})
    return pd.DataFrame(rows, index=X.index)
