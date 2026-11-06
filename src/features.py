"""Behavioural features built from the 6-month statement history (Apr-Sep 2005).

Month index 1 = September (most recent) ... 6 = April. A payment made in month k settles the
statement of month k+1, so payment ratios align PAY_AMT_k with BILL_AMT_{k+1}.
All divisions are guarded; no feature can be NaN or inf.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_validation import BILL, PAY_AMT, PAY_STATUS


def _safe_div(num: pd.Series, den: pd.Series, when_zero: float) -> pd.Series:
    den = den.astype(float)
    out = np.where(den > 0, num / den.where(den > 0, 1.0), when_zero)
    return pd.Series(out, index=num.index)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    status = out[PAY_STATUS]
    delay = status.clip(lower=0)  # months past due; -2/-1/0 all mean "not past due"

    # Delinquency
    for c in PAY_STATUS:
        out[f"delay_{c[-1]}"] = delay[c]
    out["months_delinquent"] = (status >= 1).sum(axis=1)
    out["max_delinquency"] = delay.max(axis=1)
    out["delinq_trend"] = delay[["PAY_0", "PAY_2", "PAY_3"]].mean(axis=1) - delay[["PAY_4", "PAY_5", "PAY_6"]].mean(axis=1)
    out["months_inactive"] = (status == -2).sum(axis=1)   # no balance / no use
    out["months_paid_full"] = (status == -1).sum(axis=1)  # transactor behaviour

    # Utilisation (LIMIT_BAL > 0 is enforced by validation; negative bills = credit balance -> 0)
    util = pd.DataFrame({i: out[f"BILL_AMT{i}"].clip(lower=0) / out["LIMIT_BAL"] for i in range(1, 7)})
    out["util_1"] = util[1]
    out["util_avg"] = util.mean(axis=1)
    out["util_max"] = util.max(axis=1)
    out["util_trend"] = util[[1, 2, 3]].mean(axis=1) - util[[4, 5, 6]].mean(axis=1)

    # Repayment ratio: share of the previous statement repaid, capped at 100%.
    # Nothing owed (bill <= 0) counts as fully repaid.
    ratios = pd.DataFrame({
        k: _safe_div(out[f"PAY_AMT{k}"], out[f"BILL_AMT{k + 1}"], when_zero=1.0).clip(0, 1)
        for k in range(1, 6)
    })
    out["pay_ratio_1"] = ratios[1]
    out["pay_ratio_avg"] = ratios.mean(axis=1)
    out["pay_ratio_min"] = ratios.min(axis=1)

    # Amount levels relative to the limit
    out["pay_amt_avg_to_limit"] = out[PAY_AMT].mean(axis=1) / out["LIMIT_BAL"]
    out["bill_trend_to_limit"] = (out["BILL_AMT1"] - out["BILL_AMT6"]) / out["LIMIT_BAL"]
    out["months_zero_payment"] = (out[PAY_AMT] == 0).sum(axis=1)

    eng = [c for c in out.columns if c not in df.columns]
    assert np.isfinite(out[eng].to_numpy(dtype=float)).all(), "non-finite engineered feature"
    return out


ENGINEERED = (
    [f"delay_{c[-1]}" for c in PAY_STATUS]
    + ["months_delinquent", "max_delinquency", "delinq_trend", "months_inactive", "months_paid_full",
       "util_1", "util_avg", "util_max", "util_trend", "pay_ratio_1", "pay_ratio_avg", "pay_ratio_min",
       "pay_amt_avg_to_limit", "bill_trend_to_limit", "months_zero_payment"]
)
