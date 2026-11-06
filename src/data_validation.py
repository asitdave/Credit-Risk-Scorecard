"""Schema / integrity checks, documented data quirks, and the cleaning decisions taken."""
from __future__ import annotations

import pandas as pd

from src.config import ID_COL, TARGET

PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]  # Sep -> Apr 2005 (no PAY_1)
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]                       # Sep -> Apr 2005
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]                      # paid in Sep -> Apr 2005

# Allowed ranges per the data dictionary + what is actually observed.
RANGES = {
    "LIMIT_BAL": (1, None), "AGE": (18, 100), "SEX": (1, 2), "EDUCATION": (0, 6),
    "MARRIAGE": (0, 3), TARGET: (0, 1), **{c: (-2, 9) for c in PAY_STATUS},
    **{c: (0, None) for c in PAY_AMT},
}

# Decisions on undocumented codes (see README "Data quirks").
EDUCATION_MAP = {1: "graduate_school", 2: "university", 3: "high_school",
                 0: "other", 4: "other", 5: "other", 6: "other"}
MARRIAGE_MAP = {1: "married", 2: "single", 3: "other", 0: "other"}


def validate(df: pd.DataFrame) -> dict:
    """Return a dict of checks; raises AssertionError on anything that would invalidate modelling."""
    report: dict = {"n_rows": len(df), "n_cols": df.shape[1]}
    non_int = [c for c in df.columns if not pd.api.types.is_integer_dtype(df[c])]
    report["non_integer_columns"] = non_int
    report["null_cells"] = int(df.isna().sum().sum())
    report["duplicate_ids"] = int(df[ID_COL].duplicated().sum())
    feats = df.drop(columns=[ID_COL])
    report["duplicate_rows_excl_id"] = int(feats.duplicated().sum())
    report["conflicting_label_duplicates"] = int(
        feats.groupby(list(feats.columns.drop(TARGET)))[TARGET].nunique().gt(1).sum())
    out_of_range = {}
    for col, (lo, hi) in RANGES.items():
        bad = ((df[col] < lo) if lo is not None else False) | ((df[col] > hi) if hi is not None else False)
        if int(bad.sum()):
            out_of_range[col] = int(bad.sum())
    report["out_of_range"] = out_of_range
    report["negative_bill_amounts"] = {c: int((df[c] < 0).sum()) for c in BILL}
    report["target_rate"] = round(float(df[TARGET].mean()), 4)

    assert not non_int and report["null_cells"] == 0, "schema: expected integer columns, no nulls"
    assert report["duplicate_ids"] == 0, "duplicate customer IDs"
    assert not out_of_range, f"out-of-range values: {out_of_range}"
    return report


def quirk_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Count and observed default rate per raw code."""
    t = df.groupby(col)[TARGET].agg(count="size", default_rate="mean")
    t["share"] = t["count"] / len(df)
    return t.round(4)


def pay_status_inconsistencies(df: pd.DataFrame) -> dict:
    """Two known oddities in the PAY_* fields, quantified."""
    zero_bills = (df[BILL] == 0).all(axis=1) & (df[PAY_AMT] == 0).all(axis=1)
    return {
        # status says "1+ month late" yet there was never a bill nor a payment
        "late_status_but_no_activity": int((zero_bills & (df[PAY_STATUS].max(axis=1) >= 1)).sum()),
        # code 1 ("1 month late") is almost absent outside the latest month: encoding drift
        "code_1_count_by_month": {c: int((df[c] == 1).sum()) for c in PAY_STATUS},
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented cleaning decisions. Rows are never dropped."""
    out = df.copy()
    out["EDUCATION"] = out["EDUCATION"].map(EDUCATION_MAP)
    out["MARRIAGE"] = out["MARRIAGE"].map(MARRIAGE_MAP)
    assert out[["EDUCATION", "MARRIAGE"]].notna().all().all()
    return out
