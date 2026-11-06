"""Governance check: outcome disparity by a protected attribute that the model does NOT use."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def disparity_table(groups: pd.Series, y, pd_hat, approved) -> pd.DataFrame:
    df = pd.DataFrame({"g": groups.to_numpy(), "y": np.asarray(y), "p": np.asarray(pd_hat),
                       "a": np.asarray(approved).astype(int)})
    rows = []
    for g, d in df.groupby("g"):
        rows.append({"group": g, "n": len(d), "observed_default_rate": d["y"].mean(), "mean_pd": d["p"].mean(),
                     "approval_rate": d["a"].mean(), "bad_rate_approved": d.loc[d["a"] == 1, "y"].mean(),
                     "auc_within_group": roc_auc_score(d["y"], d["p"]),
                     # true-positive-style rate for goods: share of goods approved (equal opportunity)
                     "good_approval_rate": d.loc[d["y"] == 0, "a"].mean()})
    t = pd.DataFrame(rows)
    ref = t["approval_rate"].max()
    t["adverse_impact_ratio"] = t["approval_rate"] / ref
    return t
