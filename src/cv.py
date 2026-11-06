"""5-fold stratified CV on the training split only, to show the variance of each pipeline.
The scorecard is re-built end-to-end inside every fold (binning, IV/corr/VIF/sign selection, LR),
so the CV estimate carries no leakage from feature selection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import CV_FOLDS, SEED, TARGET
from src.evaluation import core_metrics
from src.models import fixed_model, gbm_frame
from src.scorecard import WoEScorecard


def _summ(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    return {"folds": rows, **{f"{m}_mean": float(df[m].mean()) for m in ["auc", "gini", "ks"]},
            **{f"{m}_std": float(df[m].std(ddof=1)) for m in ["auc", "gini", "ks"]}}


def cv_scorecard(train: pd.DataFrame, folds: int = CV_FOLDS, seed: int = SEED) -> dict:
    rows, selected = [], []
    for k, (i, j) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(train, train[TARGET])):
        tr, te = train.iloc[i], train.iloc[j]
        sc = WoEScorecard().fit(tr, tr[TARGET], report_protected=False)
        m = core_metrics(te[TARGET], sc.predict_pd(te))
        rows.append({"fold": k, "auc": m["auc"], "gini": m["gini"], "ks": m["ks"], "n_features": len(sc.features)})
        selected.append(sc.features)
    out = _summ(rows)
    out["feature_selection_frequency"] = pd.Series(np.concatenate(selected)).value_counts().to_dict()
    return out


def cv_gbm(train: pd.DataFrame, params: dict, n_estimators: int, folds: int = CV_FOLDS, seed: int = SEED) -> dict:
    X, y = gbm_frame(train), train[TARGET]
    rows = []
    for k, (i, j) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y)):
        m = fixed_model(params, n_estimators).fit(X.iloc[i], y.iloc[i])
        r = core_metrics(y.iloc[j], m.predict_proba(X.iloc[j])[:, 1])
        rows.append({"fold": k, "auc": r["auc"], "gini": r["gini"], "ks": r["ks"]})
    return _summ(rows)
