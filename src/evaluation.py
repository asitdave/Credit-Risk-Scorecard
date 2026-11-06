"""Discrimination, calibration, stability and business metrics for PD models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, roc_auc_score,
                             roc_curve)

from src.config import BOOTSTRAP_N, GAIN_GOOD, LOSS_BAD, SEED


def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error over PD deciles."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    g = df.groupby("bin").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] * (g["y"] - g["p"]).abs()).sum() / len(df))


def hosmer_lemeshow(y, p, n_bins: int = 10) -> dict:
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    g = df.groupby("bin").agg(obs=("y", "sum"), exp=("p", "sum"), n=("y", "size"))
    hl = (((g["obs"] - g["exp"]) ** 2) / (g["exp"] * (1 - g["exp"] / g["n"]))).sum()
    return {"statistic": float(hl), "p_value": float(1 - stats.chi2.cdf(hl, n_bins - 2))}


def core_metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks_stat(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p), "ece": ece(y, p),
            "mean_pd": float(np.mean(p)), "observed_default_rate": float(np.mean(y))}


def bootstrap_ci(y, p, n: int = BOOTSTRAP_N, seed: int = SEED, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CIs on the test set (resampling applicants with replacement)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    draws = {"auc": [], "gini": [], "ks": [], "pr_auc": [], "brier": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        auc = roc_auc_score(y[i], p[i])
        draws["auc"].append(auc)
        draws["gini"].append(2 * auc - 1)
        draws["ks"].append(ks_stat(y[i], p[i]))
        draws["pr_auc"].append(average_precision_score(y[i], p[i]))
        draws["brier"].append(brier_score_loss(y[i], p[i]))
    return {k: [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))] for k, v in draws.items()}


def paired_bootstrap_auc_diff(y, p_a, p_b, n: int = BOOTSTRAP_N, seed: int = SEED) -> dict:
    """AUC(b) - AUC(a) on the same resamples; CI excluding 0 => significant difference."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(roc_auc_score(y[i], p_b[i]) - roc_auc_score(y[i], p_a[i]))
    d = np.array(d)
    return {"auc_diff": float(roc_auc_score(y, p_b) - roc_auc_score(y, p_a)),
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "share_of_resamples_b_better": float((d > 0).mean())}


def score_bands(y, score, n_bands: int = 10) -> pd.DataFrame:
    """Decile table, band 1 = lowest score = riskiest. Cumulative capture = share of all bads
    sitting in this band or riskier ones."""
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score)})
    df["band"] = pd.qcut(df["s"].rank(method="first"), n_bands, labels=range(1, n_bands + 1)).astype(int)
    t = df.groupby("band").agg(count=("y", "size"), bads=("y", "sum"), score_min=("s", "min"),
                               score_max=("s", "max"))
    t["goods"] = t["count"] - t["bads"]
    t["bad_rate"] = t["bads"] / t["count"]
    t["cum_pop_share"] = t["count"].cumsum() / t["count"].sum()
    t["cum_bad_capture"] = t["bads"].cumsum() / t["bads"].sum()
    t["cum_good_share"] = t["goods"].cumsum() / t["goods"].sum()
    t["ks_at_band"] = t["cum_bad_capture"] - t["cum_good_share"]
    return t.reset_index()


def psi(expected, actual, n_bins: int = 10, edges=None) -> tuple[float, pd.DataFrame]:
    """Population Stability Index. Bins come from the expected (reference) distribution.
    < 0.10 stable, 0.10-0.25 monitor, > 0.25 significant shift."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if edges is None:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(edges, expected, side="right"), minlength=len(edges) + 1) / len(expected)
    a = np.bincount(np.searchsorted(edges, actual, side="right"), minlength=len(edges) + 1) / len(actual)
    e_, a_ = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    contrib = (a_ - e_) * np.log(a_ / e_)
    return float(contrib.sum()), pd.DataFrame({"expected_share": e, "actual_share": a, "psi_contrib": contrib})


def psi_categorical(expected_idx, actual_idx) -> float:
    """PSI over discrete bins (used as CSI over scorecard attributes)."""
    cats = np.union1d(np.unique(expected_idx), np.unique(actual_idx))
    e = np.array([(np.asarray(expected_idx) == c).mean() for c in cats]).clip(1e-6)
    a = np.array([(np.asarray(actual_idx) == c).mean() for c in cats]).clip(1e-6)
    return float(((a - e) * np.log(a / e)).sum())


class PlattCalibrator:
    """Logistic recalibration on logit(PD): 2 parameters, fitted on the validation split."""

    def fit(self, p, y):
        self.lr = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), y)
        return self

    def transform(self, p):
        return self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ cut-off economics
def profit_curve(y, score, gain=GAIN_GOOD, loss=LOSS_BAD) -> pd.DataFrame:
    """Approve everyone with score >= cutoff. Returns one row per candidate cut-off."""
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score)}).sort_values("s", ascending=False)
    goods = (1 - df["y"]).cumsum().to_numpy()
    bads = df["y"].cumsum().to_numpy()
    n = np.arange(1, len(df) + 1)
    out = pd.DataFrame({"cutoff": df["s"].to_numpy(), "approved": n, "approval_rate": n / len(df),
                        "bad_rate_approved": bads / n,
                        "profit_per_applicant": (gain * goods - loss * bads) / len(df)})
    return out.groupby("cutoff", as_index=False).last().sort_values("cutoff", ascending=False, ignore_index=True)


def choose_cutoff(y_val, score_val, gain=GAIN_GOOD, loss=LOSS_BAD) -> dict:
    pc = profit_curve(y_val, score_val, gain, loss)
    best = pc.loc[pc["profit_per_applicant"].idxmax()]
    return {"cutoff": float(best["cutoff"]), "val_approval_rate": float(best["approval_rate"]),
            "val_bad_rate_approved": float(best["bad_rate_approved"]),
            "val_profit_per_applicant": float(best["profit_per_applicant"]),
            "break_even_pd": gain / (gain + loss)}


def apply_cutoff(y, score, cutoff, gain=GAIN_GOOD, loss=LOSS_BAD) -> dict:
    y, score = np.asarray(y), np.asarray(score)
    appr = score >= cutoff
    goods, bads = ((1 - y) * appr).sum(), (y * appr).sum()
    return {"approval_rate": float(appr.mean()),
            "bad_rate_approved": float(y[appr].mean()) if appr.any() else float("nan"),
            "bad_rate_declined": float(y[~appr].mean()) if (~appr).any() else float("nan"),
            "bads_avoided_share": float(y[~appr].sum() / y.sum()),
            "goods_declined_share": float(((1 - y) * ~appr).sum() / (1 - y).sum()),
            "profit_per_applicant": float((gain * goods - loss * bads) / len(y)),
            "profit_approve_all": float((gain * (1 - y).sum() - loss * y.sum()) / len(y))}


def tradeoff_table(y, score, approval_rates=(0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)) -> pd.DataFrame:
    y, score = np.asarray(y), np.asarray(score)
    order = np.argsort(-score, kind="stable")
    rows = []
    for a in approval_rates:
        k = int(round(a * len(y)))
        sel = order[:k]
        rows.append({"approval_rate": a, "cutoff_score": float(score[order[k - 1]]),
                     "bad_rate_approved": float(y[sel].mean()),
                     "bads_captured_in_declines": float(1 - y[sel].sum() / y.sum())})
    return pd.DataFrame(rows)
