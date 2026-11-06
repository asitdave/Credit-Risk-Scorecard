"""Figures used in the notebooks and README. Each function returns the matplotlib Figure."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

COLORS = {"Scorecard": "#1f4e79", "XGBoost": "#c55a11", "Scorecard (raw)": "#1f4e79", "XGBoost (raw)": "#c55a11"}


def iv_bar(iv_table: pd.DataFrame, iv_min: float):
    t = iv_table.sort_values("iv")
    fig, ax = plt.subplots(figsize=(7, 9))
    colors = ["#bbbbbb" if not e else ("#1f4e79" if v >= iv_min else "#9dc3e6") for v, e in zip(t.iv, t.eligible)]
    ax.barh(t.feature, t.iv, color=colors)
    ax.axvline(iv_min, color="k", ls="--", lw=1, label=f"IV = {iv_min}")
    ax.set_xlabel("Information Value (train)")
    ax.set_title("Information Value per characteristic\n(grey = protected, excluded by policy)")
    ax.legend(loc="lower right")
    return fig


def woe_panels(binnings: dict, features: list[str], ncols: int = 3):
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.4 * nrows))
    for ax, f in zip(np.ravel(axes), features):
        t = binnings[f].table
        ax.bar(range(len(t)), t["woe"], color=np.where(t["woe"] >= 0, "#548235", "#c00000"))
        ax.set_xticks(range(len(t)))
        ax.set_xticklabels(t["bin"], rotation=35, ha="right", fontsize=7)
        ax2 = ax.twinx()
        ax2.plot(range(len(t)), t["bad_rate"], "ko-", ms=3)
        ax2.set_ylabel("bad rate", fontsize=8)
        ax.set_title(f"{f} (IV={binnings[f].iv:.3f})", fontsize=9)
        ax.set_ylabel("WoE", fontsize=8)
    for ax in np.ravel(axes)[len(features):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def roc_pr(y, preds: dict):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        from sklearn.metrics import roc_auc_score, average_precision_score
        a.plot(fpr, tpr, label=f"{name} AUC={roc_auc_score(y, p):.3f}", color=COLORS.get(name))
        pr, rc, _ = precision_recall_curve(y, p)
        b.plot(rc, pr, label=f"{name} AP={average_precision_score(y, p):.3f}", color=COLORS.get(name))
    a.plot([0, 1], [0, 1], "k:", lw=1)
    a.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)")
    b.axhline(np.mean(y), color="k", ls=":", lw=1, label=f"base rate {np.mean(y):.3f}")
    b.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test)")
    a.legend(); b.legend()
    return fig


def ks_plot(y, score, name: str):
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score)}).sort_values("s")
    cb = df["y"].cumsum() / df["y"].sum()
    cg = (1 - df["y"]).cumsum() / (1 - df["y"]).sum()
    i = int(np.argmax((cb - cg).to_numpy()))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["s"], cb, label="cum. bads", color="#c00000")
    ax.plot(df["s"], cg, label="cum. goods", color="#548235")
    ax.vlines(df["s"].iloc[i], cg.iloc[i], cb.iloc[i], color="k", ls="--",
              label=f"KS={cb.iloc[i] - cg.iloc[i]:.3f} at {df['s'].iloc[i]:.0f}")
    ax.set(xlabel="score", ylabel="cumulative share", title=f"KS - {name} (test)")
    ax.legend()
    return fig


def reliability(y, preds: dict, n_bins: int = 10, title="Reliability (test, PD deciles)"):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, p in preds.items():
        df = pd.DataFrame({"y": y, "p": p})
        df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
        g = df.groupby("bin").agg(y=("y", "mean"), p=("p", "mean"))
        ls = "--" if "raw" in name else "-"
        ax.plot(g["p"], g["y"], marker="o", ls=ls, label=name, color=COLORS.get(name))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    lim = max(0.85, ax.get_xlim()[1])
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="mean predicted PD", ylabel="observed default rate", title=title)
    ax.legend()
    return fig


def score_distribution(y, score, name: str, cutoff=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.asarray(y)
    bins = np.linspace(np.min(score), np.max(score), 40)
    ax.hist(np.asarray(score)[y == 0], bins=bins, alpha=0.6, density=True, label="good", color="#548235")
    ax.hist(np.asarray(score)[y == 1], bins=bins, alpha=0.6, density=True, label="bad (default)", color="#c00000")
    if cutoff is not None:
        ax.axvline(cutoff, color="k", ls="--", label=f"cut-off {cutoff:.0f}")
    ax.set(xlabel="score (higher = safer)", ylabel="density", title=f"Score distribution - {name} (test)")
    ax.legend()
    return fig


def band_bad_rates(tables: dict):
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.4
    for k, (name, t) in enumerate(tables.items()):
        ax.bar(t["band"] + (k - 0.5) * w, t["bad_rate"], width=w, label=name, color=COLORS.get(name))
    ax.set(xlabel="score decile (1 = riskiest)", ylabel="observed bad rate", title="Bad rate by score decile (test)")
    ax.set_xticks(range(1, 11))
    ax.legend()
    return fig


def profit_and_tradeoff(curves: dict, cutoffs: dict):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, pc in curves.items():
        a.plot(pc["approval_rate"], pc["profit_per_applicant"], label=name, color=COLORS.get(name))
        b.plot(pc["approval_rate"], pc["bad_rate_approved"], label=name, color=COLORS.get(name))
        c = cutoffs[name]
        a.scatter([c["val_approval_rate"]], [c["val_profit_per_applicant"]], color=COLORS.get(name), zorder=5)
    a.set(xlabel="approval rate", ylabel="profit per applicant (units)", title="Expected profit vs approval (validation)")
    b.set(xlabel="approval rate", ylabel="bad rate among approved", title="Approval vs bad-rate trade-off (validation)")
    a.legend(); b.legend()
    return fig


def psi_bars(tables: dict):
    fig, axes = plt.subplots(1, len(tables), figsize=(5.5 * len(tables), 3.8))
    for ax, (name, (val, t)) in zip(np.atleast_1d(axes), tables.items()):
        x = np.arange(len(t))
        ax.bar(x - 0.2, t["expected_share"], 0.4, label="train")
        ax.bar(x + 0.2, t["actual_share"], 0.4, label="test")
        ax.set(xlabel="train score decile", ylabel="share", title=f"{name}: PSI = {val:.4f}")
        ax.legend()
    fig.tight_layout()
    return fig
