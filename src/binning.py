"""Coarse classing and Weight of Evidence, written out explicitly so every step is auditable.

WoE_i = ln( (%goods in bin i) / (%bads in bin i) )   -> higher WoE = lower risk
IV    = sum_i (%goods_i - %bads_i) * WoE_i

Numeric characteristics: ~20 quantile fine classes -> merge classes smaller than MIN_BIN_FRAC
-> merge adjacent violators until the bad rate is monotonic (both directions tried, the one with
the higher IV is kept) -> merge the most similar neighbours down to MAX_BINS.
Categorical characteristics: one class per code (ordered by code for ordinal fields such as PAY_*,
by bad rate for nominal ones), then the same small-class and MAX_BINS merging, without forcing
monotonicity. Unseen categories get WoE 0 (neutral) at scoring time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import MAX_BINS, MIN_BIN_FRAC

SMOOTH = 0.5  # additive smoothing on counts so an empty-ish class never yields +-inf WoE


@dataclass
class Binning:
    feature: str
    kind: str                                   # "numeric" | "categorical"
    edges: list[float] = field(default_factory=list)   # numeric: inner cut points, bins are right-closed
    groups: list[list] = field(default_factory=list)   # categorical: categories per bin
    woe_values: list[float] = field(default_factory=list)
    table: pd.DataFrame | None = None
    iv: float = 0.0
    trend: str = ""                             # numeric only: "increasing"/"decreasing" bad rate

    def bin_index(self, x: pd.Series) -> np.ndarray:
        if self.kind == "numeric":
            return np.searchsorted(np.asarray(self.edges), x.to_numpy(dtype=float), side="left")
        lookup = {c: i for i, g in enumerate(self.groups) for c in g}
        return x.map(lookup).fillna(-1).astype(int).to_numpy()

    def woe(self, x: pd.Series) -> np.ndarray:
        idx = self.bin_index(x)
        w = np.asarray(self.woe_values + [0.0])  # index -1 -> neutral WoE for unseen categories
        return w[idx]

    def labels(self) -> list[str]:
        if self.kind == "categorical":
            return [", ".join(map(str, g)) for g in self.groups]
        e = [-np.inf] + list(self.edges) + [np.inf]
        return [f"({_fmt(e[i])}, {_fmt(e[i + 1])}]" for i in range(len(e) - 1)]


def _fmt(v: float) -> str:
    if np.isinf(v):
        return "-inf" if v < 0 else "inf"
    return f"{v:.4g}"


def _stats(n: np.ndarray, b: np.ndarray, total_good: int, total_bad: int):
    g = n - b
    pg = (g + SMOOTH) / (total_good + SMOOTH)
    pb = (b + SMOOTH) / (total_bad + SMOOTH)
    woe = np.log(pg / pb)
    return woe, (pg - pb) * woe


def _merge(n: list, b: list, keys: list, i: int) -> None:
    """Merge bin i with bin i+1 in place. keys[i] is the boundary / group list."""
    n[i] += n.pop(i + 1)
    b[i] += b.pop(i + 1)
    keys[i] = keys[i] + keys.pop(i + 1)


def _coarse_class(n, b, keys, min_n, monotone: str | None, max_bins: int):
    n, b, keys = list(n), list(b), [list(k) for k in keys]
    rate = lambda j: b[j] / n[j] if n[j] else 0.0
    # 1) minimum class size: fold the smallest class into its most similar neighbour
    while len(n) > 1 and min(n) < min_n:
        i = int(np.argmin(n))
        if i == 0:
            j = 0
        elif i == len(n) - 1:
            j = i - 1
        else:
            j = i - 1 if abs(rate(i) - rate(i - 1)) <= abs(rate(i) - rate(i + 1)) else i
        _merge(n, b, keys, j)
    # 2) monotonic bad rate
    if monotone:
        sign = 1 if monotone == "increasing" else -1
        while True:
            viol = [i for i in range(len(n) - 1) if sign * (rate(i + 1) - rate(i)) < 0]
            if not viol:
                break
            i = min(viol, key=lambda k: abs(rate(k + 1) - rate(k)))
            _merge(n, b, keys, i)
    # 3) at most max_bins: merge the adjacent pair with the closest bad rates
    while len(n) > max_bins:
        i = min(range(len(n) - 1), key=lambda k: abs(rate(k + 1) - rate(k)))
        _merge(n, b, keys, i)
    return np.array(n), np.array(b), keys


def _finish(binning: Binning, n, b, total_good, total_bad) -> Binning:
    woe, iv_c = _stats(n, b, total_good, total_bad)
    binning.woe_values = woe.tolist()
    binning.iv = float(iv_c.sum())
    binning.table = pd.DataFrame({
        "bin": binning.labels(), "count": n, "share": n / n.sum(), "goods": n - b, "bads": b,
        "bad_rate": b / n, "woe": woe, "iv_contrib": iv_c,
    })
    return binning


def fit_numeric(x: pd.Series, y: pd.Series, n_fine: int = 20, min_frac: float = MIN_BIN_FRAC,
                max_bins: int = MAX_BINS) -> Binning:
    x = x.astype(float).to_numpy()
    y = y.to_numpy()
    uniq = np.unique(x)
    if len(uniq) <= n_fine:
        cuts = (uniq[:-1] + uniq[1:]) / 2
    else:
        cuts = np.unique(np.quantile(x, np.linspace(0, 1, n_fine + 1)[1:-1], method="higher"))
        cuts = cuts[cuts < uniq.max()]
    idx = np.searchsorted(cuts, x, side="left")
    n0 = np.bincount(idx, minlength=len(cuts) + 1)
    b0 = np.bincount(idx, weights=y, minlength=len(cuts) + 1)
    keep = n0 > 0
    # each fine class is keyed by its right boundary (last one = +inf)
    rights = list(cuts) + [np.inf]
    n0, b0 = n0[keep], b0[keep]
    rights = [r for r, k in zip(rights, keep) if k]
    tg, tb = int(len(y) - y.sum()), int(y.sum())
    best = None
    for trend in ("increasing", "decreasing"):
        n, b, keys = _coarse_class(n0, b0, [[r] for r in rights], min_frac * len(x), trend, max_bins)
        cand = Binning("", "numeric", edges=[k[-1] for k in keys[:-1]], trend=trend)
        cand = _finish(cand, n, b, tg, tb)
        if best is None or cand.iv > best.iv:
            best = cand
    return best




def fit_categorical(x: pd.Series, y: pd.Series, order: str = "value", min_frac: float = MIN_BIN_FRAC,
                    max_bins: int = MAX_BINS) -> Binning:
    agg = pd.DataFrame({"x": x, "y": y}).groupby("x")["y"].agg(["size", "sum"])
    if order == "badrate":
        agg = agg.assign(r=agg["sum"] / agg["size"]).sort_values("r")
    n, b, keys = _coarse_class(agg["size"].to_numpy(), agg["sum"].to_numpy(), [[k] for k in agg.index],
                               min_frac * len(x), None, max_bins)
    tg, tb = int(len(y) - y.sum()), int(y.sum())
    return _finish(Binning("", "categorical", groups=keys), n, b, tg, tb)


def fit_binning(x: pd.Series, y: pd.Series, kind: str, **kw) -> Binning:
    if kind == "numeric":
        res = fit_numeric(x, y, **kw)
    elif kind == "ordinal":
        res = fit_categorical(x, y, order="value", **kw)
    elif kind == "nominal":
        res = fit_categorical(x, y, order="badrate", **kw)
    else:
        raise ValueError(kind)
    res.feature = x.name
    return res


def iv_strength(iv: float) -> str:
    if iv < 0.02:
        return "unpredictive"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "very strong (check for leakage)"
