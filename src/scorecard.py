"""Champion model: WoE-binned logistic regression converted to an additive points scorecard.

Selection funnel (all on the training split only):
  1. IV >= IV_MIN
  2. pairwise |corr| of WoE columns <= CORR_MAX (keep the higher-IV characteristic)
  3. VIF <= VIF_MAX (iteratively drop the worst)
  4. coefficient sign check: with WoE = ln(%good/%bad) every coefficient on logit(PD) must be
     negative; a positive one means the characteristic is acting against its own univariate
     evidence (multicollinearity) -> drop it and refit
  5. Wald p-value < 0.05 (iteratively drop the least significant)

Scaling: score = Offset + Factor * ln(odds_good), Factor = PDO / ln 2,
Offset = BASE_SCORE - Factor * ln(BASE_ODDS). Each attribute gets
points_ij = (Offset - Factor * b0) / k - Factor * b_j * WoE_ij, rounded to an integer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src import config as C
from src.binning import Binning, fit_binning, iv_strength
from src.data_validation import PAY_AMT, PAY_STATUS, BILL
from src.features import ENGINEERED

# Candidate characteristics. delay_k are dropped in favour of the richer PAY_k codes; protected
# attributes (SEX, MARRIAGE, AGE) are excluded by policy and only binned for the IV report.
CANDIDATES: dict[str, str] = {
    "LIMIT_BAL": "numeric", "EDUCATION": "nominal",
    **{c: "ordinal" for c in PAY_STATUS},
    **{c: "numeric" for c in BILL + PAY_AMT},
    **{c: "numeric" for c in ENGINEERED if not c.startswith("delay_")},
}
REPORT_ONLY = {"SEX": "nominal", "MARRIAGE": "nominal", "AGE": "numeric"}


def scaling() -> tuple[float, float]:
    factor = C.PDO / np.log(2)
    offset = C.BASE_SCORE - factor * np.log(C.BASE_ODDS)
    return factor, offset


class WoEScorecard:
    def __init__(self, candidates: dict[str, str] | None = None, iv_min=C.IV_MIN, corr_max=C.CORR_MAX,
                 vif_max=C.VIF_MAX, p_max=0.05):
        self.candidates = candidates or CANDIDATES
        self.iv_min, self.corr_max, self.vif_max, self.p_max = iv_min, corr_max, vif_max, p_max

    # ---------------------------------------------------------------- fitting
    def fit(self, df: pd.DataFrame, y: pd.Series, report_protected: bool = True) -> "WoEScorecard":
        kinds = dict(self.candidates)
        if report_protected:
            kinds.update({k: v for k, v in REPORT_ONLY.items() if k in df})
        self.binnings: dict[str, Binning] = {f: fit_binning(df[f], y, k) for f, k in kinds.items()}
        self.iv_table = pd.DataFrame(
            [{"feature": f, "iv": b.iv, "strength": iv_strength(b.iv), "n_bins": len(b.woe_values),
              "kind": kinds[f], "eligible": f in self.candidates} for f, b in self.binnings.items()]
        ).sort_values("iv", ascending=False, ignore_index=True)

        log = []
        elig = self.iv_table[self.iv_table.eligible]
        for f in elig.loc[elig.iv < self.iv_min, "feature"]:
            log.append({"feature": f, "step": "1_iv", "reason": f"IV {self.binnings[f].iv:.3f} < {self.iv_min}"})
        pool = list(elig.loc[elig.iv >= self.iv_min, "feature"])  # IV-descending
        W = self._woe_frame(df, pool)

        keep: list[str] = []
        for f in pool:
            clash = [(k, W[f].corr(W[k])) for k in keep if abs(W[f].corr(W[k])) > self.corr_max]
            if clash:
                k, r = max(clash, key=lambda t: abs(t[1]))
                log.append({"feature": f, "step": "2_corr", "reason": f"|r|={abs(r):.2f} with {k} (higher IV)"})
            else:
                keep.append(f)

        while len(keep) > 1:
            vif = self._vif(W[keep])
            worst = vif.idxmax()
            if vif[worst] <= self.vif_max:
                break
            log.append({"feature": worst, "step": "3_vif", "reason": f"VIF {vif[worst]:.1f} > {self.vif_max}"})
            keep.remove(worst)

        while True:
            res = sm.Logit(y.to_numpy(), sm.add_constant(W[keep])).fit(disp=0)
            coefs = res.params.drop("const")
            if (coefs >= 0).any():
                f = coefs.idxmax()
                log.append({"feature": f, "step": "4_sign", "reason": f"coef {coefs[f]:+.3f} >= 0"})
                keep.remove(f)
                continue
            pv = res.pvalues.drop("const")
            if pv.max() >= self.p_max:
                f = pv.idxmax()
                log.append({"feature": f, "step": "5_pvalue", "reason": f"p={pv[f]:.3f} >= {self.p_max}"})
                keep.remove(f)
                continue
            break

        self.features = keep
        self.result = res
        self.selection_log = pd.DataFrame(log)
        vif = self._vif(W[keep]) if len(keep) > 1 else pd.Series({keep[0]: 1.0})
        self.coef_table = pd.DataFrame({
            "coef": res.params, "std_err": res.bse, "z": res.tvalues, "p_value": res.pvalues,
        }).join(vif.rename("vif")).join(self.iv_table.set_index("feature")["iv"])
        self._build_points()
        return self

    @staticmethod
    def _vif(W: pd.DataFrame) -> pd.Series:
        X = sm.add_constant(W).to_numpy()
        return pd.Series([variance_inflation_factor(X, i + 1) for i in range(W.shape[1])], index=W.columns)

    def _woe_frame(self, df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
        return pd.DataFrame({f: self.binnings[f].woe(df[f]) for f in feats}, index=df.index)

    def _build_points(self) -> None:
        factor, offset = scaling()
        b0 = self.result.params["const"]
        k = len(self.features)
        rows = []
        for f in self.features:
            bn, bj = self.binnings[f], self.result.params[f]
            for label, w, (_, r) in zip(bn.labels(), bn.woe_values, bn.table.iterrows()):
                pts = (offset - factor * b0) / k - factor * bj * w
                rows.append({"characteristic": f, "attribute": label, "count": int(r["count"]),
                             "bad_rate": r["bad_rate"], "woe": w, "points": int(round(pts))})
        self.points_table = pd.DataFrame(rows)
        self._points = {f: g["points"].to_numpy() for f, g in self.points_table.groupby("characteristic", sort=False)}
        # neutral (WoE 0) points for unseen categories
        self._neutral = {f: int(round((offset - factor * b0) / k)) for f in self.features}

    # ---------------------------------------------------------------- scoring
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._woe_frame(df, self.features)

    def predict_pd(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.result.predict(sm.add_constant(self.transform(df), has_constant="add")))

    def attribute_points(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for f in self.features:
            idx = self.binnings[f].bin_index(df[f])
            pts = np.append(self._points[f], self._neutral[f])
            out[f] = pts[idx]
        return pd.DataFrame(out, index=df.index)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Integer scorecard points (sum of rounded attribute points). Higher = safer."""
        return self.attribute_points(df).sum(axis=1).to_numpy()

    def reason_codes(self, df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
        """Adverse-action reasons: characteristics where the applicant lost the most points
        relative to the best attribute of that characteristic."""
        pts = self.attribute_points(df)
        best = pd.Series({f: self._points[f].max() for f in self.features})
        short = best - pts
        rows = []
        for i, r in short.iterrows():
            top = r[r > 0].sort_values(ascending=False).head(n)
            rows.append({f"reason_{j + 1}": f"{f} (-{int(v)} pts)" for j, (f, v) in enumerate(top.items())})
        return pd.DataFrame(rows, index=df.index)


def pd_to_score(p: np.ndarray) -> np.ndarray:
    """Map any PD onto the same points scale (used to put the GBM on the scorecard scale)."""
    factor, offset = scaling()
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return offset + factor * np.log((1 - p) / p)
