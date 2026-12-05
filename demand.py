"""Price elasticity of demand for bonds (order-book / RFQ demand vs. quoted price)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


def fit_constant_elasticity(prices: Sequence[float], qty: Sequence[float]) -> dict:
    """OLS on ln q = a + e ln p. Returns elasticity e, its standard error and R^2."""
    p, q = np.asarray(prices, float), np.asarray(qty, float)
    if len(p) < 3 or (p <= 0).any() or (q <= 0).any():
        raise ValueError("need >=3 strictly positive observations")
    X = np.column_stack([np.ones_like(p), np.log(p)])
    y = np.log(q)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(p) - 2
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"elasticity": float(beta[1]), "intercept": float(beta[0]),
            "std_err": float(math.sqrt(cov[1, 1])),
            "r2": 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 1.0}


@dataclass(frozen=True)
class LogisticDemand:
    """q(p) = qmax / (1 + exp(a (p - p0))); elasticity(p) = -a p (1 - q/qmax)."""
    qmax: float
    a: float
    p0: float

    def quantity(self, p: float) -> float:
        x = self.a * (p - self.p0)
        if x >= 0:  # numerically stable sigmoid (no overflow for large p)
            e = math.exp(-x)
            return self.qmax * e / (1.0 + e)
        return self.qmax / (1.0 + math.exp(x))

    def elasticity(self, p: float) -> float:
        return -self.a * p * (1.0 - self.quantity(p) / self.qmax)

    def revenue_max_price(self) -> float:
        """Price where |elasticity| = 1 (revenue p*q peaks). |e| is increasing in p."""
        lo, hi = 1e-9, max(self.p0, 1.0) * 100
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            if -self.elasticity(mid) < 1.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def fit_logistic(prices: Sequence[float], qty: Sequence[float],
                 qmax: float | None = None) -> LogisticDemand:
    """Linearise: ln(q/(qmax-q)) = -a (p - p0). qmax defaults to 1.05 * max(q)."""
    p, q = np.asarray(prices, float), np.asarray(qty, float)
    qm = qmax if qmax is not None else 1.05 * float(q.max())
    if (q <= 0).any() or (q >= qm).any():
        raise ValueError("quantities must lie in (0, qmax)")
    z = np.log(q / (qm - q))
    X = np.column_stack([np.ones_like(p), p])
    (c, slope), *_ = np.linalg.lstsq(X, z, rcond=None)
    a = -float(slope)
    return LogisticDemand(qm, a, float(c) / a if a else float("nan"))


def yield_elasticity(price_elasticity: float, modified_duration: float) -> float:
    """d ln q / d y = (d ln q / d ln P)(d ln P / d y) = -eps_p * ModDur (per unit yield)."""
    return -price_elasticity * modified_duration
