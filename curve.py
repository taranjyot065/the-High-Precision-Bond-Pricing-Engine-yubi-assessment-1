"""Market-data layer: zero curve, curve pricing, z-spread."""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from datetime import date
from typing import Sequence

from .bond import Bond
from .pricing import prepare


@dataclass(frozen=True)
class YieldCurve:
    """Continuously-compounded zero rates (ACT/365F), linear in rate, flat extrapolation."""
    tenors: tuple
    zeros: tuple

    @staticmethod
    def from_points(points: Sequence[Sequence[float]]) -> "YieldCurve":
        pts = sorted((float(t), float(z)) for t, z in points)
        if not pts or any(pts[i][0] >= pts[i + 1][0] for i in range(len(pts) - 1)):
            raise ValueError("curve needs strictly increasing, non-empty tenors")
        return YieldCurve(tuple(p[0] for p in pts), tuple(p[1] for p in pts))

    def zero(self, t: float) -> float:
        ts, zs = self.tenors, self.zeros
        if t <= ts[0]:
            return zs[0]
        if t >= ts[-1]:
            return zs[-1]
        i = bisect.bisect_right(ts, t)
        w = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
        return zs[i - 1] + w * (zs[i] - zs[i - 1])  # exact for flat segments

    def df(self, t: float, spread: float = 0.0) -> float:
        return math.exp(-(self.zero(t) + spread) * t)


def _dirty(b: Bond, settle: date, curve: YieldCurve, spread: float):
    prep = prepare(b, settle)
    total = 0.0
    for amt, pay in zip(prep.amounts, prep.pay_dates):
        t = max((pay - settle).days, 0) / 365.0
        total += float(amt) * curve.df(t, spread)
    return total, float(prep.accrued)


def price_from_curve(b: Bond, settle: date, curve: YieldCurve, z_spread: float = 0.0):
    dirty, acc = _dirty(b, settle, curve, z_spread)
    return dirty, dirty - acc


def solve_z_spread(b: Bond, settle: date, curve: YieldCurve, clean: float,
                   tol: float = 1e-13) -> float:
    lo, hi = -0.5, 2.0
    f = lambda s: price_from_curve(b, settle, curve, s)[1] - clean
    if f(lo) < 0 or f(hi) > 0:
        raise ValueError("clean price outside z-spread bracket")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)
