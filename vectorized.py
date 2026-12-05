"""NumPy fast path: price / solve / risk for whole portfolios in one pass."""
from __future__ import annotations

from datetime import date
from typing import Sequence

import numpy as np

from .bond import Bond
from .pricing import prepare


class PortfolioPricer:
    def __init__(self, bonds: Sequence[Bond], settle: date):
        self.bonds = list(bonds)
        preps = [prepare(b, settle) for b in self.bonds]
        n, m = len(preps), max(len(p.amounts) for p in preps)
        self.amt = np.zeros((n, m))
        self.exp = np.zeros((n, m))
        for i, p in enumerate(preps):
            k = len(p.amounts)
            self.amt[i, :k] = [float(a) for a in p.amounts]
            self.exp[i, :k] = [float(e) for e in p.exps]
        self.f = np.array([p.comp_freq for p in preps], dtype=float)
        self.accrued = np.array([float(p.accrued) for p in preps])
        self.coupon = np.array([float(b.coupon) for b in self.bonds])

    def dirty(self, y: np.ndarray) -> np.ndarray:
        base = (1.0 + y / self.f)[:, None]
        return (self.amt * base ** (-self.exp)).sum(axis=1)

    def clean(self, y: np.ndarray) -> np.ndarray:
        return self.dirty(y) - self.accrued

    def risk(self, y: np.ndarray):
        """Return macaulay, modified, convexity, dv01 arrays."""
        base = (1.0 + y / self.f)[:, None]
        pv = self.amt * base ** (-self.exp)
        d = pv.sum(axis=1)
        t = self.exp / self.f[:, None]
        mac = (t * pv).sum(axis=1) / d
        mod = mac / base[:, 0]
        conv = (t * (t + 1 / self.f[:, None]) * pv).sum(axis=1) / (d * base[:, 0] ** 2)
        return mac, mod, conv, mod * d * 1e-4

    def yields(self, clean: np.ndarray, tol: float = 1e-13, max_iter: int = 200) -> np.ndarray:
        """Vectorised safeguarded Newton; NaN where the price is unattainable."""
        target = np.asarray(clean, dtype=float) + self.accrued
        lo = -0.5 * self.f
        hi = np.full_like(target, 10.0)
        ok = (self.dirty(lo) >= target) & (self.dirty(hi) <= target) & (target > 0)
        y = np.clip(np.where(self.coupon > 0, self.coupon, 0.05), lo + 1e-6, hi)
        done = ~ok
        for _ in range(max_iter):
            base = (1.0 + y / self.f)[:, None]
            pv = self.amt * base ** (-self.exp)
            v = pv.sum(axis=1) - target
            d = (-pv * self.exp / (self.f[:, None] * base)).sum(axis=1)
            done |= np.abs(v) < tol * np.maximum(1.0, target)
            if done.all():
                break
            lo = np.where(~done & (v > 0), y, lo)
            hi = np.where(~done & (v <= 0), y, hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                yn = y - v / d
            bad = ~np.isfinite(yn) | (yn <= lo) | (yn >= hi)
            yn = np.where(bad, 0.5 * (lo + hi), yn)
            y = np.where(done, y, yn)
        y = np.where(ok, y, np.nan)
        return y
