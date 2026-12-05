"""Yield-based pricing: street convention, exact Decimal reference + float fast path."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import List, Tuple

from .bond import Bond, period_coupon, periods_of
from .daycount import DayCount, year_fraction


class PricingError(ValueError):
    pass


@dataclass(frozen=True)
class Prepared:
    """Settlement-specific cash flows. Exponents are in compounding periods."""
    amounts: Tuple[Fraction, ...]
    exps: Tuple[Fraction, ...]
    pay_dates: Tuple[date, ...]
    comp_freq: int
    accrued: Fraction


@dataclass(frozen=True)
class PriceResult:
    dirty: float
    clean: float
    accrued: float
    macaulay: float
    modified: float
    convexity: float
    dv01: float          # price change per 1bp, per 100 face


def prepare(b: Bond, settle: date) -> Prepared:
    ps = periods_of(b)
    if settle < b.issue:
        raise PricingError("settlement before issue")
    if settle >= b.maturity:
        raise PricingError("settlement on/after maturity")
    i0 = next(i for i, p in enumerate(ps) if p.end > settle)
    p0 = ps[i0]
    if b.freq == 0:
        dc = b.daycount if b.daycount is not DayCount.ACT_ACT_ICMA else DayCount.ACT_ACT_ISDA
        t = year_fraction(dc, settle, b.maturity)
        return Prepared((b.redemption,), (t,), (p0.pay,), 1, Fraction(0))
    kw = dict(ref_start=p0.ref_start, ref_end=p0.ref_end, freq=b.freq)
    full = year_fraction(b.daycount, p0.start, p0.end, **kw)
    part = year_fraction(b.daycount, p0.start, settle, **kw)
    w = 1 - part / full
    accrued = b.coupon * 100 * part
    amounts, exps, pays = [], [], []
    last = len(ps) - 1
    for j, i in enumerate(range(i0, len(ps))):
        amt = period_coupon(b, ps[i]) + (b.redemption if i == last else 0)
        amounts.append(amt)
        exps.append(w + j)
        pays.append(ps[i].pay)
    return Prepared(tuple(amounts), tuple(exps), tuple(pays), b.freq, accrued)


# ---- exact reference (Decimal, 50 digits) ---------------------------------
def _dec(fr: Fraction) -> Decimal:
    return Decimal(fr.numerator) / Decimal(fr.denominator)


def price_decimal(prep: Prepared, y: Decimal, prec: int = 50) -> Tuple[Decimal, Decimal]:
    """Return (dirty, clean) using arbitrary-precision arithmetic."""
    with localcontext() as ctx:
        ctx.prec = prec
        base = 1 + y / prep.comp_freq
        if base <= 0:
            raise PricingError("yield too negative")
        dirty = sum((_dec(a) * base ** (-_dec(e)) for a, e in zip(prep.amounts, prep.exps)),
                    Decimal(0))
        return dirty, dirty - _dec(prep.accrued)


# ---- float scalar path ------------------------------------------------------
def _pv_terms(prep: Prepared, y: float) -> List[float]:
    base = 1.0 + y / prep.comp_freq
    return [float(a) * base ** (-float(e)) for a, e in zip(prep.amounts, prep.exps)]


def price_from_yield(b: Bond, settle: date, y: float) -> PriceResult:
    prep = prepare(b, settle)
    f = prep.comp_freq
    if 1.0 + y / f <= 0:
        raise PricingError("yield too negative")
    pv = _pv_terms(prep, y)
    dirty = math.fsum(pv)
    acc = float(prep.accrued)
    t = [float(e) / f for e in prep.exps]
    mac = math.fsum(ti * p for ti, p in zip(t, pv)) / dirty
    mod = mac / (1 + y / f)
    conv = math.fsum(ti * (ti + 1 / f) * p for ti, p in zip(t, pv)) / (dirty * (1 + y / f) ** 2)
    return PriceResult(dirty, dirty - acc, acc, mac, mod, conv, mod * dirty * 1e-4)


def yield_from_clean_price(b: Bond, settle: date, clean: float,
                           tol: float = 1e-13, max_iter: int = 200) -> float:
    """Safeguarded Newton (bisection fallback). Price is strictly decreasing in y."""
    prep = prepare(b, settle)
    f = prep.comp_freq
    target = clean + float(prep.accrued)
    if target <= 0:
        raise PricingError("non-positive dirty price")
    amts = [float(a) for a in prep.amounts]
    exps = [float(e) for e in prep.exps]

    def g(y):
        base = 1.0 + y / f
        v = math.fsum(a * base ** (-e) for a, e in zip(amts, exps)) - target
        d = math.fsum(-a * (e / f) * base ** (-e - 1) for a, e in zip(amts, exps))
        return v, d

    lo, hi = -0.5 * f, 10.0
    if g(lo)[0] < 0 or g(hi)[0] > 0:
        raise PricingError("price outside attainable yield range")
    y = min(max(float(b.coupon) or 0.05, lo + 1e-6), hi)
    for _ in range(max_iter):
        v, d = g(y)
        if abs(v) < tol * max(1.0, target):
            return y
        if v > 0:
            lo = y
        else:
            hi = y
        yn = y - v / d if d != 0 else float("nan")
        y = yn if (lo < yn < hi) else 0.5 * (lo + hi)
    raise PricingError("yield solver did not converge")
