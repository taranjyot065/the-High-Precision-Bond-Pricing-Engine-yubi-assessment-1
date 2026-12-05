"""Day-count conventions.

All year fractions are returned as exact ``fractions.Fraction`` so that the
schedule / accrual layer is free of floating-point error. Conversion to float
(or Decimal) happens only at the pricing boundary.
"""
from __future__ import annotations

import calendar
from datetime import date
from enum import Enum
from fractions import Fraction
from typing import Optional


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360 = "30/360"          # Bond Basis (ISDA 30/360), Indian G-Sec / corporates
    THIRTY_E_360 = "30E/360"       # Eurobond basis
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


def _is_leap(y: int) -> bool:
    return calendar.isleap(y)


def _days_30_360(d1: date, d2: date, euro: bool) -> int:
    dd1, dd2 = d1.day, d2.day
    if euro:
        dd1, dd2 = min(dd1, 30), min(dd2, 30)
    else:
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def year_fraction(dc: DayCount, start: date, end: date, *,
                  ref_start: Optional[date] = None,
                  ref_end: Optional[date] = None,
                  freq: Optional[int] = None) -> Fraction:
    """Exact year fraction between ``start`` and ``end`` (start <= end)."""
    if end < start:
        raise ValueError(f"end {end} before start {start}")
    if dc is DayCount.ACT_360:
        return Fraction((end - start).days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction((end - start).days, 365)
    if dc is DayCount.THIRTY_360:
        return Fraction(_days_30_360(start, end, False), 360)
    if dc is DayCount.THIRTY_E_360:
        return Fraction(_days_30_360(start, end, True), 360)
    if dc is DayCount.ACT_ACT_ISDA:
        if start == end:
            return Fraction(0)
        if start.year == end.year:
            return Fraction((end - start).days, 366 if _is_leap(start.year) else 365)
        first = Fraction((date(start.year + 1, 1, 1) - start).days,
                         366 if _is_leap(start.year) else 365)
        last = Fraction((end - date(end.year, 1, 1)).days,
                        366 if _is_leap(end.year) else 365)
        return first + (end.year - start.year - 1) + last
    if dc is DayCount.ACT_ACT_ICMA:
        if not (ref_start and ref_end and freq):
            raise ValueError("ACT/ACT ICMA needs ref_start, ref_end and freq")
        return Fraction((end - start).days, freq * (ref_end - ref_start).days)
    raise ValueError(f"unsupported day count {dc}")
