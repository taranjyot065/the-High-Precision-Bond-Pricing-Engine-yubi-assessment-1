"""Coupon schedule generation (backward from maturity, EOM and stub aware)."""
from __future__ import annotations

import calendar as _cal
from dataclasses import dataclass
from datetime import date
from typing import List

from .calendars import BDC, Calendar


def add_months(d: date, n: int, eom: bool = False) -> date:
    y, m0 = divmod(d.year * 12 + d.month - 1 + n, 12)
    m = m0 + 1
    last = _cal.monthrange(y, m)[1]
    d_is_eom = d.day == _cal.monthrange(d.year, d.month)[1]
    day = last if (eom and d_is_eom) else min(d.day, last)
    return date(y, m, day)


@dataclass(frozen=True)
class Period:
    start: date        # unadjusted accrual start
    end: date          # unadjusted accrual end
    pay: date          # business-day adjusted payment date
    ref_start: date    # regular (notional) period, used by ACT/ACT ICMA
    ref_end: date


def build_periods(issue: date, maturity: date, freq: int, eom: bool,
                  cal: Calendar, bdc: BDC) -> List[Period]:
    if maturity <= issue:
        raise ValueError("maturity must be after issue")
    if freq == 0:  # zero coupon: single accrual period
        return [Period(issue, maturity, cal.adjust(maturity, bdc), issue, maturity)]
    if freq not in (1, 2, 4, 12):
        raise ValueError("freq must be one of 0,1,2,4,12")
    step = 12 // freq
    dates = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -k * step, eom)
        if d <= issue:
            break
        dates.append(d)
        k += 1
    dates.append(issue)
    dates.reverse()
    periods: List[Period] = []
    for i in range(len(dates) - 1):
        s, e = dates[i], dates[i + 1]
        rs = s if i > 0 else add_months(e, -step, eom)  # first period may be a stub
        periods.append(Period(s, e, cal.adjust(e, bdc), rs, e))
    return periods
