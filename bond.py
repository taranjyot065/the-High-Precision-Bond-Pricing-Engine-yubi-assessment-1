"""Term-sheet model and cash-flow generation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache
from typing import List, Tuple

from .calendars import BDC, get_calendar
from .daycount import DayCount, year_fraction
from .schedule import Period, build_periods


@dataclass(frozen=True)
class Bond:
    isin: str
    coupon: Fraction            # annual rate as exact fraction, e.g. 0.0725 -> 29/400
    issue: date
    maturity: date
    freq: int = 2               # 0 = zero coupon
    daycount: DayCount = DayCount.THIRTY_360
    bdc: BDC = BDC.FOLLOWING
    calendar: str = "WEEKENDS"
    eom: bool = False
    redemption: Fraction = Fraction(100)

    @staticmethod
    def from_dict(d: dict) -> "Bond":
        return Bond(
            isin=d["isin"], coupon=Fraction(str(d["coupon"])),
            issue=date.fromisoformat(d["issue"]), maturity=date.fromisoformat(d["maturity"]),
            freq=int(d.get("freq", 2)), daycount=DayCount(d.get("daycount", "30/360")),
            bdc=BDC(d.get("bdc", "Following")), calendar=d.get("calendar", "WEEKENDS"),
            eom=bool(d.get("eom", False)), redemption=Fraction(str(d.get("redemption", 100))),
        )


@lru_cache(maxsize=65536)
def periods_of(b: Bond) -> Tuple[Period, ...]:
    return tuple(build_periods(b.issue, b.maturity, b.freq, b.eom,
                               get_calendar(b.calendar), b.bdc))


def period_coupon(b: Bond, p: Period) -> Fraction:
    """Coupon cash amount per 100 face for one accrual period."""
    if b.freq == 0:
        return Fraction(0)
    yf = year_fraction(b.daycount, p.start, p.end, ref_start=p.ref_start,
                       ref_end=p.ref_end, freq=b.freq)
    return b.coupon * 100 * yf


def cashflows(b: Bond) -> List[Tuple[date, Fraction]]:
    """Full (payment date, amount) schedule per 100 face, redemption included."""
    ps = periods_of(b)
    out = []
    for i, p in enumerate(ps):
        amt = period_coupon(b, p)
        if i == len(ps) - 1:
            amt += b.redemption
        out.append((p.pay, amt))
    return out
