"""Business-day calendars and adjustment conventions."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import FrozenSet


class BDC(str, Enum):
    UNADJUSTED = "Unadjusted"
    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "ModifiedFollowing"
    PRECEDING = "Preceding"


@dataclass(frozen=True)
class Calendar:
    name: str
    holidays: FrozenSet[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, bdc: BDC) -> date:
        if bdc is BDC.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BDC.PRECEDING:
            return self._step(d, -1)
        fwd = self._step(d, +1)
        if bdc is BDC.FOLLOWING:
            return fwd
        # Modified following: do not cross a month boundary
        return fwd if fwd.month == d.month else self._step(d, -1)

    def _step(self, d: date, sign: int) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=sign)
        return d


# Illustrative holiday sets (NOT an official exchange calendar).
_INDIA = frozenset({date(2026, 1, 26), date(2026, 3, 3), date(2026, 8, 15),
                    date(2026, 10, 2), date(2026, 11, 8), date(2026, 12, 25),
                    date(2027, 1, 26), date(2027, 8, 15), date(2027, 10, 2),
                    date(2027, 12, 25)})
_REGISTRY = {
    "WEEKENDS": Calendar("WEEKENDS"),
    "INDIA": Calendar("INDIA", _INDIA),
}


def get_calendar(name: str) -> Calendar:
    try:
        return _REGISTRY[name.upper()]
    except KeyError:
        raise ValueError(f"unknown calendar {name!r}; known: {sorted(_REGISTRY)}")


def register_calendar(cal: Calendar) -> None:
    _REGISTRY[cal.name.upper()] = cal
