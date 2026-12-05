"""Reproducible benchmark on a seeded synthetic portfolio (no hardcoded results)."""
from __future__ import annotations

import platform
import random
import statistics
import time
from datetime import date, timedelta

import numpy as np

from .bond import Bond
from .daycount import DayCount
from .calendars import BDC
from .pricing import price_from_yield, yield_from_clean_price
from .vectorized import PortfolioPricer
from fractions import Fraction

SETTLE = date(2026, 12, 7)


def synth_bonds(n: int, seed: int = 7):
    rng = random.Random(seed)
    dcs = [DayCount.THIRTY_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA, DayCount.ACT_360,
           DayCount.THIRTY_E_360, DayCount.ACT_ACT_ICMA]
    out = []
    for i in range(n):
        mat = SETTLE + timedelta(days=rng.randint(200, 365 * 15))
        iss = SETTLE - timedelta(days=rng.randint(30, 365 * 4))
        out.append(Bond(f"SYN{i:06d}", Fraction(rng.randint(200, 1300), 10000), iss, mat,
                        rng.choice([1, 2, 4, 12]), rng.choice(dcs),
                        rng.choice(list(BDC)), "INDIA", rng.random() < 0.3))
    return out


def run(n: int = 20000) -> dict:
    bonds = synth_bonds(n)
    t0 = time.perf_counter()
    pp = PortfolioPricer(bonds, SETTLE)
    t_build = time.perf_counter() - t0
    ys = np.random.default_rng(1).uniform(0.02, 0.14, n)
    reps = 5
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        pp.clean(ys); pp.risk(ys)
        ts.append(time.perf_counter() - t0)
    t_price = min(ts)
    clean = pp.clean(ys)
    t0 = time.perf_counter()
    ys2 = pp.yields(clean)
    t_solve = time.perf_counter() - t0
    max_err = float(np.nanmax(np.abs(ys2 - ys)))
    # scalar baseline on 2000 bonds + per-call latency percentiles
    sub = bonds[:2000]
    lat = []
    for b, y in zip(sub, ys[:2000]):
        t0 = time.perf_counter(); price_from_yield(b, SETTLE, float(y))
        lat.append((time.perf_counter() - t0) * 1e6)
    lat.sort()
    t_scalar_total = sum(lat) / 1e6
    return {
        "n_bonds": n, "python": platform.python_version(), "numpy": np.__version__,
        "machine": f"{platform.machine()} / {platform.system()}",
        "schedule_build_s": t_build, "build_us_per_bond": t_build / n * 1e6,
        "vector_price_plus_risk_s": t_price, "vector_bonds_per_s": n / t_price,
        "vector_yield_solve_s": t_solve, "solve_bonds_per_s": n / t_solve,
        "yield_roundtrip_max_abs_err": max_err,
        "scalar_p50_us": lat[len(lat) // 2], "scalar_p99_us": lat[int(len(lat) * 0.99)],
        "scalar_bonds_per_s": 2000 / t_scalar_total,
        "speedup_vs_scalar": (n / t_price) / (2000 / t_scalar_total),
    }


def main(n: int = 20000):
    r = run(n)
    print(f"Benchmark ({r['n_bonds']} synthetic bonds; python {r['python']}, numpy {r['numpy']}, {r['machine']})")
    for k, v in r.items():
        if k in ("n_bonds", "python", "numpy", "machine"):
            continue
        print(f"  {k:<30}{v:>16.6g}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
