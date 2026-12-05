# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput bond pricing: term-sheet conventions, day-counts, business-day
calendars, stub-aware cash-flow schedules, yield/curve pricing, risk, and price elasticity of demand.

## One-command run (≈15 s)
```bash
make run                      # tests -> sample pricing -> 20k-bond benchmark
# or, containerised (build fails if any invariant test fails):
docker build -t yubi-bond-pricer . && docker run --rm yubi-bond-pricer
```
Other targets: `make test`, `make bench` (100k bonds). Price your own snapshot:
`PYTHONPATH=src python3 -m bondpricer price my_market.json --out outputs/results.json`
(schema = `data/sample_market.json`).

## Execution flow
```
term sheet (Bond) --> schedule.build_periods (backward from maturity, EOM, stub, BDC)
        |                         |
        |                 daycount.year_fraction  (exact Fractions)
        v                         v
 pricing.prepare(settle) -> amounts, exponents (w+j), accrued   [exact rational]
        |-> price_decimal  (50-digit reference)      <- parity oracle in tests
        |-> price_from_yield / yield_from_clean_price (float scalar, Newton+bisection)
        |-> vectorized.PortfolioPricer (NumPy matrices, batch price/risk/yield)
 curve.py  : zero curve -> curve price, z-spread
 demand.py : log-log & logistic demand, elasticity, revenue-max price, yield-elasticity
```
## Layout
`src/bondpricer/` modules above · `tests/` 32 unit/edge/invariant tests · `data/` sample market ·
`SUBMISSION.md` write-up · `requirements.lock` pinned deps (numpy 2.5.4, pytest 9.2.0).

## Conventions
Street yield convention, compounding at coupon frequency; accrued on unadjusted accrual dates;
payment dates business-day adjusted (used for curve discounting only). Day counts: ACT/360,
ACT/365F, 30/360 (bond basis), 30E/360, ACT/ACT ISDA, ACT/ACT ICMA. Prices per 100 face.
Holiday calendar `INDIA` is **illustrative**, not an official exchange list.
