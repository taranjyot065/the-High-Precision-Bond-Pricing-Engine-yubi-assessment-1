# Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** [YOUR FULL NAME]
**Institution & Roll Identifier:** [VIT | YOUR ROLL NUMBER]
**GitHub Repository Link:** [YOUR REPO URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Price fixed-income instruments exactly and fast: from yield or market price, under heterogeneous term sheets (frequency, day-count, calendar, EOM, stubs, zero-coupons) and a zero curve; produce risk (duration, convexity, DV01), z-spread, and the price elasticity of demand that links quoted price to investor appetite.

## 2. Solution Approach
1. User supplies a JSON snapshot: settlement, zero curve, term sheets, quotes (yield or clean price), optional RFQ demand observations.
2. Engine builds schedules, prices each bond, inverts price↔yield, computes risk and z-spread.
3. Demand module fits elasticity and reports the revenue-maximising price.
4. Report + `outputs/results.json`.

**Trade-offs:** exact `Fraction` schedule math (no drift, slower build) with float64 pricing (fast); a 50-digit `Decimal` path is kept only as a test oracle. Curve interpolation is linear in zero rate (simple, arbitrage-free enough for z-spread, not smooth forwards).

## 3. User Interface
CLI (`python -m bondpricer price|demo|bench`) with tabular output and JSON export.

## 4. System Architecture & Technical Approach
Dirty price = Σ CFⱼ·(1+y/f)^−(w+j), where w = 1 − accrued fraction of the current period; clean = dirty − accrued. Macaulay, modified duration, convexity are analytic. Yield solve: Newton with bracket-safeguarded bisection (price strictly decreasing in y, so the root is unique). Curve price: Σ CF·e^−(z(t)+s)t; z-spread by bisection. Batch path pads cash flows into (n×m) matrices so a whole book prices in one NumPy pass; the vectorised Newton keeps per-bond brackets.
Demand: log-log OLS gives constant elasticity ε (with standard error, R²); logistic q=qmax/(1+e^{a(p−p₀)}) gives ε(p)=−a·p·(1−q/qmax), and revenue peaks where |ε|=1 (monotone → bisection). Yield elasticity = −ε_p·ModDur.

## 5. Invariants, Concurrency & Edge Conditions
- Par bond on a coupon date prices at exactly 100; accrued = 0 on coupon dates.
- Price strictly decreasing and convex in yield (60 random bonds × 40 yields).
- Float price matches 50-digit Decimal oracle to <1e-12 relative; vectorised = scalar (≤1e-11); yield↔price round-trip ≤1e-10 over 300 random bonds.
- Duration/convexity/DV01 agree with bump-and-reprice.
- Bitwise-identical output across runs (determinism test). Engine is stateless, so batches parallelise by sharding.
- Edges: settle ≥ maturity / < issue, yield ≤ −100%·f, unattainable prices (error / NaN in batch), negative yields, month-end/leap-year rolls, short first stub (ICMA coupon < full), zero-coupon, holidays, Modified Following month boundary, non-monotone/duplicate curve tenors, degenerate demand data.

## 6. Empirical Benchmarks
Env: Python 3.12.3, NumPy 2.5.4, 1 vCPU x86_64 Linux; 20,000 seeded synthetic bonds (1–15y, 4 freqs, 6 day-counts, 4 BDCs, random stubs).
| Metric | Result |
|---|---|
| Vector price+risk | 0.064 s (≈313k bonds/s) |
| Vector yield solve | 0.33 s (≈61k bonds/s), max error 1.8e-13 |
| Scalar price latency | p50 127 µs, p99 900 µs |
| Vector vs scalar speed-up | ≈67× |
| Schedule build | ≈443 µs/bond (one-off, cacheable) |
Sample demand fit (synthetic RFQ data): ε = −33.7 ± 3.0 (R² 0.948, log-log); logistic ε at market = −19.1.

## 7. Trade-Offs & Scalability Limits
At 10× (≈200k bonds) the bottleneck is Python schedule construction (~90 s single-core), not pricing (<1 s). Remediation: cache schedules by (structure, dates), shard across processes, or port schedule generation to Rust/NumPy date arrays; persist prepared matrices. Memory is n×m×16 B (monthly 15y ≈ 180 columns), so batch by chunk. Limitations: odd *last* coupons and irregular first coupons use the street approximation; no inflation/floating legs; holiday calendar is illustrative.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic) generated the scaffold; I reviewed and ran everything.
Flaws found in testing: (a) the first yield bracket (−99% of frequency) made `0.01^(−e)` overflow for long monthly bonds — scalar path would raise `OverflowError`, NumPy path warned; diagnosed from the warning, fixed by bracketing at −50%·f. (b) `math.exp` overflowed in the logistic demand at large prices; replaced by a numerically stable sigmoid. (c) Linear interpolation `a(1−w)+bw` returned 0.06000000000000001 on a flat curve, failing an exact-equality test; rewritten as `a + w(b−a)`.
[ADD YOUR OWN OBSERVATIONS HERE – be truthful about what you changed.]
