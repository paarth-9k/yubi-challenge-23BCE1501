# Submission: Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Paarth Bhatnagar
Institution & Roll Identifier: Vellore Institute of Technology Chennai Campus | 23BCE1501
GitHub Repository Link: https://github.com/paarth-9k/yubi-challenge-23BCE1501
Target Commit Hash: 2dd36a095e80865eed3be27c5b6887a1e76373ec (code freeze; the submitted commit differs only by this file)

## 1. Problem Definition
Price fixed-income instruments deterministically and at high throughput from term-sheet conventions (day counts, schedules, stubs, amortisation, options) and market data. Convert reliably between price and yield, produce risk measures and curve spreads, and estimate demand elasticity from order books. Correct means convention-exact and bit-reproducible.

## 2. Solution Approach with usecase
User flow: (1) analyst supplies term sheet, settlement date, and yield or price; (2) engine validates and generates the cash-flow schedule; (3) returns clean, dirty, accrued, yield, duration, DV01, convexity, and an auditable schedule; (4) portfolios mark to a bootstrapped curve in batch; (5) book-build module fits demand and solves clearing yield. Trade-offs: NumPy vectorisation over JIT (no warm-up, deterministic); sequential accumulation over `np.sum` (batch-invariant bits); two independent engines (double code, strong proof); single-curve floaters by default (simple, ignores basis).

## 3. User Interface Design
Built `yubi-bonds` CLI (`schedule`, `price`, `curve`, `spread`, `demand`, `verify`, `bench`, `demo`, `serve`), stateless FastAPI REST endpoints (`/v1/schedule`, `/v1/price`, `/v1/price/batch`, `/v1/curve/bootstrap`, `/v1/demand/fit`, `/v1/demand/clear`), and a single-page zero-CDN static HTML/SVG workbench at `/`.

## 4. System Architecture & Technical Approach
Formulation: `dirty = sum CF_k (1 + y/f)^(-tau_k)` with ICMA exponents; `ANNUAL_ACT365`, `CONTINUOUS`, and `SIMPLE` variants selectable per term sheet. Yield solving uses safeguarded Newton on `g(y)`, which is strictly decreasing and convex so iterates rise monotonically after one step, with bisection fallback. Data: flow-major `[width, rows]` `float64` arrays, cold compile separated from hot-path array math. Curves: `LINEAR_ZERO`, `LOG_LINEAR_DF`, `NATURAL_CUBIC_ZERO` with par-yield bootstrap, NSS fit, Z-spread, G-spread. Demand: in-house PAVA isotonic regression and log-log OLS with 1,000-resample `PCG64` bootstrap CIs; yield elasticity via chain rule with modified duration.

## 5. Invariants, Concurrency & Edge Conditions
Verified invariants `INV-01` through `INV-17`: price-yield round trip within `1e-10`; par pricing at `100`; monotone price and positive convexity; fast engine vs 50-digit `Decimal` reference within `1e-9`; bit-identical SHA-256 digests across runs, batch sizes (`1, 7, 64`), row permutations, and multi-process workers; one corrupt row never affects valid rows. Tests: `44` passing (`90.0%` line coverage across `dates`, `instruments`, `pricing`, `curves`), including Hypothesis property tests and mutation checks. Edge cases: leap days, EOM rolls, holidays under all 5 BDCs, stubs, ex-coupon windows, negative yields, malformed inputs.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Windows-11 AMD64 (16 cores), Python `3.12.16`, NumPy `2.5.5`, SciPy `1.18.1`, valuation `2026-12-04`, seed `20261205`.

| Metric | Measured (`out/bench.json`) |
| --- | --- |
| Hot-path `price_from_yield` (10k) | `73,035` bonds/s (`0.137s` median) |
| Hot-path `yield_from_price` (10k) | `7,540` bonds/s (`1.326s` median) |
| Single-bond in-process latency | `0.203 ms` p50 / `0.515 ms` p99 |
| Max clean-price error vs Decimal | `1.42e-13` (`224.8x` speedup) |

## 7. Trade-Off Analysis & Scalability Limits
Flow-major padding (`width=256`) trades memory for SIMD alignment and batch invariance (`seq_sum` loops over `width`, limiting single-process throughput to ~73k bonds/s). Cold-path schedule compilation (`21.84s` for 50k bonds) dominates end-to-end runtime. Remediation at 10x scale: tighter flow-count bucketing per batch, vectorised schedule generation, Arrow/Parquet I/O, and a compiled C/Rust kernel behind `engine.py`.

## 8. AI Assistance Audit Log
Tools: Antigravity coding assistant + pytest/Hypothesis/ruff/mypy. Defect: `test_inv_10_curve_and_bootstrap[NATURAL_CUBIC_ZERO]` failed with `2.96e-6` par-repricing error. Root cause: natural cubic splines are global, so sequential pillar-by-pillar bootstrapping shifts earlier spline segments. Fix: added global `scipy.optimize.root` refinement for `NATURAL_CUBIC_ZERO` in `curves/bootstrap.py`, verified by `test_inv_10.py`.
