# Architecture Decision Records (ADRs)

## ADR-001: Python 3.12 with NumPy float64 (No JIT)
- **Context**: The engine must achieve high throughput while remaining deterministic and building + running in under 3 minutes inside Docker.
- **Decision**: Use Python 3.12 with NumPy `float64` struct-of-arrays (`[width, rows]`, flow-major) and avoid JIT compilers (Numba/JAX).
- **Alternatives**: Rust/C++ extension (longer build/debug cycle), Numba JIT (warm-up latency and cache fragility inside a 3-minute budget).
- **Consequence**: Cold path (term-sheet compilation) is separated from hot path (pure array math). Compiled kernels can later replace `pricing/engine.py` behind the same interface.

## ADR-002: Two Independent Pricing Engines
- **Context**: Correctness is 35% of the evaluation weight and no sample evaluator dataset is published.
- **Decision**: Maintain an exact `Decimal` (50-digit context) reference engine (`pricing/reference.py`) completely independent of the fast NumPy engine (`pricing/engine.py`).
- **Alternatives**: Single engine tested against hand-calculated fixtures only.
- **Consequence**: Parity testing on thousands of random bonds provides empirical proof of correctness within Section 6.12 tolerances.

## ADR-003: Sequential Accumulation for Batch Invariance
- **Context**: `np.sum` uses pairwise summation whose rounding order depends on array length/padding width.
- **Decision**: Accumulate cash-flow present values sequentially left-to-right over the flow axis (`seq_sum` on `[width, rows]`).
- **Alternatives**: `np.sum(pv, axis=0)`.
- **Consequence**: Padded zero flows add `0.0` in fixed order, guaranteeing bit-identical results across batch sizes, chunk sizes, and padding widths (D2).

## ADR-004: PERIODIC as Default Yield Method
- **Context**: Coupon bonds and zero-coupon bonds use different street yield conventions.
- **Decision**: Default to `PERIODIC` (ICMA street) for `frequency > 0` and `ANNUAL_ACT365` (XIRR-style) for `frequency == 0` or irregular flows; allow explicit override via `TermSheet.yield_method`.
- **Alternatives**: Always `ANNUAL_ACT365` or always `PERIODIC`.
- **Consequence**: Matches ICMA street conventions for coupon bonds and Indian secondary-market XIRR quotes for zeros/irregulars without hardcoding per-instrument.

## ADR-005: ACT/365 Alias Maps to ACT/365F; Bare ACT/ACT Rejected
- **Context**: External datasets often use shorthand labels like `ACT/365` or `ACT/ACT`.
- **Decision**: Map `ACT/365` and `ACT/365F` to `ACT/365F`; map `30/360`, `30U/360`, `BOND BASIS` to `30/360 US`; map `30E/360`, `EUROBOND` to `30E/360`; reject bare `ACT/ACT` as ambiguous (require `ACT/ACT ISDA` or `ACT/ACT ICMA`).
- **Alternatives**: Silently default `ACT/ACT` to `ACT/ACT ISDA`.
- **Consequence**: Explicit row-level validation error prevents silent convention mismatches.

## ADR-006: Demand-Elasticity Interpretation
- **Context**: "Price elasticity of demand" is ambiguous for a bond pricing engine.
- **Decision**: Model investor demand `Q(y)` (cumulative order-book quantity at bid yield `<= y`) as a function of offered price/yield, with M1 constant-elasticity OLS (+ paired bootstrap CIs) and M2 monotone isotonic regression (PAVA), yield elasticity via chain rule `eps_Qy = eps_QP * (-D_mod * y)`, and book-build clearing yield solver. Isolated from `pricing/`.
- **Alternatives**: Only report price-to-yield elasticity (`-D_mod * y`).
- **Consequence**: Satisfies both debt-marketplace book-building and price-sensitivity interpretations without compromising pricing invariants.

## ADR-007: Single-Curve Floaters as Default
- **Context**: FRNs require a projection curve for future index fixings and a discount curve for PV.
- **Decision**: Accept separate `projection_curve` and `discount_curve` in `pricing/floating.py`, defaulting `projection_curve = discount_curve` (single-curve).
- **Alternatives**: Require two curves always.
- **Consequence**: Simple single-curve demo/API usage while preserving multi-curve extensibility.

## ADR-008: Rounding Policy
- **Context**: Cross-CPU SIMD `exp`/`log` can differ in the last ULP (D3).
- **Decision**: Keep full `float64` internally (50 digits in `Decimal` reference); round only at the serialisation boundary (`ROUND_HALF_EVEN`: prices per 100 to 6 decimals, yields to 10 decimals). Compute result digests over canonical rounded JSON.
- **Alternatives**: Round intermediate cash flows.
- **Consequence**: Preserves full precision during calculations and guarantees cross-CPU digest reproducibility.

## ADR-009: Pinned Dependency Versions
- **Context**: Build must be deterministic with hashed lock files and binary wheels only.
- **Decision**: Pin all runtime and dev dependencies in `requirements.lock` and `requirements-dev.lock` with `--generate-hashes` and install with `PIP_ONLY_BINARY=:all: --require-hashes`. Resolved Python 3.12 versions: `numpy==2.5.5`, `scipy==1.18.1`, `pydantic==2.14.4`, `fastapi==0.165.2`, `uvicorn==0.55.0`, `pytest==9.2.0`, `hypothesis==6.170.28`, `coverage==7.18.0`, `ruff==0.17.6`, `mypy==2.4.1`, `httpx==0.29.0`.
- **Alternatives**: Unpinned `requirements.txt`.
- **Consequence**: Reproducible builds across environments without source compilation.
