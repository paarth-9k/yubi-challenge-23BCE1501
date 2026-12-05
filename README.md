# yubi_bonds — High-Precision Deterministic Bond Pricing Engine

Deterministic, high-throughput fixed-income pricing, yield-solving, risk, curve, and book-building engine (`yubi-challenge-23BCE1501`).

## One-Command Run

```bash
make run
```

*(Locally without Docker: `yubi-bonds demo --out out`)*

### Real Demo Output (`yubi-bonds demo --out out`)

```text
=== yubi_bonds Demo Summary ===
Sample instruments priced : 30
Synthetic portfolio       : 50,000 bonds (compile=21.84s, hot=0.8046s, 62,145 bonds/s)
Valid synthetic prices    : 50,000
Quick bench (10k)         : price=73,035/s, solve=7,540/s, max_err=1.42e-13
Invariants (2,000 bonds)  : INV-01=PASS, INV-03=PASS, INV-05=PASS, INV-15=PASS
Determinism SHA-256 match : True (6fc702bcece005b5...)
```

## Architecture Flow

```text
term sheet / CSV --> adapters + pydantic validation --> row status
        |
        v
schedule generator (scalar, vectorised) --> CashflowBatch (flow-major arrays)
        |                                       |
        |                                       v
        |                               SettlementContext (tau, t365, mask, accrued)
        |                                       |
        v                                       v
exact Decimal reference <--- parity ---> fast engine: price | solve | risk
                                                |
                        curves / spreads / FRN / YTW <-----+-----> demand + book-build
                                                |
                        canonical writers --> results.csv/json + SHA-256 digest
                                                |
                                        CLI | REST API | static UI
```

## Repository Map

- `src/yubi_bonds/dates/`: `calendar.py`, `bdc.py`, `daycount.py`, `schedule.py`
- `src/yubi_bonds/instruments/`: `termsheet.py`, `compile.py`
- `src/yubi_bonds/pricing/`: `context.py`, `yieldmodels.py`, `engine.py`, `solver` (inside `engine.py`), `risk.py`, `reference.py`, `floating.py`, `options.py`
- `src/yubi_bonds/curves/`: `curve.py`, `interpolation.py`, `bootstrap.py`, `nss.py`, `spreads.py`
- `src/yubi_bonds/demand/`: `elasticity.py`, `bookbuild.py`
- `src/yubi_bonds/io/`: `adapters.py`, `loaders.py`, `writers.py`
- `src/yubi_bonds/api/`, `ui/`, `bench/`, `synth.py`, `cli.py`
- `tests/`: `unit/`, `golden/`, `invariants/` (`test_inv_01.py`..`test_inv_17.py`), `adversarial/`
- `docs/`: `DECISIONS.md`, `CONVENTIONS.md`, `AI_AUDIT_LOG.md`

## Supported Conventions

| Category | Supported |
| --- | --- |
| Day counts | `ACT/365F`, `ACT/360`, `30/360 US`, `30E/360`, `30E/360 ISDA`, `ACT/ACT ISDA`, `ACT/ACT ICMA` |
| Business-day rules | `Following`, `ModifiedFollowing`, `Preceding`, `ModifiedPreceding`, `Unadjusted` |
| Yield methods | `PERIODIC` (ICMA street), `ANNUAL_ACT365` (XIRR), `CONTINUOUS`, `SIMPLE` |
| Coupons & amortisation | Fixed, Zero, Step-up, Floating (FRN); Bullet, Equal Instalments, Annuity, Custom |
| Curve interpolation | `LINEAR_ZERO`, `LOG_LINEAR_DF`, `NATURAL_CUBIC_ZERO`, NSS fit |

## Test, Benchmark & Serve

```bash
pytest -q                                  # 44 tests (76.14s, 90.3% line coverage)
yubi-bonds bench --profile quick           # writes out/bench.json
yubi-bonds verify --n 2000 --seed 7        # live invariant check
yubi-bonds serve --port 8000               # FastAPI + static UI at http://127.0.0.1:8000/
```

## Determinism Contract

- **D1**: Same input, same container image, same CPU -> bit-identical outputs across runs and processes.
- **D2**: Outputs are independent of batch size, chunk size, row order, and worker count (achieved via flow-major `[width, rows]` arrays and sequential `seq_sum` accumulation).
- **D3**: Across different CPUs, outputs are identical after documented boundary rounding (`ROUND_HALF_EVEN`: 6 dp price, 10 dp yield) over which SHA-256 digests are computed.

## Known Limitations

- **Docker base-image sha256 digest & container timing**: Docker Desktop daemon was not running on the build machine, so `Dockerfile` pins the exact patch tag `python:3.12.8-slim-bookworm` rather than an `@sha256:` digest, and `make run` / `make clean-room` inside Docker were not executed here.
- **QuantLib fixtures**: Optional QuantLib wheel is not installed on Windows; correctness is verified against our independent 50-digit `Decimal` reference engine (`pricing/reference.py`) and published ISDA/hand-derivable anchors.
- **Throughput vs 500k/s goal**: Pure-NumPy `seq_sum` over `width=256` padded arrays achieves `73,035 bonds/s` (10k quick bench) and `62,145 bonds/s` (50k demo) on a single Python process, which is `224.8x` faster than the `Decimal` loop with `1.42e-13` max clean-price error; reaching 500k/s requires tighter per-bucket compilation or a compiled C/Rust kernel behind `engine.py`.
- **P2 extras**: `ACT/ACT AFB`, `ACT/365L`, and `NL/365` day-count variants and Hull-White tree OAS are not implemented.

## AI Assistance Audit Log

See [docs/AI_AUDIT_LOG.md](docs/AI_AUDIT_LOG.md) for the real defect encountered (`NATURAL_CUBIC_ZERO` global spline non-locality during par-yield bootstrapping), root cause, fix, and regression test.
