"""Benchmark scenarios and environment capture for yubi_bonds."""

from __future__ import annotations

import gc
import os
import platform
import statistics
import subprocess
import time
from datetime import date
from typing import Any

import numpy as np
import scipy

from yubi_bonds.config import DEFAULT_DEMO_SEED, DEFAULT_DEMO_VALUATION_DATE
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.instruments.compile import _COMPILE_CACHE, compile_batch
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield, risk_from_yield, yield_from_price
from yubi_bonds.pricing.reference import price_from_yield_exact
from yubi_bonds.status import OK
from yubi_bonds.synth import make_portfolio


def capture_environment() -> dict[str, Any]:
    """Capture hardware, OS, runtime versions, and thread settings."""
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "git_commit": git_sha,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "valuation_date": DEFAULT_DEMO_VALUATION_DATE,
        "seed": DEFAULT_DEMO_SEED,
    }


def _time_repeats(fn: Any, repeats: int = 9) -> dict[str, float]:
    fn()  # warm-up discarded
    times_ns: list[int] = []
    for _ in range(repeats):
        was_gc = gc.isenabled()
        gc.disable()
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        if was_gc:
            gc.enable()
        times_ns.append(t1 - t0)
    times_s = sorted(t / 1e9 for t in times_ns)
    med = statistics.median(times_s)
    p95 = times_s[min(len(times_s) - 1, int(0.95 * len(times_s)))]
    q1 = times_s[len(times_s) // 4]
    q3 = times_s[(3 * len(times_s)) // 4]
    return {
        "median_s": med,
        "min_s": times_s[0],
        "p95_s": p95,
        "iqr_s": q3 - q1,
    }


def run_scenarios(profile: str = "quick") -> dict[str, Any]:
    """Run benchmark scenarios for 'quick' or 'full' profile."""
    cals = CalendarSet()
    val_dt = date.fromisoformat(DEFAULT_DEMO_VALUATION_DATE)
    val_ord = val_dt.toordinal()
    repeats = 5 if profile == "quick" else 9

    n_hot = 10_000 if profile == "quick" else 100_000
    sheets = make_portfolio(n_hot, seed=DEFAULT_DEMO_SEED + 1, base_date=val_dt)
    _COMPILE_CACHE.clear()

    # B3: Cold path compile
    t_c0 = time.perf_counter_ns()
    batch = compile_batch(sheets, cals)
    t_c1 = time.perf_counter_ns()
    compile_s = (t_c1 - t_c0) / 1e9
    ctx = build_context(batch, val_ord)

    # B1: Hot-path price_from_yield
    y_arr = np.full(n_hot, 0.085, dtype=np.float64)
    b1_stats = _time_repeats(lambda: price_from_yield(ctx, y_arr), repeats=repeats)
    b1_bps = n_hot / max(b1_stats["median_s"], 1e-9)

    # B2: Hot-path yield_from_price
    p_ref = price_from_yield(ctx, y_arr).clean
    b2_stats = _time_repeats(
        lambda: yield_from_price(ctx, p_ref, kind="clean"), repeats=repeats
    )
    b2_bps = n_hot / max(b2_stats["median_s"], 1e-9)

    # B5: Single-bond in-process latency
    one_batch = compile_batch(sheets[:1], cals)
    one_ctx = build_context(one_batch, val_ord)
    lat_ns: list[int] = []
    n_lat = 1000 if profile == "quick" else 5000
    for _ in range(n_lat):
        t0 = time.perf_counter_ns()
        price_from_yield(one_ctx, 0.085)
        lat_ns.append(time.perf_counter_ns() - t0)
    lat_ms = sorted(x / 1e6 for x in lat_ns)
    b5_p50 = lat_ms[len(lat_ms) // 2]
    b5_p99 = lat_ms[min(len(lat_ms) - 1, int(0.99 * len(lat_ms)))]

    # B7 & B8: Exact Decimal baseline & accuracy distribution
    n_acc = 200 if profile == "quick" else 1000
    acc_sheets = sheets[:n_acc]
    acc_batch = compile_batch(acc_sheets, cals)
    acc_ctx = build_context(acc_batch, val_ord)
    t_fast0 = time.perf_counter_ns()
    acc_fast = price_from_yield(acc_ctx, 0.085)
    acc_risk = risk_from_yield(acc_ctx, 0.085)
    t_fast_s = (time.perf_counter_ns() - t_fast0) / 1e9

    t_dec0 = time.perf_counter_ns()
    price_errs: list[float] = []
    for i, s in enumerate(acc_sheets):
        if acc_ctx.status[i] != OK:
            continue
        ex = price_from_yield_exact(s, val_dt, "0.085", cals)
        price_errs.append(abs(float(acc_fast.clean[i]) - float(ex.clean)))
    t_dec_s = (time.perf_counter_ns() - t_dec0) / 1e9
    speedup_vs_decimal = t_dec_s / max(t_fast_s, 1e-9)
    max_price_err = max(price_errs) if price_errs else 0.0
    _ = acc_risk  # keep risk exercised

    return {
        "profile": profile,
        "env": capture_environment(),
        "b1_price_from_yield": {"n": n_hot, "bonds_per_s": b1_bps, **b1_stats},
        "b2_yield_from_price": {"n": n_hot, "bonds_per_s": b2_bps, **b2_stats},
        "b3_cold_compile": {"n": n_hot, "compile_s": compile_s, "bonds_per_s": n_hot / compile_s},
        "b5_single_bond_latency_ms": {"n": n_lat, "p50_ms": b5_p50, "p99_ms": b5_p99},
        "b7_decimal_baseline": {"n": n_acc, "decimal_s": t_dec_s, "speedup": speedup_vs_decimal},
        "b8_accuracy": {"n": len(price_errs), "max_clean_err": max_price_err},
    }
