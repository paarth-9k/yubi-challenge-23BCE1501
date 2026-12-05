"""Z-spread, G-spread, and curve-based mark-to-market pricing."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from yubi_bonds.curves.curve import Curve
from yubi_bonds.pricing.context import SettlementContext
from yubi_bonds.pricing.risk import PriceResult, SolveResult
from yubi_bonds.pricing.yieldmodels import seq_sum
from yubi_bonds.status import ERR_INFEASIBLE_PRICE, ERR_NO_CONVERGENCE, OK


def price_on_curve(
    ctx: SettlementContext,
    curve: Curve,
    spread_s: float | NDArray[np.float64] = 0.0,
) -> PriceResult:
    """Compute PV = sum CF_k * DF(t_k) * exp(-s * t_k) with bond-specific spread s."""
    n_rows = ctx.batch.n_rows
    s_arr = (
        np.full(n_rows, float(spread_s), dtype=np.float64)
        if isinstance(spread_s, (int, float, np.floating, np.integer))
        else np.asarray(spread_s, dtype=np.float64)
    )
    dfs = np.asarray(curve.df(ctx.t365), dtype=np.float64)
    exp_s = np.exp(np.clip(-s_arr[None, :] * ctx.t365, -500.0, 500.0))
    pv = np.where(ctx.included, ctx.cf * dfs * exp_s, 0.0)
    dirty = seq_sum(pv)
    accrued = ctx.accrued.copy()
    clean = dirty - accrued
    status = ctx.status.copy()
    bad = status != OK
    if np.any(bad):
        dirty[bad] = np.nan
        clean[bad] = np.nan
        accrued[bad] = np.nan
    return PriceResult(dirty=dirty, clean=clean, accrued=accrued, status=status)


def z_spread(
    ctx: SettlementContext,
    curve: Curve,
    dirty_target: float | NDArray[np.float64],
) -> SolveResult:
    """Solve Z-spread z (in decimals; multiply by 10000 for bps) via Newton."""
    n_rows = ctx.batch.n_rows
    target = (
        np.full(n_rows, float(dirty_target), dtype=np.float64)
        if isinstance(dirty_target, (int, float, np.floating, np.integer))
        else np.asarray(dirty_target, dtype=np.float64)
    )
    status = ctx.status.copy()
    messages = list(ctx.messages)
    infeasible = (status == OK) & ((target <= 0.0) | ~np.isfinite(target))
    if np.any(infeasible):
        status[infeasible] = int(ERR_INFEASIBLE_PRICE)
        for idx in np.flatnonzero(infeasible):
            messages[int(idx)] = "Dirty target must be positive and finite"

    dfs = np.asarray(curve.df(ctx.t365), dtype=np.float64)
    base_cf = np.where(ctx.included, ctx.cf * dfs, 0.0)

    z = np.zeros(n_rows, dtype=np.float64)
    iters = np.zeros(n_rows, dtype=np.int32)
    converged = status != OK

    for it in range(1, 61):
        if np.all(converged):
            break
        exp_z = np.exp(np.clip(-z[None, :] * ctx.t365, -500.0, 500.0))
        pv = seq_sum(base_cf * exp_z)
        g = pv - target
        gp = seq_sum(-ctx.t365 * base_cf * exp_z)
        tol_g = 1e-13 * np.maximum(target, 1.0)
        converged |= (~converged) & (np.abs(g) <= tol_g)
        todo = ~converged
        if not np.any(todo):
            break
        safe_gp = np.where((gp != 0.0) & np.isfinite(gp), gp, -1.0)
        z_next = np.clip(z - g / safe_gp, -0.5, 5.0)
        step = np.abs(z_next - z)
        z = np.where(todo, z_next, z)
        iters[todo] = it
        converged |= todo & (step <= 1e-14 * np.maximum(1.0, np.abs(z_next)))

    for idx in np.flatnonzero((status == OK) & ~converged):
        status[int(idx)] = int(ERR_NO_CONVERGENCE)
        messages[int(idx)] = "Z-spread solver failed to converge"
        z[int(idx)] = np.nan

    return SolveResult(yield_val=z, iters=iters, status=status, messages=tuple(messages))


def g_spread(
    ytm: float | NDArray[np.float64],
    maturity_years: float | NDArray[np.float64],
    benchmark_tenors: NDArray[np.float64],
    benchmark_par_yields: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute G-spread in decimals (bond YTM - interpolated benchmark par yield)."""
    y_arr = np.asarray(ytm, dtype=np.float64)
    m_arr = np.asarray(maturity_years, dtype=np.float64)
    bench = np.interp(m_arr, benchmark_tenors, benchmark_par_yields)
    return y_arr - bench
