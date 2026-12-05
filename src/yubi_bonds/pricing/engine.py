"""Hot-path vectorised pricing, analytic risk, and Newton yield solver.

This module MUST NOT import ``pricing.reference``; the two engines are independent.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from yubi_bonds.pricing.context import SettlementContext
from yubi_bonds.pricing.risk import PriceResult, RiskResult, SolveResult
from yubi_bonds.pricing.yieldmodels import (
    YM_ANNUAL_ACT365,
    YM_PERIODIC,
    discount_factors,
    discount_factors_and_derivs,
    discount_factors_and_first_deriv,
    domain_lower_bound,
    seq_sum,
)
from yubi_bonds.status import (
    ERR_INFEASIBLE_PRICE,
    ERR_NO_CONVERGENCE,
    OK,
    WARN_EXTREME_YIELD,
)


def _as_row_array(val: float | NDArray[np.float64], n_rows: int) -> NDArray[np.float64]:
    if isinstance(val, (int, float, np.floating, np.integer)):
        return np.full(n_rows, float(val), dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape != (n_rows,):
        raise ValueError(f"Expected array of shape ({n_rows},), got {arr.shape}")
    return arr


def price_from_yield(
    ctx: SettlementContext,
    y: float | NDArray[np.float64],
) -> PriceResult:
    """Compute dirty, clean, and accrued price per 100 face from yield."""
    n_rows = ctx.batch.n_rows
    y_arr = _as_row_array(y, n_rows)
    freq_f = ctx.batch.frequency.astype(np.float64)
    ym = ctx.batch.yield_method

    df = discount_factors(
        y_arr, ctx.tau, ctx.t365, freq_f, ym, ctx.included
    )
    dirty = seq_sum(ctx.cf * df)
    accrued = ctx.accrued.copy()
    clean = dirty - accrued

    status = ctx.status.copy()
    bad = status != OK
    if np.any(bad):
        dirty[bad] = np.nan
        clean[bad] = np.nan
        accrued[bad] = np.nan

    return PriceResult(dirty=dirty, clean=clean, accrued=accrued, status=status)


def risk_from_yield(
    ctx: SettlementContext,
    y: float | NDArray[np.float64],
) -> RiskResult:
    """Compute analytic Macaulay duration, modified duration, DV01, and convexity."""
    n_rows = ctx.batch.n_rows
    y_arr = _as_row_array(y, n_rows)
    freq_f = ctx.batch.frequency.astype(np.float64)
    ym = ctx.batch.yield_method

    df, ddf, d2df = discount_factors_and_derivs(
        y_arr, ctx.tau, ctx.t365, freq_f, ym, ctx.included
    )
    dirty = seq_sum(ctx.cf * df)
    dp_dy = seq_sum(ctx.cf * ddf)
    d2p_dy2 = seq_sum(ctx.cf * d2df)

    valid = (ctx.status == OK) & (dirty > 0.0) & np.isfinite(dirty)
    safe_dirty = np.where(valid, dirty, 1.0)
    dmod = np.where(valid, -dp_dy / safe_dirty, np.nan)
    conv = np.where(valid, d2p_dy2 / safe_dirty, np.nan)
    dv01 = np.where(valid, -dp_dy * 0.0001, np.nan)

    f_safe = np.where(freq_f > 0.0, freq_f, 1.0)
    mac_factor = np.ones(n_rows, dtype=np.float64)
    is_per = ym == YM_PERIODIC
    is_ann = ym == YM_ANNUAL_ACT365
    mac_factor[is_per] = 1.0 + y_arr[is_per] / f_safe[is_per]
    mac_factor[is_ann] = 1.0 + y_arr[is_ann]
    dmac = dmod * mac_factor

    status = ctx.status.copy()
    bad = ~valid
    if np.any(bad):
        dmod[bad] = np.nan
        dmac[bad] = np.nan
        dv01[bad] = np.nan
        conv[bad] = np.nan

    return RiskResult(
        macaulay=dmac,
        modified=dmod,
        dv01=dv01,
        convexity=conv,
        status=status,
    )


def _eval_g_and_gp_sub(
    ctx: SettlementContext,
    y_sub: NDArray[np.float64],
    dirty_sub: NDArray[np.float64],
    freq_sub: NDArray[np.float64],
    cols: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    df, ddf = discount_factors_and_first_deriv(
        y_sub,
        ctx.tau[:, cols],
        ctx.t365[:, cols],
        freq_sub,
        ctx.batch.yield_method[cols],
        ctx.included[:, cols],
    )
    cf_sub = ctx.cf[:, cols]
    p = seq_sum(cf_sub * df)
    gp = seq_sum(cf_sub * ddf)
    return p - dirty_sub, gp


def _eval_g_and_gp(
    ctx: SettlementContext,
    y: NDArray[np.float64],
    dirty_target: NDArray[np.float64],
    freq_f: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    df, ddf = discount_factors_and_first_deriv(
        y, ctx.tau, ctx.t365, freq_f, ctx.batch.yield_method, ctx.included
    )
    p = seq_sum(ctx.cf * df)
    gp = seq_sum(ctx.cf * ddf)
    return p - dirty_target, gp


def yield_from_price(
    ctx: SettlementContext,
    target: float | NDArray[np.float64],
    kind: str = "clean",
) -> SolveResult:
    """Solve yield from clean or dirty price using safeguarded Newton + bisection."""
    if kind not in ("clean", "dirty"):
        raise ValueError(f"kind must be 'clean' or 'dirty', got '{kind}'")

    n_rows = ctx.batch.n_rows
    target_arr = _as_row_array(target, n_rows)
    dirty_target = target_arr + ctx.accrued if kind == "clean" else target_arr.copy()

    status = ctx.status.copy()
    messages = list(ctx.messages)
    freq_f = ctx.batch.frequency.astype(np.float64)
    ym = ctx.batch.yield_method
    f_safe = np.where(freq_f > 0.0, freq_f, 1.0)
    bound = domain_lower_bound(freq_f, ym)

    # Validate target > 0 and finite
    infeasible = (status == OK) & ((dirty_target <= 0.0) | ~np.isfinite(dirty_target))
    if np.any(infeasible):
        status[infeasible] = int(ERR_INFEASIBLE_PRICE)
        for idx in np.flatnonzero(infeasible):
            messages[int(idx)] = "Dirty price target must be positive and finite"

    active = status == OK
    y = np.clip(ctx.current_rate, -0.5 * f_safe, 5.0)
    y = np.maximum(y, bound + 1e-6)
    iters = np.zeros(n_rows, dtype=np.int32)
    converged = ~active

    for it in range(1, 61):
        todo_idx = np.flatnonzero(~converged)
        if todo_idx.size == 0:
            break
        if todo_idx.size * 2 < n_rows:
            g_sub, gp_sub = _eval_g_and_gp_sub(
                ctx, y[todo_idx], dirty_target[todo_idx], freq_f[todo_idx], todo_idx
            )
            tol_g = 1e-13 * np.maximum(dirty_target[todo_idx], 1.0)
            done_sub = np.abs(g_sub) <= tol_g
            if np.any(done_sub):
                converged[todo_idx[done_sub]] = True
                todo_idx = todo_idx[~done_sub]
                if todo_idx.size == 0:
                    break
                g_sub = g_sub[~done_sub]
                gp_sub = gp_sub[~done_sub]
            safe_gp = np.where((gp_sub != 0.0) & np.isfinite(gp_sub), gp_sub, -1.0)
            y_cur = y[todo_idx]
            b_sub = bound[todo_idx]
            y_cand = y_cur - g_sub / safe_gp
            y_next = np.where(y_cand <= b_sub, 0.5 * (y_cur + b_sub), y_cand)
            step = np.abs(y_next - y_cur)
            tol_y = 1e-14 * np.maximum(1.0, np.abs(y_next))
            y[todo_idx] = y_next
            iters[todo_idx] = it
            converged[todo_idx] |= step <= tol_y
        else:
            g, gp = _eval_g_and_gp(ctx, y, dirty_target, freq_f)
            tol_g = 1e-13 * np.maximum(dirty_target, 1.0)
            converged |= (~converged) & (np.abs(g) <= tol_g)
            todo = ~converged
            if not np.any(todo):
                break
            safe_gp = np.where((gp != 0.0) & np.isfinite(gp), gp, -1.0)
            y_cand = y - g / safe_gp
            below = y_cand <= bound
            y_next = np.where(below, 0.5 * (y + bound), y_cand)
            step = np.abs(y_next - y)
            tol_y = 1e-14 * np.maximum(1.0, np.abs(y_next))
            y = np.where(todo, y_next, y)
            iters[todo] = it
            converged |= todo & (step <= tol_y)

    # Safeguarded bisection fallback for any non-converged active rows
    fallback_idxs = np.flatnonzero(active & ~converged)
    if fallback_idxs.size > 0:
        lo = np.maximum(bound[fallback_idxs] + 1e-12, -0.999999)
        hi = np.full(fallback_idxs.size, 10.0, dtype=np.float64)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            y_probe = y.copy()
            y_probe[fallback_idxs] = mid
            g_probe, _ = _eval_g_and_gp(ctx, y_probe, dirty_target, freq_f)
            g_sub = g_probe[fallback_idxs]
            go_right = g_sub > 0.0
            lo = np.where(go_right, mid, lo)
            hi = np.where(go_right, hi, mid)
            if np.all((hi - lo) <= 1e-14 * np.maximum(1.0, np.abs(mid))):
                y[fallback_idxs] = mid
                converged[fallback_idxs] = True
                break
        still_bad = fallback_idxs[~converged[fallback_idxs]]
        for idx in still_bad:
            status[int(idx)] = int(ERR_NO_CONVERGENCE)
            messages[int(idx)] = "Yield solver failed to converge"
            y[int(idx)] = np.nan

    extreme = (status == OK) & ((y < -0.5 * f_safe) | (y > 10.0))
    if np.any(extreme):
        status[extreme] = int(WARN_EXTREME_YIELD)
        for idx in np.flatnonzero(extreme):
            messages[int(idx)] = "Yield outside [-0.5*f, 10]"

    bad = status >= int(ERR_INFEASIBLE_PRICE)
    bad |= status == int(ERR_INFEASIBLE_PRICE)
    err_mask = (status != OK) & (status != int(WARN_EXTREME_YIELD))
    if np.any(err_mask):
        y[err_mask] = np.nan

    return SolveResult(
        yield_val=y,
        iters=iters,
        status=status,
        messages=tuple(messages),
    )
