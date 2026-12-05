"""Yield discounting models and batch-invariant sequential accumulation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# Integer codes matching instruments.compile.YIELD_METHOD_TO_CODE
YM_PERIODIC: int = 0
YM_ANNUAL_ACT365: int = 1
YM_CONTINUOUS: int = 2
YM_SIMPLE: int = 3

_EXP_CLIP: float = 500.0


def seq_sum(pv: NDArray[np.float64]) -> NDArray[np.float64]:
    """Accumulate [width, rows] cash-flow values in fixed left-to-right order.

    Padded zero flows add exactly 0.0, guaranteeing width- and batch-invariance (D2).
    """
    acc = np.zeros(pv.shape[1], dtype=np.float64)
    for k in range(pv.shape[0]):
        acc += pv[k]
    return acc


def discount_factors(
    y: NDArray[np.float64],
    tau: NDArray[np.float64],
    t365: NDArray[np.float64],
    freq: NDArray[np.float64],
    ym: NDArray[np.int8],
    included: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Compute discount factors D_k only (fast path for price_from_yield)."""
    df = np.zeros(tau.shape, dtype=np.float64)

    is_per = ym == YM_PERIODIC
    is_ann = ym == YM_ANNUAL_ACT365
    is_cont = ym == YM_CONTINUOUS
    is_simp = ym == YM_SIMPLE

    if np.any(is_per):
        f_sub = np.where(freq[is_per] > 0.0, freq[is_per], 1.0)
        x = np.maximum(y[is_per] / f_sub, -1.0 + 1e-15)
        log_b = np.log1p(x)
        arg = np.clip(-tau[:, is_per] * log_b, -_EXP_CLIP, _EXP_CLIP)
        df[:, is_per] = np.where(included[:, is_per], np.exp(arg), 0.0)

    if np.any(is_ann):
        x = np.maximum(y[is_ann], -1.0 + 1e-15)
        log_b = np.log1p(x)
        arg = np.clip(-t365[:, is_ann] * log_b, -_EXP_CLIP, _EXP_CLIP)
        df[:, is_ann] = np.where(included[:, is_ann], np.exp(arg), 0.0)

    if np.any(is_cont):
        arg = np.clip(-y[is_cont] * t365[:, is_cont], -_EXP_CLIP, _EXP_CLIP)
        df[:, is_cont] = np.where(included[:, is_cont], np.exp(arg), 0.0)

    if np.any(is_simp):
        denom = np.maximum(1.0 + y[is_simp] * t365[:, is_simp], 1e-15)
        df[:, is_simp] = np.where(included[:, is_simp], 1.0 / denom, 0.0)

    return df


def discount_factors_and_first_deriv(
    y: NDArray[np.float64],
    tau: NDArray[np.float64],
    t365: NDArray[np.float64],
    freq: NDArray[np.float64],
    ym: NDArray[np.int8],
    included: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute D_k and dD_k/dy (fast path for Newton yield solver)."""
    df = np.zeros(tau.shape, dtype=np.float64)
    ddf = np.zeros(tau.shape, dtype=np.float64)

    is_per = ym == YM_PERIODIC
    is_ann = ym == YM_ANNUAL_ACT365
    is_cont = ym == YM_CONTINUOUS
    is_simp = ym == YM_SIMPLE

    if np.any(is_per):
        f_sub = np.where(freq[is_per] > 0.0, freq[is_per], 1.0)
        x = np.maximum(y[is_per] / f_sub, -1.0 + 1e-15)
        b = 1.0 + x
        log_b = np.log1p(x)
        t_sub = tau[:, is_per]
        arg = np.clip(-t_sub * log_b, -_EXP_CLIP, _EXP_CLIP)
        d = np.where(included[:, is_per], np.exp(arg), 0.0)
        df[:, is_per] = d
        ddf[:, is_per] = -(t_sub / f_sub) * d / b

    if np.any(is_ann):
        x = np.maximum(y[is_ann], -1.0 + 1e-15)
        b = 1.0 + x
        log_b = np.log1p(x)
        t_sub = t365[:, is_ann]
        arg = np.clip(-t_sub * log_b, -_EXP_CLIP, _EXP_CLIP)
        d = np.where(included[:, is_ann], np.exp(arg), 0.0)
        df[:, is_ann] = d
        ddf[:, is_ann] = -t_sub * d / b

    if np.any(is_cont):
        t_sub = t365[:, is_cont]
        arg = np.clip(-y[is_cont] * t_sub, -_EXP_CLIP, _EXP_CLIP)
        d = np.where(included[:, is_cont], np.exp(arg), 0.0)
        df[:, is_cont] = d
        ddf[:, is_cont] = -t_sub * d

    if np.any(is_simp):
        t_sub = t365[:, is_simp]
        denom = np.maximum(1.0 + y[is_simp] * t_sub, 1e-15)
        d = np.where(included[:, is_simp], 1.0 / denom, 0.0)
        df[:, is_simp] = d
        ddf[:, is_simp] = -t_sub * d * d

    return df, ddf


def discount_factors_and_derivs(
    y: NDArray[np.float64],
    tau: NDArray[np.float64],
    t365: NDArray[np.float64],
    freq: NDArray[np.float64],
    ym: NDArray[np.int8],
    included: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute discount factors D_k, dD_k/dy, and d2D_k/dy2 for shape [width, rows]."""
    width, rows = tau.shape
    df = np.zeros((width, rows), dtype=np.float64)
    ddf = np.zeros((width, rows), dtype=np.float64)
    d2df = np.zeros((width, rows), dtype=np.float64)

    is_per = ym == YM_PERIODIC
    is_ann = ym == YM_ANNUAL_ACT365
    is_cont = ym == YM_CONTINUOUS
    is_simp = ym == YM_SIMPLE

    if np.any(is_per):
        f_sub = np.where(freq[is_per] > 0.0, freq[is_per], 1.0)
        x = np.maximum(y[is_per] / f_sub, -1.0 + 1e-15)
        b = 1.0 + x
        log_b = np.log1p(x)
        t_sub = tau[:, is_per]
        arg = np.clip(-t_sub * log_b, -_EXP_CLIP, _EXP_CLIP)
        d = np.where(included[:, is_per], np.exp(arg), 0.0)
        df[:, is_per] = d
        ddf[:, is_per] = -(t_sub / f_sub) * d / b
        d2df[:, is_per] = (t_sub * (t_sub + 1.0) / (f_sub * f_sub)) * d / (b * b)

    if np.any(is_ann):
        x = np.maximum(y[is_ann], -1.0 + 1e-15)
        b = 1.0 + x
        log_b = np.log1p(x)
        t_sub = t365[:, is_ann]
        arg = np.clip(-t_sub * log_b, -_EXP_CLIP, _EXP_CLIP)
        d = np.where(included[:, is_ann], np.exp(arg), 0.0)
        df[:, is_ann] = d
        ddf[:, is_ann] = -t_sub * d / b
        d2df[:, is_ann] = t_sub * (t_sub + 1.0) * d / (b * b)

    if np.any(is_cont):
        t_sub = t365[:, is_cont]
        arg = np.clip(-y[is_cont] * t_sub, -_EXP_CLIP, _EXP_CLIP)
        d = np.where(included[:, is_cont], np.exp(arg), 0.0)
        df[:, is_cont] = d
        ddf[:, is_cont] = -t_sub * d
        d2df[:, is_cont] = (t_sub * t_sub) * d

    if np.any(is_simp):
        t_sub = t365[:, is_simp]
        denom = np.maximum(1.0 + y[is_simp] * t_sub, 1e-15)
        d = np.where(included[:, is_simp], 1.0 / denom, 0.0)
        df[:, is_simp] = d
        ddf[:, is_simp] = -t_sub * d * d
        d2df[:, is_simp] = 2.0 * (t_sub * t_sub) * d * d * d

    return df, ddf, d2df


def domain_lower_bound(freq: NDArray[np.float64], ym: NDArray[np.int8]) -> NDArray[np.float64]:
    """Return strict lower bound on yield y for each row."""
    bound = np.full(ym.shape, -1e9, dtype=np.float64)
    is_per = ym == YM_PERIODIC
    is_ann = ym == YM_ANNUAL_ACT365
    f_safe = np.where(freq > 0.0, freq, 1.0)
    bound[is_per] = -f_safe[is_per]
    bound[is_ann] = -1.0
    return bound
