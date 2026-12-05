"""Yield-curve interpolation methods with flat zero-rate extrapolation."""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from yubi_bonds.errors import InvalidCurveError


class InterpMethod(StrEnum):
    """Supported curve interpolation schemes."""

    LINEAR_ZERO = "LINEAR_ZERO"
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    NATURAL_CUBIC_ZERO = "NATURAL_CUBIC_ZERO"


def validate_pillars(tenors: NDArray[np.float64], values: NDArray[np.float64]) -> None:
    """Validate strictly increasing positive tenors and finite values."""
    if tenors.ndim != 1 or values.ndim != 1 or tenors.size != values.size:
        raise InvalidCurveError("tenors and values must be 1D arrays of equal length")
    if tenors.size == 0:
        raise InvalidCurveError("Curve must have at least one pillar")
    if np.any(tenors <= 0.0) or not np.all(np.isfinite(tenors)):
        raise InvalidCurveError("Curve tenors must be finite and strictly positive")
    if np.any(np.diff(tenors) <= 0.0):
        raise InvalidCurveError("Curve tenors must be strictly increasing (no duplicates)")
    if not np.all(np.isfinite(values)):
        raise InvalidCurveError("Curve values must be finite")


def interp_zero_and_df(
    t: NDArray[np.float64],
    tenors: NDArray[np.float64],
    zeros: NDArray[np.float64],
    log_dfs: NDArray[np.float64],
    method: InterpMethod,
    spline: CubicSpline | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate zero rates and discount factors at tenors t >= 0."""
    t_arr = np.asarray(t, dtype=np.float64)
    scalar = t_arr.ndim == 0
    t_1d = np.atleast_1d(t_arr)

    zero_out = np.empty_like(t_1d, dtype=np.float64)
    df_out = np.empty_like(t_1d, dtype=np.float64)

    is_zero = t_1d <= 0.0
    pos = ~is_zero

    if np.any(is_zero):
        zero_out[is_zero] = zeros[0]
        df_out[is_zero] = 1.0

    if np.any(pos):
        tp = t_1d[pos]
        if method == InterpMethod.LINEAR_ZERO:
            zp = np.interp(tp, tenors, zeros)
            lp = -zp * tp
        elif method == InterpMethod.LOG_LINEAR_DF:
            # Flat zero-rate extrapolation outside pillars; log-linear DF inside
            lp = np.empty_like(tp)
            low = tp < tenors[0]
            high = tp > tenors[-1]
            mid = ~(low | high)
            if np.any(low):
                lp[low] = -zeros[0] * tp[low]
            if np.any(high):
                lp[high] = -zeros[-1] * tp[high]
            if np.any(mid):
                lp[mid] = np.interp(tp[mid], tenors, log_dfs)
            zp = -lp / tp
        elif method == InterpMethod.NATURAL_CUBIC_ZERO:
            cs = spline if spline is not None else CubicSpline(tenors, zeros, bc_type="natural")
            zp = np.empty_like(tp)
            low = tp < tenors[0]
            high = tp > tenors[-1]
            mid = ~(low | high)
            if np.any(low):
                zp[low] = zeros[0]
            if np.any(high):
                zp[high] = zeros[-1]
            if np.any(mid):
                zp[mid] = cs(tp[mid])
            lp = -zp * tp
        else:
            raise InvalidCurveError(f"Unsupported interpolation method: {method}")

        zero_out[pos] = zp
        df_out[pos] = np.exp(np.clip(lp, -500.0, 500.0))

    if scalar:
        return zero_out[0], df_out[0]
    return zero_out, df_out
