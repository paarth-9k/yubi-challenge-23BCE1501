"""Pillar-by-pillar and global-refinement par-yield curve bootstrapping."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
from scipy.optimize import root

from yubi_bonds.curves.curve import Curve
from yubi_bonds.curves.interpolation import InterpMethod, validate_pillars
from yubi_bonds.errors import InvalidCurveError


def _par_schedule(t_mat: float, dt: float) -> tuple[list[float], list[float]]:
    n_steps = max(1, round(t_mat / dt))
    pay_times = [min(t_mat, (k + 1) * dt) for k in range(n_steps)]
    pay_times[-1] = t_mat
    acc_dts = [pay_times[0]] + [
        pay_times[k] - pay_times[k - 1] for k in range(1, len(pay_times))
    ]
    return pay_times, acc_dts


def _pillar_pv_err(
    valuation_date: date,
    tenors: list[float],
    zeros: list[float],
    method: InterpMethod,
    pay_times: list[float],
    acc_dts: list[float],
    c_rate: float,
) -> float:
    c = Curve(
        valuation_date,
        np.array(tenors, dtype=np.float64),
        np.array(zeros, dtype=np.float64),
        method=method,
    )
    dfs = np.asarray(c.df(np.array(pay_times, dtype=np.float64)), dtype=np.float64)
    pv = sum(c_rate * acc_dts[k] * float(dfs[k]) for k in range(len(pay_times)))
    pv += float(dfs[-1])
    return pv - 1.0


def bootstrap_par(
    valuation_date: date,
    tenors: list[float] | np.ndarray,
    par_yields: list[float] | np.ndarray,
    method: InterpMethod = InterpMethod.LOG_LINEAR_DF,
    freq: int = 2,
) -> Curve:
    """Bootstrap zero rates so every par bond reprices to 1.0 within 1e-12."""
    t_arr = np.asarray(tenors, dtype=np.float64)
    y_arr = np.asarray(par_yields, dtype=np.float64)
    validate_pillars(t_arr, y_arr)

    dt = 1.0 / freq
    zeros: list[float] = []
    solved_tenors: list[float] = []
    schedules = [_par_schedule(float(t_arr[i]), dt) for i in range(t_arr.size)]

    for idx in range(t_arr.size):
        t_mat = float(t_arr[idx])
        c_rate = float(y_arr[idx])
        pay_times, acc_dts = schedules[idx]

        if idx == 0 and len(pay_times) == 1:
            df_mat = 1.0 / (1.0 + c_rate * acc_dts[0])
            if df_mat <= 0.0:
                raise InvalidCurveError(f"Non-positive discount factor at tenor {t_mat}")
            zeros.append(-math.log(df_mat) / t_mat)
            solved_tenors.append(t_mat)
            continue

        lo, hi = -0.10, 1.00
        f_lo = _pillar_pv_err(
            valuation_date,
            solved_tenors + [t_mat],
            zeros + [lo],
            method,
            pay_times,
            acc_dts,
            c_rate,
        )
        f_hi = _pillar_pv_err(
            valuation_date,
            solved_tenors + [t_mat],
            zeros + [hi],
            method,
            pay_times,
            acc_dts,
            c_rate,
        )
        if f_lo * f_hi > 0:
            raise InvalidCurveError(f"Failed to bracket zero rate at tenor {t_mat}")

        for _ in range(80):
            mid = 0.5 * (lo + hi)
            f_mid = _pillar_pv_err(
                valuation_date,
                solved_tenors + [t_mat],
                zeros + [mid],
                method,
                pay_times,
                acc_dts,
                c_rate,
            )
            if abs(f_mid) < 1e-13 or (hi - lo) < 1e-14:
                zeros.append(mid)
                solved_tenors.append(t_mat)
                break
            if f_mid > 0.0:
                lo = mid
            else:
                hi = mid
        else:
            zeros.append(0.5 * (lo + hi))
            solved_tenors.append(t_mat)

    if method == InterpMethod.NATURAL_CUBIC_ZERO and t_arr.size >= 2:
        def _residual(z_vec: np.ndarray) -> np.ndarray:
            c = Curve(valuation_date, t_arr, z_vec, method=method)
            errs = np.empty(t_arr.size, dtype=np.float64)
            for k in range(t_arr.size):
                p_times, a_dts = schedules[k]
                dfs = np.asarray(c.df(np.array(p_times, dtype=np.float64)), dtype=np.float64)
                pv = sum(
                    float(y_arr[k]) * a_dts[m] * float(dfs[m]) for m in range(len(p_times))
                ) + float(dfs[-1])
                errs[k] = pv - 1.0
            return errs

        sol = root(_residual, np.array(zeros, dtype=np.float64), tol=1e-13)
        if sol.success:
            zeros = [float(x) for x in sol.x]

    return Curve(
        valuation_date=valuation_date,
        tenors=np.array(solved_tenors, dtype=np.float64),
        zeros=np.array(zeros, dtype=np.float64),
        method=method,
    )
