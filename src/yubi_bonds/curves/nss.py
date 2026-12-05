"""Nelson-Siegel-Svensson (NSS) parametric yield curve fitting."""

from __future__ import annotations

from datetime import date

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from yubi_bonds.curves.curve import Curve
from yubi_bonds.curves.interpolation import InterpMethod, validate_pillars


def nss_yield(t: NDArray[np.float64], params: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate Nelson-Siegel-Svensson curve at tenors t > 0."""
    b0, b1, b2, b3, tau1, tau2 = params
    x1 = t / tau1
    x2 = t / tau2
    e1 = np.exp(-x1)
    e2 = np.exp(-x2)
    l1 = np.where(x1 > 1e-8, (1.0 - e1) / x1, 1.0 - 0.5 * x1)
    l2 = np.where(x2 > 1e-8, (1.0 - e2) / x2, 1.0 - 0.5 * x2)
    return b0 + b1 * l1 + b2 * (l1 - e1) + b3 * (l2 - e2)


def fit_nss(
    valuation_date: date,
    tenors: list[float] | NDArray[np.float64],
    yields: list[float] | NDArray[np.float64],
) -> tuple[Curve, float]:
    """Fit NSS curve with deterministic bounded least squares; return (Curve, RMSE)."""
    t_arr = np.asarray(tenors, dtype=np.float64)
    y_arr = np.asarray(yields, dtype=np.float64)
    validate_pillars(t_arr, y_arr)

    p0 = np.array([float(y_arr[-1]), float(y_arr[0] - y_arr[-1]), 0.0, 0.0, 1.5, 5.0])
    lb = np.array([-0.2, -0.5, -0.5, -0.5, 0.05, 0.05])
    ub = np.array([0.5, 0.5, 0.5, 0.5, 30.0, 50.0])

    res = least_squares(lambda p: nss_yield(t_arr, p) - y_arr, p0, bounds=(lb, ub))
    fitted_y = nss_yield(t_arr, res.x)
    rmse = float(np.sqrt(np.mean((fitted_y - y_arr) ** 2)))
    curve = Curve.from_zero_rates(
        valuation_date=valuation_date,
        tenors=t_arr,
        zeros=fitted_y,
        method=InterpMethod.NATURAL_CUBIC_ZERO,
    )
    return curve, rmse
