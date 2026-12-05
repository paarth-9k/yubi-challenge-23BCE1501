"""Zero/discount yield curve representation."""

from __future__ import annotations

from datetime import date

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from yubi_bonds.curves.interpolation import InterpMethod, interp_zero_and_df, validate_pillars
from yubi_bonds.errors import InvalidCurveError


class Curve:
    """Deterministic zero-rate / discount-factor curve."""

    def __init__(
        self,
        valuation_date: date,
        tenors: NDArray[np.float64],
        zeros: NDArray[np.float64],
        method: InterpMethod = InterpMethod.LOG_LINEAR_DF,
    ) -> None:
        t_arr = np.asarray(tenors, dtype=np.float64)
        z_arr = np.asarray(zeros, dtype=np.float64)
        validate_pillars(t_arr, z_arr)
        self.valuation_date = valuation_date
        self.tenors = t_arr
        self.zeros = z_arr
        self.log_dfs = -z_arr * t_arr
        self.method = method
        self._spline: CubicSpline | None = (
            CubicSpline(t_arr, z_arr, bc_type="natural")
            if (method == InterpMethod.NATURAL_CUBIC_ZERO and t_arr.size >= 2)
            else None
        )

    @classmethod
    def from_zero_rates(
        cls,
        valuation_date: date,
        tenors: list[float] | NDArray[np.float64],
        zeros: list[float] | NDArray[np.float64],
        method: InterpMethod = InterpMethod.LOG_LINEAR_DF,
    ) -> Curve:
        """Construct a Curve from pillar tenors (years) and zero rates."""
        return cls(
            valuation_date=valuation_date,
            tenors=np.asarray(tenors, dtype=np.float64),
            zeros=np.asarray(zeros, dtype=np.float64),
            method=method,
        )

    def df(self, t: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        """Return discount factor DF(t) with DF(0) = 1.0."""
        _, dfs = interp_zero_and_df(
            np.asarray(t, dtype=np.float64),
            self.tenors,
            self.zeros,
            self.log_dfs,
            self.method,
            self._spline,
        )
        return float(dfs) if np.ndim(t) == 0 else dfs

    def zero(self, t: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        """Return continuously compounded zero rate at tenor t."""
        zs, _ = interp_zero_and_df(
            np.asarray(t, dtype=np.float64),
            self.tenors,
            self.zeros,
            self.log_dfs,
            self.method,
            self._spline,
        )
        return float(zs) if np.ndim(t) == 0 else zs

    def forward(self, t1: float, t2: float) -> float:
        """Return continuously compounded forward rate on [t1, t2]."""
        if t2 <= t1:
            raise InvalidCurveError("Forward end tenor t2 must exceed t1")
        df1 = float(self.df(t1))
        df2 = float(self.df(t2))
        return float((np.log(df1) - np.log(df2)) / (t2 - t1))
