"""INV-10: Curve properties and par-yield bootstrap repricing."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from yubi_bonds.curves.bootstrap import bootstrap_par
from yubi_bonds.curves.curve import Curve
from yubi_bonds.curves.interpolation import InterpMethod
from yubi_bonds.errors import InvalidCurveError


@pytest.mark.parametrize("method", list(InterpMethod))
def test_inv_10_curve_and_bootstrap(method: InterpMethod) -> None:
    val_dt = date(2026, 12, 4)
    tenors = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
    par_yields = [0.065, 0.067, 0.069, 0.071, 0.073, 0.075]

    curve = bootstrap_par(val_dt, tenors, par_yields, method=method, freq=2)
    assert curve.df(0.0) == 1.0

    # Passes through pillars
    for t, z in zip(curve.tenors, curve.zeros, strict=True):
        assert abs(float(curve.zero(float(t))) - float(z)) < 1e-12

    # Reprices every par benchmark to 1.0 within 1e-10
    dt = 0.5
    for t_mat, c_rate in zip(tenors, par_yields, strict=True):
        n_steps = max(1, round(t_mat / dt))
        pay_times = [min(t_mat, (k + 1) * dt) for k in range(n_steps)]
        pay_times[-1] = t_mat
        acc_dts = [pay_times[0]] + [
            pay_times[k] - pay_times[k - 1] for k in range(1, len(pay_times))
        ]
        dfs = curve.df(np.array(pay_times, dtype=np.float64))
        pv = sum(c_rate * acc_dts[k] * float(dfs[k]) for k in range(len(pay_times)))
        pv += float(dfs[-1])
        assert abs(pv - 1.0) < 1e-10

    # DF non-increasing on positive curve
    grid = np.linspace(0.0, 12.0, 100)
    dfs_grid = np.asarray(curve.df(grid), dtype=np.float64)
    assert np.all(np.diff(dfs_grid) <= 1e-12)


def test_duplicate_tenors_rejected() -> None:
    with pytest.raises(InvalidCurveError):
        Curve.from_zero_rates(date(2026, 12, 4), [1.0, 1.0, 2.0], [0.06, 0.07, 0.08])
