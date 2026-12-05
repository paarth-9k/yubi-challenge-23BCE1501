"""INV-12: Demand elasticity recovery, chain rule, and clearing-yield monotonicity."""

from __future__ import annotations

import numpy as np

from yubi_bonds.demand.bookbuild import clearing_yield
from yubi_bonds.demand.elasticity import elasticity, fit_demand, pava_non_decreasing


def test_inv_12_elasticity_and_bookbuild() -> None:
    # Synthesise order book with known constant elasticity eps_true = -3.0 on Q(P) = c * P^eps
    eps_true = -3.0
    prices = np.linspace(95.0, 105.0, 25)
    # Yield proxy decreasing in price
    yields = 2.0 * ((100.0 / prices) ** 0.1 - 1.0)
    # Cumulative Q(P) = 1e8 * (P/100)^(-3.0), so incremental bids at each yield step
    order = np.argsort(yields)
    y_sorted = yields[order]
    p_sorted = prices[order]
    q_cum = 1e8 * ((p_sorted / 100.0) ** eps_true)
    q_inc = np.empty_like(q_cum)
    q_inc[0] = q_cum[0]
    q_inc[1:] = np.maximum(np.diff(q_cum), 1e4)

    bids = [
        {"yield": float(y_sorted[i]), "price": float(p_sorted[i]), "quantity": float(q_inc[i])}
        for i in range(len(y_sorted))
    ]
    fit_m1 = fit_demand(bids, model="constant", seed=42)
    assert fit_m1.ci_low <= eps_true <= fit_m1.ci_high

    # PAVA cumulative demand monotone non-decreasing
    fit_m2 = fit_demand(bids, model="isotonic", seed=42)
    assert np.all(np.diff(fit_m2.cum_demand) >= -1e-12)

    # Chain rule consistency
    el = elasticity(fit_m1, at_price=100.0, at_yield=0.08, modified_duration=4.5, at_price_2=101.0)
    assert el.yield_elasticity_qy is not None
    assert abs(el.yield_elasticity_qy - el.point_elasticity_qp * (-4.5 * 0.08)) < 1e-12
    assert el.arc_elasticity_qp is not None

    # Clearing yield monotone non-decreasing in target raise
    t1 = clearing_yield(fit_m2, target_quantity=5e7)
    t2 = clearing_yield(fit_m2, target_quantity=9e7)
    assert t1.cleared and t2.cleared
    assert t2.clearing_yield >= t1.clearing_yield


def test_pava_unit() -> None:
    raw = np.array([1.0, 3.0, 2.0, 4.0, 3.5])
    iso = pava_non_decreasing(raw)
    assert np.all(np.diff(iso) >= 0.0)
    assert np.allclose(iso, [1.0, 2.5, 2.5, 3.75, 3.75])
