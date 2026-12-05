"""Issuer book-building clearing-yield solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from yubi_bonds.demand.elasticity import DemandFit, elasticity


@dataclass(frozen=True)
class BookBuildResult:
    target_quantity: float
    clearing_yield: float
    implied_price: float
    total_demand: float
    oversubscription: float
    elasticity_qp: float
    cleared: bool


def clearing_yield(fit: DemandFit, target_quantity: float) -> BookBuildResult:
    """Find smallest yield y* with Q(y*) >= target_quantity."""
    if target_quantity <= 0:
        raise ValueError("target_quantity must be positive")
    total_demand = float(fit.cum_demand[-1])
    if total_demand < target_quantity:
        y_star = float(fit.yields[-1])
        p_star = float(fit.prices[-1])
        el = elasticity(fit, p_star)
        return BookBuildResult(
            target_quantity=target_quantity,
            clearing_yield=y_star,
            implied_price=p_star,
            total_demand=total_demand,
            oversubscription=total_demand / target_quantity,
            elasticity_qp=el.point_elasticity_qp,
            cleared=False,
        )

    if fit.model == "isotonic":
        # Exact piecewise-linear inversion on (yields, cum_demand)
        idx = int(np.searchsorted(fit.cum_demand, target_quantity, side="left"))
        if idx == 0:
            y_star = float(fit.yields[0])
        else:
            q0 = float(fit.cum_demand[idx - 1])
            q1 = float(fit.cum_demand[idx])
            y0 = float(fit.yields[idx - 1])
            y1 = float(fit.yields[idx])
            if q1 > q0:
                frac = (target_quantity - q0) / (q1 - q0)
                y_star = y0 + frac * (y1 - y0)
            else:
                y_star = y1
    else:
        lo, hi = float(fit.yields[0]), float(fit.yields[-1])
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if fit.demand_at_yield(mid) >= target_quantity:
                hi = mid
            else:
                lo = mid
        y_star = hi

    p_star = float(np.interp(y_star, fit.yields, fit.prices))
    el = elasticity(fit, p_star)
    return BookBuildResult(
        target_quantity=target_quantity,
        clearing_yield=y_star,
        implied_price=p_star,
        total_demand=total_demand,
        oversubscription=total_demand / target_quantity,
        elasticity_qp=el.point_elasticity_qp,
        cleared=True,
    )
