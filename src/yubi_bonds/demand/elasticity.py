"""Demand-curve fitting, PAVA isotonic regression, and elasticity estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


def pava_non_decreasing(
    values: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Pool-Adjacent-Violators Algorithm (in-house) for non-decreasing isotonic fit."""
    n = values.size
    if n == 0:
        return values.copy()
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    blocks: list[list[float]] = []  # [weighted_sum, total_weight, count]
    for i in range(n):
        blocks.append([float(values[i] * w[i]), float(w[i]), 1.0])
        while len(blocks) >= 2:
            prev = blocks[-2]
            curr = blocks[-1]
            if (prev[0] / prev[1]) > (curr[0] / curr[1]):
                prev[0] += curr[0]
                prev[1] += curr[1]
                prev[2] += curr[2]
                blocks.pop()
            else:
                break
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s, wt, cnt in blocks:
        c_int = int(cnt)
        out[pos : pos + c_int] = s / wt
        pos += c_int
    return out


@dataclass(frozen=True)
class DemandFit:
    """Fitted order-book demand curve (M1 constant-elasticity or M2 isotonic)."""

    model: str
    yields: NDArray[np.float64]
    prices: NDArray[np.float64]
    cum_demand: NDArray[np.float64]
    ols_intercept: float
    ols_elasticity: float
    se_hc1: float
    ci_low: float
    ci_high: float

    def demand_at_yield(self, y: float) -> float:
        """Evaluate cumulative demand Q(y) (non-decreasing in y)."""
        if self.model == "constant":
            # Approximate price via linear interp of (yields, prices)
            p = float(np.interp(y, self.yields, self.prices))
            return float(np.exp(self.ols_intercept + self.ols_elasticity * np.log(max(p, 1e-9))))
        return float(np.interp(y, self.yields, self.cum_demand))

    def demand_at_price(self, p: float) -> float:
        """Evaluate cumulative demand Q(P) (non-increasing in P)."""
        if self.model == "constant":
            return float(np.exp(self.ols_intercept + self.ols_elasticity * np.log(max(p, 1e-9))))
        # prices are decreasing as yields increase -> reverse for np.interp
        return float(np.interp(p, self.prices[::-1], self.cum_demand[::-1]))


@dataclass(frozen=True)
class ElasticityResult:
    point_elasticity_qp: float
    arc_elasticity_qp: float | None
    yield_elasticity_qy: float | None
    ci_low: float
    ci_high: float
    unit_elastic_price: float | None


def _default_price_from_yield(y: float) -> float:
    # Simple clean proxy if no bond term sheet is supplied: 5Y 8% par-ish approximation
    return 100.0 / ((1.0 + y / 2.0) ** 10.0)


def fit_demand(
    bids: list[dict[str, Any]],
    model: str = "isotonic",
    seed: int = 20261205,
) -> DemandFit:
    """Fit cumulative demand curve from order-book bids ({yield or price, quantity})."""
    if not bids:
        raise ValueError("Order book bids cannot be empty")
    if model not in ("isotonic", "constant"):
        raise ValueError(f"Unsupported demand model '{model}'")

    ys: list[float] = []
    ps: list[float] = []
    qs: list[float] = []
    for b in bids:
        q = float(b["quantity"])
        if q <= 0:
            continue
        if "yield" in b and b["yield"] is not None:
            yv = float(b["yield"])
            pv = float(b["price"]) if b.get("price") is not None else _default_price_from_yield(yv)
        elif "price" in b and b["price"] is not None:
            pv = float(b["price"])
            yv = max(-0.05, 2.0 * ((100.0 / max(pv, 1e-6)) ** 0.1 - 1.0))
        else:
            raise ValueError("Each bid must contain 'yield' or 'price'")
        ys.append(yv)
        ps.append(pv)
        qs.append(q)

    order = np.argsort(ys, kind="mergesort")
    y_sorted = np.array(ys, dtype=np.float64)[order]
    p_sorted = np.array(ps, dtype=np.float64)[order]
    q_sorted = np.array(qs, dtype=np.float64)[order]

    # Aggregate identical yields
    uniq_y, inv = np.unique(y_sorted, return_inverse=True)
    agg_q = np.zeros(uniq_y.size, dtype=np.float64)
    agg_p = np.zeros(uniq_y.size, dtype=np.float64)
    for idx in range(y_sorted.size):
        g = inv[idx]
        agg_q[g] += q_sorted[idx]
        agg_p[g] = p_sorted[idx]

    cum_q = np.cumsum(agg_q)
    iso_q = pava_non_decreasing(cum_q)

    # M1 OLS: ln Q = a + eps * ln P
    ln_p = np.log(np.maximum(agg_p, 1e-9))
    ln_q = np.log(np.maximum(iso_q, 1e-9))
    n = ln_p.size
    if n >= 2 and np.std(ln_p) > 0:
        x_mean = float(np.mean(ln_p))
        y_mean = float(np.mean(ln_q))
        dx = ln_p - x_mean
        dy = ln_q - y_mean
        denom = float(np.sum(dx * dx))
        eps = float(np.sum(dx * dy) / denom)
        a_int = y_mean - eps * x_mean
        resid = ln_q - (a_int + eps * ln_p)
        hc1_scale = n / max(n - 2, 1)
        var_eps = hc1_scale * float(np.sum((dx * resid) ** 2)) / (denom * denom)
        se_hc1 = float(np.sqrt(max(var_eps, 0.0)))

        # 1,000-resample paired bootstrap with fixed PCG64 seed
        rng = np.random.Generator(np.random.PCG64(seed))
        boot_eps = np.empty(1000, dtype=np.float64)
        for b_i in range(1000):
            idx_b = rng.integers(0, n, size=n)
            xb = ln_p[idx_b]
            yb = ln_q[idx_b]
            dxb = xb - np.mean(xb)
            den_b = float(np.sum(dxb * dxb))
            if den_b > 1e-15:
                boot_eps[b_i] = float(np.sum(dxb * (yb - np.mean(yb))) / den_b)
            else:
                boot_eps[b_i] = eps
        ci_low = float(np.percentile(boot_eps, 2.5))
        ci_high = float(np.percentile(boot_eps, 97.5))
    else:
        eps = 0.0
        a_int = float(ln_q[0])
        se_hc1 = 0.0
        ci_low = 0.0
        ci_high = 0.0

    return DemandFit(
        model=model,
        yields=uniq_y,
        prices=agg_p,
        cum_demand=iso_q,
        ols_intercept=a_int,
        ols_elasticity=eps,
        se_hc1=se_hc1,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def elasticity(
    fit: DemandFit,
    at_price: float,
    at_yield: float | None = None,
    modified_duration: float | None = None,
    at_price_2: float | None = None,
) -> ElasticityResult:
    """Compute point elasticity, optional arc elasticity, and yield elasticity via chain rule."""
    if fit.model == "constant":
        point_qp = fit.ols_elasticity
    else:
        dp = max(1e-4 * at_price, 1e-4)
        q1 = fit.demand_at_price(at_price - dp)
        q2 = fit.demand_at_price(at_price + dp)
        q0 = max(fit.demand_at_price(at_price), 1e-9)
        point_qp = ((q2 - q1) / (2.0 * dp)) * (at_price / q0)

    arc_qp: float | None = None
    if at_price_2 is not None and at_price_2 != at_price:
        q_a = fit.demand_at_price(at_price)
        q_b = fit.demand_at_price(at_price_2)
        if (q_a + q_b) > 0 and (at_price + at_price_2) > 0:
            arc_qp = ((q_b - q_a) / (0.5 * (q_a + q_b))) / (
                (at_price_2 - at_price) / (0.5 * (at_price + at_price_2))
            )

    qy: float | None = None
    if at_yield is not None and modified_duration is not None:
        eps_py = -modified_duration * at_yield
        qy = point_qp * eps_py

    unit_p: float | None = None
    if fit.model == "isotonic" and fit.prices.size >= 2:
        # Find price maximizing proceeds R(P) = P * Q(P)
        proceeds = fit.prices * fit.cum_demand
        unit_p = float(fit.prices[int(np.argmax(proceeds))])

    return ElasticityResult(
        point_elasticity_qp=point_qp,
        arc_elasticity_qp=arc_qp,
        yield_elasticity_qy=qy,
        ci_low=fit.ci_low,
        ci_high=fit.ci_high,
        unit_elastic_price=unit_p,
    )
