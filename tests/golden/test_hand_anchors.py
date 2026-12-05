"""Golden hand-derivable pricing anchors."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from yubi_bonds.dates.bdc import BusinessDayConvention
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import FixedCoupon, TermSheet, YieldMethod, ZeroCoupon
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield, risk_from_yield
from yubi_bonds.pricing.reference import price_from_yield_exact


def test_hand_anchors() -> None:
    cals = CalendarSet()
    # 1. 3-year 10% annual bond at 8% yield -> 105.1542
    b1 = TermSheet(
        id="ANCHOR-3Y-10PCT",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon=FixedCoupon(rate=Decimal("0.10")),
        frequency=1,
        day_count=DayCount.ACT_ACT_ICMA,
        bdc=BusinessDayConvention.UNADJUSTED,
    )
    # 2. 2-year zero at 5% annual -> 90.7029
    b2 = TermSheet(
        id="ANCHOR-2Y-ZERO",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon=ZeroCoupon(),
        frequency=0,
        day_count=DayCount.ACT_365F,
        bdc=BusinessDayConvention.UNADJUSTED,
        yield_method=YieldMethod.ANNUAL_ACT365,
    )
    # 3. Par bond at coupon yield -> 100.0000
    b3 = TermSheet(
        id="ANCHOR-PAR",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon=FixedCoupon(rate=Decimal("0.075")),
        frequency=2,
        day_count=DayCount.THIRTY_360_US,
        bdc=BusinessDayConvention.UNADJUSTED,
    )

    settle = date(2025, 1, 15)
    batch = compile_batch([b1, b2, b3], cals)
    ctx = build_context(batch, settle.toordinal())

    import numpy as np

    res = price_from_yield(ctx, np.array([0.08, 0.05, 0.075]))
    assert round(float(res.clean[0]), 4) == 105.1542
    assert round(float(res.clean[1]), 4) == 90.7029
    assert float(res.clean[2]) == pytest.approx(100.0, abs=1e-12)

    # Verify exact oracle agrees
    assert round(float(price_from_yield_exact(b1, settle, "0.08", cals).clean), 4) == 105.1542
    assert round(float(price_from_yield_exact(b2, settle, "0.05", cals).clean), 4) == 90.7029

    # Finite-difference check on risk measures
    risk = risk_from_yield(ctx, np.array([0.08, 0.05, 0.075]))
    eps = 1e-6
    p_up = price_from_yield(ctx, np.array([0.08 + eps, 0.05 + eps, 0.075 + eps])).dirty
    p_dn = price_from_yield(ctx, np.array([0.08 - eps, 0.05 - eps, 0.075 - eps])).dirty
    fd_dmod = -(p_up - p_dn) / (2 * eps * res.dirty)
    assert np.allclose(risk.modified, fd_dmod, rtol=1e-7)
