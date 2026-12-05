"""INV-16: Extreme yields, maturities, and coupons produce finite ordered results."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np

from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import FixedCoupon, TermSheet
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield
from yubi_bonds.status import OK


def test_inv_16_extremes() -> None:
    cals = CalendarSet()
    short_b = TermSheet(
        id="EXT-1D",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2025, 1, 2),
        coupon=FixedCoupon(rate=Decimal("0.0")),
        frequency=1,
        day_count=DayCount.ACT_365F,
    )
    long_b = TermSheet(
        id="EXT-100Y",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2125, 1, 1),
        coupon=FixedCoupon(rate=Decimal("0.50")),
        frequency=2,
        day_count=DayCount.ACT_365F,
    )
    batch = compile_batch([short_b, long_b], cals)
    ctx = build_context(batch, date(2025, 1, 1).toordinal())
    assert all(s == OK for s in ctx.status)

    p_low = price_from_yield(ctx, -0.05)
    p_hi = price_from_yield(ctx, 1.00)
    assert np.all(np.isfinite(p_low.dirty))
    assert np.all(np.isfinite(p_hi.dirty))
    assert np.all(p_low.dirty > p_hi.dirty)
