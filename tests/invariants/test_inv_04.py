"""INV-04: Zero-coupon price equals N * (R/100) / (1 + y)^t365 exactly."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from yubi_bonds.dates.bdc import BusinessDayConvention
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import TermSheet, YieldMethod, ZeroCoupon
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield


@given(
    tenor_days=st.integers(min_value=30, max_value=3650),
    red_bps=st.integers(min_value=9000, max_value=12000),
    y_bps=st.integers(min_value=-200, max_value=2000),
)
def test_inv_04_zero_coupon_hand_formula(tenor_days: int, red_bps: int, y_bps: int) -> None:
    issue = date(2025, 1, 15)
    maturity = issue + timedelta(days=tenor_days)
    red = Decimal(red_bps) / Decimal(100)
    y = y_bps / 10000.0
    sheet = TermSheet(
        id="ZERO",
        issue_date=issue,
        maturity_date=maturity,
        coupon=ZeroCoupon(),
        frequency=0,
        day_count=DayCount.ACT_365F,
        bdc=BusinessDayConvention.UNADJUSTED,
        redemption_price=red,
        yield_method=YieldMethod.ANNUAL_ACT365,
    )
    batch = compile_batch([sheet], CalendarSet())
    ctx = build_context(batch, issue.toordinal())
    res = price_from_yield(ctx, y)
    expected = 100.0 * (float(red) / 100.0) / ((1.0 + y) ** (tenor_days / 365.0))
    assert abs(float(res.dirty[0]) - expected) < 1e-11
