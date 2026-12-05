"""INV-02: Par bond at coupon yield on a regular coupon date prices at clean = 100."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from yubi_bonds.dates.bdc import BusinessDayConvention
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import FixedCoupon, TermSheet
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield


@given(
    rate_bps=st.integers(min_value=100, max_value=1500),
    freq=st.sampled_from([1, 2, 4, 12]),
    tenor_years=st.integers(min_value=1, max_value=15),
    dc=st.sampled_from([DayCount.THIRTY_360_US, DayCount.THIRTY_E_360, DayCount.ACT_ACT_ICMA]),
)
def test_inv_02_par_pricing(
    rate_bps: int,
    freq: int,
    tenor_years: int,
    dc: DayCount,
) -> None:
    issue = date(2024, 1, 15)
    maturity = date(2024 + tenor_years, 1, 15)
    rate = Decimal(rate_bps) / Decimal(10000)
    sheet = TermSheet(
        id="PAR",
        issue_date=issue,
        maturity_date=maturity,
        coupon=FixedCoupon(rate=rate),
        frequency=freq,
        day_count=dc,
        bdc=BusinessDayConvention.UNADJUSTED,
    )
    batch = compile_batch([sheet], CalendarSet())
    ctx = build_context(batch, issue.toordinal())
    res = price_from_yield(ctx, float(rate))
    assert abs(float(res.clean[0]) - 100.0) < 1e-9
