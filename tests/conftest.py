"""Shared pytest fixtures and Hypothesis profiles/strategies for yubi_bonds."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import settings
from hypothesis import strategies as st

from yubi_bonds.dates.bdc import BusinessDayConvention
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.dates.schedule import StubRule
from yubi_bonds.instruments.termsheet import (
    Annuity,
    Bullet,
    EqualInstalments,
    FixedCoupon,
    TermSheet,
    ZeroCoupon,
)

settings.register_profile(
    "yubi_deterministic",
    derandomize=True,
    max_examples=300,
    deadline=None,
)
settings.load_profile("yubi_deterministic")


@st.composite
def term_sheets(
    draw: st.DrawFn,
    allow_zero: bool = True,
    allow_amortising: bool = True,
) -> TermSheet:
    """Generate random valid TermSheet instances for property and invariant tests."""
    issue_offset = draw(st.integers(min_value=0, max_value=2000))
    tenor_years = draw(st.integers(min_value=1, max_value=20))
    issue = date(2020, 1, 1) + timedelta(days=issue_offset)
    maturity = date(issue.year + tenor_years, issue.month, min(issue.day, 28))

    freqs = [0, 1, 2, 4, 12] if allow_zero else [1, 2, 4, 12]
    freq = draw(st.sampled_from(freqs))
    if freq == 0:
        coupon: FixedCoupon | ZeroCoupon = ZeroCoupon()
        amort: Bullet | EqualInstalments | Annuity = Bullet()
    else:
        rate_bps = draw(st.integers(min_value=0, max_value=1800))
        coupon = FixedCoupon(rate=Decimal(rate_bps) / Decimal(10000))
        if allow_amortising:
            amort = draw(st.sampled_from([Bullet(), EqualInstalments(), Annuity()]))
        else:
            amort = Bullet()

    dc = draw(st.sampled_from(list(DayCount)))
    bdc = draw(st.sampled_from(list(BusinessDayConvention)))
    eom = draw(st.booleans())
    stub = draw(st.sampled_from(list(StubRule)))
    red_bps = draw(st.sampled_from([10000, 10000, 10000, 10500]))

    return TermSheet(
        id=f"HYP-{issue_offset}-{tenor_years}-{freq}",
        issue_date=issue,
        maturity_date=maturity,
        coupon=coupon,
        frequency=freq,
        day_count=dc,
        bdc=bdc,
        calendar="WEEKENDS",
        eom=eom,
        stub=stub,
        amortisation=amort,
        redemption_price=Decimal(red_bps) / Decimal(100),
    )
