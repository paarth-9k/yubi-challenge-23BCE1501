"""INV-06: Schedule structural invariants."""

from __future__ import annotations

from datetime import date, timedelta

from hypothesis import given
from hypothesis import strategies as st

from yubi_bonds.dates.bdc import BusinessDayConvention
from yubi_bonds.dates.calendar import Calendar
from yubi_bonds.dates.schedule import StubRule, generate_schedule


@given(
    start_offset=st.integers(min_value=0, max_value=3650),
    tenor_days=st.integers(min_value=90, max_value=3650),
    freq=st.sampled_from([0, 1, 2, 4, 12]),
    eom=st.booleans(),
    stub=st.sampled_from(list(StubRule)),
    bdc=st.sampled_from(list(BusinessDayConvention)),
)
def test_inv_06_schedule_invariants(
    start_offset: int,
    tenor_days: int,
    freq: int,
    eom: bool,
    stub: StubRule,
    bdc: BusinessDayConvention,
) -> None:
    cal = Calendar.weekends_only()
    issue = date(2020, 1, 1) + timedelta(days=start_offset)
    maturity = issue + timedelta(days=tenor_days)
    periods = generate_schedule(
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        calendar=cal,
        bdc=bdc,
        eom=eom,
        stub=stub,
    )
    assert len(periods) >= 1
    assert periods[0].accrual_start == issue.toordinal()
    if bdc == BusinessDayConvention.UNADJUSTED:
        assert periods[-1].accrual_end == maturity.toordinal()
    prev_pay = -1
    for p in periods:
        assert p.accrual_start < p.accrual_end
        assert p.payment_date > prev_pay
        prev_pay = p.payment_date
        if bdc != BusinessDayConvention.UNADJUSTED:
            assert cal.is_business_day(p.payment_date)
