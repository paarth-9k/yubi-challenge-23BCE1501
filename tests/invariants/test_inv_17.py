"""INV-17: Scalar and vectorised schedule generators produce identical dates."""

from __future__ import annotations

from datetime import date

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from yubi_bonds.dates.bdc import BusinessDayConvention
from yubi_bonds.dates.calendar import Calendar
from yubi_bonds.dates.schedule import generate_regular_schedule_vec, generate_schedule


@given(
    start_year=st.integers(min_value=2020, max_value=2025),
    start_month=st.integers(min_value=1, max_value=12),
    start_day=st.integers(min_value=1, max_value=28),
    tenor_years=st.integers(min_value=1, max_value=15),
    freq=st.sampled_from([1, 2, 4, 12]),
    bdc=st.sampled_from(list(BusinessDayConvention)),
    eom=st.booleans(),
)
def test_inv_17_scalar_vs_vectorised_schedule(
    start_year: int,
    start_month: int,
    start_day: int,
    tenor_years: int,
    freq: int,
    bdc: BusinessDayConvention,
    eom: bool,
) -> None:
    cal = Calendar.weekends_only()
    issue = date(start_year, start_month, start_day)
    maturity = date(start_year + tenor_years, start_month, start_day)

    scalar = generate_schedule(
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        calendar=cal,
        bdc=bdc,
        eom=eom,
    )
    v_start, v_end, v_pay = generate_regular_schedule_vec(
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        calendar=cal,
        bdc=bdc,
        eom=eom,
    )
    assert np.array_equal(v_start, np.array([p.accrual_start for p in scalar], dtype=np.int32))
    assert np.array_equal(v_end, np.array([p.accrual_end for p in scalar], dtype=np.int32))
    assert np.array_equal(v_pay, np.array([p.payment_date for p in scalar], dtype=np.int32))
