"""Unit tests for calendars, business-day conventions, day counts, and schedules."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from yubi_bonds.dates.bdc import (
    BusinessDayConvention,
    adjust_date,
    adjust_dates,
    settlement_date_from_trade,
)
from yubi_bonds.dates.calendar import Calendar, CalendarSet, default_calendar_dir
from yubi_bonds.dates.daycount import DayCount, dcf, dcf_exact
from yubi_bonds.dates.schedule import StubRule, generate_schedule


def test_published_daycount_anchors() -> None:
    # ACT/ACT ISDA: 1 Nov 2003 to 1 May 2004 = 61/365 + 121/366 = 0.497724...
    a = date(2003, 11, 1).toordinal()
    b = date(2004, 5, 1).toordinal()
    val = dcf(a, b, DayCount.ACT_ACT_ISDA)
    assert round(val, 6) == 0.497724
    exact_val = float(dcf_exact(a, b, DayCount.ACT_ACT_ISDA))
    assert exact_val == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)

    # 29 Jan 2007 to 31 Mar 2007: 30/360 US = 62/360, 30E/360 = 61/360
    d1 = date(2007, 1, 29).toordinal()
    d2 = date(2007, 3, 31).toordinal()
    assert dcf(d1, d2, DayCount.THIRTY_360_US) == pytest.approx(62.0 / 360.0, abs=1e-15)
    assert dcf(d1, d2, DayCount.THIRTY_E_360) == pytest.approx(61.0 / 360.0, abs=1e-15)

    # 30/360 US: 15 Jan 2007 to 30 Jan 2007 = 15/360
    j15 = date(2007, 1, 15).toordinal()
    j30 = date(2007, 1, 30).toordinal()
    assert dcf(j15, j30, DayCount.THIRTY_360_US) == pytest.approx(15.0 / 360.0, abs=1e-15)


def test_bdc_all_conventions_and_month_crossing() -> None:
    cal = Calendar.weekends_only()
    # 2026-01-31 is Saturday; Following -> 2026-02-02 (Mon), ModFollowing -> 2026-01-30 (Fri)
    sat = date(2026, 1, 31).toordinal()
    assert adjust_date(sat, BusinessDayConvention.UNADJUSTED, cal) == sat
    assert adjust_date(sat, BusinessDayConvention.FOLLOWING, cal) == date(2026, 2, 2).toordinal()
    mod_fol = adjust_date(sat, BusinessDayConvention.MODIFIED_FOLLOWING, cal)
    assert mod_fol == date(2026, 1, 30).toordinal()
    assert adjust_date(sat, BusinessDayConvention.PRECEDING, cal) == date(2026, 1, 30).toordinal()

    # 2026-02-01 is Sunday; Preceding -> 2026-01-30 (Fri), ModPreceding -> 2026-02-02 (Mon)
    sun = date(2026, 2, 1).toordinal()
    assert adjust_date(sun, BusinessDayConvention.PRECEDING, cal) == date(2026, 1, 30).toordinal()
    mod_prec = adjust_date(sun, BusinessDayConvention.MODIFIED_PRECEDING, cal)
    assert mod_prec == date(2026, 2, 2).toordinal()

    vec = adjust_dates(
        np.array([sat, sun], dtype=np.int32),
        BusinessDayConvention.MODIFIED_FOLLOWING,
        cal,
    )
    assert list(vec) == [date(2026, 1, 30).toordinal(), date(2026, 2, 2).toordinal()]


def test_calendar_load_and_union() -> None:
    cals = CalendarSet.from_directory(default_calendar_dir())
    in_cal = cals.get("IN-DEMO")
    us_cal = cals.get("US-DEMO")
    assert in_cal is not None and us_cal is not None
    # 2026-08-15 is Saturday, 2026-10-02 is Friday (IN-DEMO holiday)
    oct2 = date(2026, 10, 2).toordinal()
    jul4 = date(2026, 7, 4).toordinal()  # Saturday in 2026
    assert not in_cal.is_business_day(oct2)
    assert us_cal.is_business_day(oct2)
    joint = cals.get("IN-DEMO+US-DEMO")
    assert joint is not None
    assert not joint.is_business_day(oct2)
    assert not joint.is_business_day(jul4)
    settle = settlement_date_from_trade(date(2026, 10, 1).toordinal(), 1, in_cal)
    assert settle == date(2026, 10, 5).toordinal()


def test_schedule_leap_eom_and_stubs() -> None:
    cal = Calendar.weekends_only()
    # Leap day issue and maturity
    sched = generate_schedule(
        issue_date=date(2024, 2, 29),
        maturity_date=date(2028, 2, 29),
        frequency=1,
        calendar=cal,
        eom=True,
    )
    assert len(sched) == 4
    assert all(p.is_regular for p in sched)
    assert date.fromordinal(sched[0].accrual_end) == date(2025, 2, 28)
    assert date.fromordinal(sched[-1].accrual_end) == date(2028, 2, 29)

    # Short first vs long first stub
    short_f = generate_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 3, 15),
        frequency=2,
        calendar=cal,
        stub=StubRule.SHORT_FIRST,
    )
    long_f = generate_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 3, 15),
        frequency=2,
        calendar=cal,
        stub=StubRule.LONG_FIRST,
    )
    assert len(short_f) == 5
    assert not short_f[0].is_regular
    assert len(long_f) == 4
    assert not long_f[0].is_regular

    # Zero coupon
    z = generate_schedule(date(2025, 1, 1), date(2027, 1, 1), 0, cal)
    assert len(z) == 1

    # EOM roll from 31-Oct to 30-Apr (target_day=30 without EOM would give Oct 30)
    eom_sched = generate_schedule(
        issue_date=date(2025, 10, 31),
        maturity_date=date(2027, 4, 30),
        frequency=2,
        calendar=cal,
        bdc=BusinessDayConvention.UNADJUSTED,
        eom=True,
    )
    assert date.fromordinal(eom_sched[0].accrual_end) == date(2026, 4, 30)
    assert date.fromordinal(eom_sched[1].accrual_end) == date(2026, 10, 31)
