"""Scalar cash-flow schedule generation from term-sheet conventions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from yubi_bonds.dates.bdc import BusinessDayConvention, adjust_date, adjust_dates
from yubi_bonds.dates.calendar import Calendar
from yubi_bonds.dates.daycount import add_months, days_in_month, is_last_day_of_month


class StubRule(StrEnum):
    """Stub placement and length convention."""

    SHORT_FIRST = "short_first"
    LONG_FIRST = "long_first"
    SHORT_LAST = "short_last"
    LONG_LAST = "long_last"


class ScheduleDirection(StrEnum):
    """Direction of unadjusted coupon date generation."""

    BACKWARD = "backward"
    FORWARD = "forward"


class ScheduleValidationError(ValueError):
    """Raised when schedule inputs violate invariants (converted to row error in batch)."""


@dataclass(frozen=True)
class SchedulePeriod:
    """Single accrual and payment period in a bond schedule."""

    accrual_start: int
    accrual_end: int
    payment_date: int
    is_regular: bool
    stub_side: str  # "first" or "last"


def _unadjusted_dates_backward(
    issue: date,
    maturity: date,
    step_months: int,
    eom: bool,
    stub: StubRule,
    first_coupon: date | None,
) -> tuple[list[date], bool, int]:
    eom_active = eom and is_last_day_of_month(maturity)
    target_day = maturity.day

    if first_coupon is not None:
        if not (issue < first_coupon < maturity):
            raise ScheduleValidationError(
                "first_coupon_date must satisfy issue_date < first_coupon_date < maturity_date"
            )
        dates_rev = [maturity]
        j = 1
        while True:
            u = add_months(maturity, -j * step_months, target_day=target_day, eom=eom_active)
            if u <= first_coupon:
                break
            dates_rev.append(u)
            j += 1
        dates_rev.append(first_coupon)
        dates_rev.append(issue)
        return list(reversed(dates_rev)), eom_active, target_day

    dates_rev = [maturity]
    j = 1
    while True:
        u = add_months(maturity, -j * step_months, target_day=target_day, eom=eom_active)
        if u <= issue:
            if u == issue:
                dates_rev.append(issue)
            else:
                if stub == StubRule.LONG_FIRST and len(dates_rev) >= 2:
                    dates_rev.pop()
                dates_rev.append(issue)
            break
        dates_rev.append(u)
        j += 1
    return list(reversed(dates_rev)), eom_active, target_day


def _unadjusted_dates_forward(
    issue: date,
    maturity: date,
    step_months: int,
    eom: bool,
    stub: StubRule,
    first_coupon: date | None,
) -> tuple[list[date], bool, int]:
    anchor = first_coupon if first_coupon is not None else issue
    if first_coupon is not None and not (issue < first_coupon < maturity):
        raise ScheduleValidationError(
            "first_coupon_date must satisfy issue_date < first_coupon_date < maturity_date"
        )
    eom_active = eom and is_last_day_of_month(anchor)
    target_day = anchor.day

    dates = [issue] if first_coupon is not None else []
    dates.append(anchor)
    j = 1
    while True:
        u = add_months(anchor, j * step_months, target_day=target_day, eom=eom_active)
        if u >= maturity:
            if u == maturity:
                dates.append(maturity)
            else:
                if stub == StubRule.LONG_LAST and len(dates) >= 2 and dates[-1] != issue:
                    dates.pop()
                dates.append(maturity)
            break
        dates.append(u)
        j += 1
    return dates, eom_active, target_day


def _is_period_regular(
    a: date,
    b: date,
    step_months: int,
    target_day: int,
    eom_active: bool,
    backward: bool,
) -> bool:
    if backward:
        expected_a = add_months(b, -step_months, target_day=target_day, eom=eom_active)
        return expected_a == a
    expected_b = add_months(a, step_months, target_day=target_day, eom=eom_active)
    return expected_b == b


def generate_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    calendar: Calendar,
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
    eom: bool = False,
    stub: StubRule = StubRule.SHORT_FIRST,
    direction: ScheduleDirection | None = None,
    first_coupon_date: date | None = None,
    accrual_adjusted: bool = False,
) -> list[SchedulePeriod]:
    """Generate an ordered list of SchedulePeriod objects from term-sheet rules."""
    if issue_date >= maturity_date:
        raise ScheduleValidationError("issue_date must be strictly before maturity_date")
    if frequency not in (0, 1, 2, 4, 12):
        raise ScheduleValidationError(f"Unsupported coupon frequency: {frequency}")

    if frequency == 0:
        pay = adjust_date(maturity_date.toordinal(), bdc, calendar)
        acc_start = issue_date.toordinal()
        acc_end = pay if accrual_adjusted else maturity_date.toordinal()
        if acc_end <= acc_start:
            raise ScheduleValidationError("Adjusted maturity must be after issue_date")
        return [
            SchedulePeriod(
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay,
                is_regular=False,
                stub_side="first",
            )
        ]

    step_months = 12 // frequency
    use_forward = (
        direction == ScheduleDirection.FORWARD
        if direction is not None
        else stub in (StubRule.SHORT_LAST, StubRule.LONG_LAST)
    )

    if use_forward:
        unadj, eom_active, target_day = _unadjusted_dates_forward(
            issue_date, maturity_date, step_months, eom, stub, first_coupon_date
        )
        stub_side = "last"
    else:
        unadj, eom_active, target_day = _unadjusted_dates_backward(
            issue_date, maturity_date, step_months, eom, stub, first_coupon_date
        )
        stub_side = "first"

    periods: list[SchedulePeriod] = []
    prev_pay = -1
    for idx in range(len(unadj) - 1):
        a_dt = unadj[idx]
        b_dt = unadj[idx + 1]
        a_ord = a_dt.toordinal()
        b_ord = b_dt.toordinal()
        pay = adjust_date(b_ord, bdc, calendar)
        if accrual_adjusted:
            acc_start = a_ord if idx == 0 else adjust_date(a_ord, bdc, calendar)
            acc_end = pay
        else:
            acc_start = a_ord
            acc_end = b_ord

        if acc_end <= acc_start:
            raise ScheduleValidationError("Non-increasing accrual period dates")
        if pay <= prev_pay:
            raise ScheduleValidationError("Payment dates are not strictly increasing")
        prev_pay = pay

        reg = _is_period_regular(
            a_dt, b_dt, step_months, target_day, eom_active, backward=not use_forward
        )
        periods.append(
            SchedulePeriod(
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay,
                is_regular=reg,
                stub_side=stub_side,
            )
        )

    if not periods:
        raise ScheduleValidationError("Schedule must contain at least one period")
    return periods


def generate_regular_schedule_vec(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    calendar: Calendar,
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
    eom: bool = False,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    """Vectorised regular backward schedule returning (accr_start, accr_end, pay_date)."""
    if frequency not in (1, 2, 4, 12):
        raise ScheduleValidationError(f"Unsupported frequency for vectorised schedule: {frequency}")
    step = 12 // frequency
    n_months = (maturity_date.year - issue_date.year) * 12 + (
        maturity_date.month - issue_date.month
    )
    if n_months <= 0 or n_months % step != 0:
        raise ScheduleValidationError("Dates do not form an exact regular grid")
    n_periods = n_months // step
    eom_active = eom and is_last_day_of_month(maturity_date)
    target_day = maturity_date.day

    j = np.arange(n_periods, -1, -1, dtype=np.int32)
    mat_total_m = maturity_date.year * 12 + (maturity_date.month - 1)
    tot_m = mat_total_m - j * step
    years = tot_m // 12
    months = (tot_m % 12) + 1
    max_days = np.array(
        [days_in_month(int(y), int(m)) for y, m in zip(years, months, strict=True)],
        dtype=np.int32,
    )
    days = max_days if eom_active else np.minimum(target_day, max_days)
    ords = np.array(
        [
            date(int(y), int(m), int(d)).toordinal()
            for y, m, d in zip(years, months, days, strict=True)
        ],
        dtype=np.int32,
    )
    accr_start = ords[:-1]
    accr_end = ords[1:]
    accr_start[0] = issue_date.toordinal()
    pay_date = adjust_dates(accr_end, bdc, calendar)
    return accr_start, accr_end, pay_date
