"""Day-count conventions implemented from first principles."""

from __future__ import annotations

import calendar as pycal
from datetime import date
from decimal import Decimal
from enum import StrEnum


class DayCount(StrEnum):
    """Supported day-count conventions (P0: 7 core conventions)."""

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360 ISDA"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


def is_leap_year(year: int) -> bool:
    """Return True if year is a Gregorian leap year."""
    return pycal.isleap(year)


def days_in_month(year: int, month: int) -> int:
    """Return number of days in (year, month)."""
    return pycal.monthrange(year, month)[1]


def is_last_day_of_month(d: date) -> bool:
    """Return True if d is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, target_day: int | None = None, eom: bool = False) -> date:
    """Shift date d by ``months`` (positive or negative), clipping to month length.

    If ``eom`` is True, snaps to the last day of the target month.
    """
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    max_day = days_in_month(year, month)
    if eom:
        day = max_day
    else:
        desired = target_day if target_day is not None else d.day
        day = min(desired, max_day)
    return date(year, month, day)


def _thirty_360_us_days(d1: date, d2: date) -> int:
    y1, m1, day1 = d1.year, d1.month, d1.day
    y2, m2, day2 = d2.year, d2.month, d2.day

    feb1_eom = m1 == 2 and day1 == days_in_month(y1, 2)
    feb2_eom = m2 == 2 and day2 == days_in_month(y2, 2)
    if feb1_eom and feb2_eom:
        day2 = 30
    if feb1_eom:
        day1 = 30

    if day2 == 31 and day1 >= 30:
        day2 = 30
    if day1 == 31:
        day1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)


def _thirty_e_360_days(d1: date, d2: date) -> int:
    day1 = min(d1.day, 30)
    day2 = min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)


def _thirty_e_360_isda_days(d1: date, d2: date, is_maturity: bool) -> int:
    day1 = 30 if is_last_day_of_month(d1) else d1.day
    if is_last_day_of_month(d2) and not (is_maturity and d2.month == 2):
        day2 = 30
    else:
        day2 = d2.day
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)


def _act_act_isda_parts(a: int, b: int) -> list[tuple[int, int]]:
    """Return list of (days_in_year, year_basis) integer pairs for ACT/ACT ISDA."""
    if a == b:
        return []
    d1 = date.fromordinal(a)
    d2 = date.fromordinal(b)
    if d1.year == d2.year:
        basis = 366 if is_leap_year(d1.year) else 365
        return [(b - a, basis)]
    parts: list[tuple[int, int]] = []
    jan1_next = date(d1.year + 1, 1, 1).toordinal()
    parts.append((jan1_next - a, 366 if is_leap_year(d1.year) else 365))
    for yr in range(d1.year + 1, d2.year):
        yr_len = 366 if is_leap_year(yr) else 365
        parts.append((yr_len, yr_len))
    jan1_end = date(d2.year, 1, 1).toordinal()
    if b > jan1_end:
        parts.append((b - jan1_end, 366 if is_leap_year(d2.year) else 365))
    return parts


def _icma_parts(
    a: int,
    b: int,
    freq: int,
    ref_start: int | None,
    ref_end: int | None,
    is_regular: bool,
    stub_side: str,
    eom: bool,
) -> list[tuple[int, int]]:
    """Return list of (num_days, freq * ref_days) integer pairs for ACT/ACT ICMA."""
    if a == b:
        return []
    if freq <= 0:
        return [(b - a, 365)]
    if ref_start is not None and ref_end is not None and is_regular:
        return [(b - a, freq * (ref_end - ref_start))]

    step_months = 12 // freq
    d_a = date.fromordinal(a)
    d_b = date.fromordinal(b)

    if stub_side == "last" and ref_start is not None:
        q_start = date.fromordinal(ref_start)
        anchor_day = q_start.day
        parts: list[tuple[int, int]] = []
        cur_start = q_start
        while True:
            cur_end = add_months(cur_start, step_months, target_day=anchor_day, eom=eom)
            s_ord = cur_start.toordinal()
            e_ord = cur_end.toordinal()
            ov_s = max(a, s_ord)
            ov_e = min(b, e_ord)
            if ov_e > ov_s:
                parts.append((ov_e - ov_s, freq * (e_ord - s_ord)))
            if e_ord >= b:
                break
            cur_start = cur_end
        return parts

    # Default / first stub: step backward from ref_end (or d_b)
    q_end = date.fromordinal(ref_end) if ref_end is not None else d_b
    anchor_day = q_end.day
    parts = []
    cur_end = q_end
    while True:
        cur_start = add_months(cur_end, -step_months, target_day=anchor_day, eom=eom)
        s_ord = cur_start.toordinal()
        e_ord = cur_end.toordinal()
        ov_s = max(a, s_ord)
        ov_e = min(b, e_ord)
        if ov_e > ov_s:
            parts.append((ov_e - ov_s, freq * (e_ord - s_ord)))
        if s_ord <= a or s_ord <= d_a.toordinal():
            break
        cur_end = cur_start
    return parts


def dcf(
    a: int,
    b: int,
    convention: DayCount,
    freq: int = 2,
    ref_start: int | None = None,
    ref_end: int | None = None,
    is_regular: bool = True,
    is_maturity: bool = False,
    stub_side: str = "first",
    eom: bool = False,
) -> float:
    """Compute day-count fraction DCF(a, b) as float64 from integer day ordinals."""
    if b < a:
        raise ValueError(f"End ordinal {b} precedes start ordinal {a}")
    if a == b:
        return 0.0
    if convention == DayCount.ACT_365F:
        return (b - a) / 365.0
    if convention == DayCount.ACT_360:
        return (b - a) / 360.0
    if convention == DayCount.THIRTY_360_US:
        return _thirty_360_us_days(date.fromordinal(a), date.fromordinal(b)) / 360.0
    if convention == DayCount.THIRTY_E_360:
        return _thirty_e_360_days(date.fromordinal(a), date.fromordinal(b)) / 360.0
    if convention == DayCount.THIRTY_E_360_ISDA:
        days = _thirty_e_360_isda_days(date.fromordinal(a), date.fromordinal(b), is_maturity)
        return days / 360.0
    if convention == DayCount.ACT_ACT_ISDA:
        return sum(num / den for num, den in _act_act_isda_parts(a, b))
    if convention == DayCount.ACT_ACT_ICMA:
        parts = _icma_parts(a, b, freq, ref_start, ref_end, is_regular, stub_side, eom)
        return sum(num / den for num, den in parts)
    raise ValueError(f"Unsupported DayCount: {convention}")


def dcf_exact(
    a: int,
    b: int,
    convention: DayCount,
    freq: int = 2,
    ref_start: int | None = None,
    ref_end: int | None = None,
    is_regular: bool = True,
    is_maturity: bool = False,
    stub_side: str = "first",
    eom: bool = False,
) -> Decimal:
    """Compute exact Decimal day-count fraction DCF(a, b) using active Decimal context."""
    if b < a:
        raise ValueError(f"End ordinal {b} precedes start ordinal {a}")
    if a == b:
        return Decimal(0)
    if convention == DayCount.ACT_365F:
        return Decimal(b - a) / Decimal(365)
    if convention == DayCount.ACT_360:
        return Decimal(b - a) / Decimal(360)
    if convention == DayCount.THIRTY_360_US:
        return Decimal(_thirty_360_us_days(date.fromordinal(a), date.fromordinal(b))) / Decimal(360)
    if convention == DayCount.THIRTY_E_360:
        return Decimal(_thirty_e_360_days(date.fromordinal(a), date.fromordinal(b))) / Decimal(360)
    if convention == DayCount.THIRTY_E_360_ISDA:
        days = _thirty_e_360_isda_days(date.fromordinal(a), date.fromordinal(b), is_maturity)
        return Decimal(days) / Decimal(360)
    if convention == DayCount.ACT_ACT_ISDA:
        total = Decimal(0)
        for num, den in _act_act_isda_parts(a, b):
            total += Decimal(num) / Decimal(den)
        return total
    if convention == DayCount.ACT_ACT_ICMA:
        total = Decimal(0)
        for num, den in _icma_parts(a, b, freq, ref_start, ref_end, is_regular, stub_side, eom):
            total += Decimal(num) / Decimal(den)
        return total
    raise ValueError(f"Unsupported DayCount: {convention}")
