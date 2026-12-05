"""Floating-rate note (FRN) pricing and discount-margin solver."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from yubi_bonds.curves.curve import Curve
from yubi_bonds.dates.calendar import CalendarSet, default_calendar_dir
from yubi_bonds.dates.daycount import dcf
from yubi_bonds.dates.schedule import generate_schedule
from yubi_bonds.instruments.termsheet import FloatingCoupon, TermSheet


@dataclass(frozen=True)
class FrnResult:
    dirty: float
    clean: float
    accrued: float
    discount_margin: float
    effective_duration: float
    effective_convexity: float


def price_frn(
    sheet: TermSheet,
    settle: date,
    discount_curve: Curve,
    fixings: dict[date, float],
    discount_margin: float = 0.0,
    projection_curve: Curve | None = None,
    cals: CalendarSet | None = None,
) -> FrnResult:
    """Price an FRN and compute effective duration/convexity via central bumps."""
    if not isinstance(sheet.coupon, FloatingCoupon):
        raise ValueError("TermSheet coupon must be FloatingCoupon")
    proj = projection_curve if projection_curve is not None else discount_curve
    cal_set = cals if cals is not None else CalendarSet.from_directory(default_calendar_dir())
    cal = cal_set.get(sheet.calendar)
    if cal is None:
        raise ValueError(f"Calendar '{sheet.calendar}' not found")

    periods = generate_schedule(
        issue_date=sheet.issue_date,
        maturity_date=sheet.maturity_date,
        frequency=sheet.frequency,
        calendar=cal,
        bdc=sheet.bdc,
        eom=sheet.eom,
        stub=sheet.stub,
        first_coupon_date=sheet.first_coupon_date,
        accrual_adjusted=sheet.accrual_adjusted,
    )
    s_ord = settle.toordinal()
    cpn = sheet.coupon
    spread = float(cpn.spread)
    floor_v = float(cpn.floor) if cpn.floor is not None else -1e9
    cap_v = float(cpn.cap) if cpn.cap is not None else 1e9

    def _pv(dm_shift: float) -> tuple[float, float]:
        pv = 0.0
        accrued = 0.0
        n = len(periods)
        for i, p in enumerate(periods):
            a_dt = date.fromordinal(p.accrual_start)
            if a_dt in fixings:
                idx_rate = fixings[a_dt]
            else:
                # Latest fixing <= a_dt if available for past/current period, else forecast
                prior = [fixings[d] for d in sorted(fixings) if d <= a_dt]
                if p.accrual_start <= s_ord and prior:
                    idx_rate = prior[-1]
                else:
                    t1 = max(0.0, (p.accrual_start - s_ord) / 365.0)
                    t2 = max(t1 + 1e-6, (p.accrual_end - s_ord) / 365.0)
                    dcf_idx = dcf(p.accrual_start, p.accrual_end, sheet.day_count, sheet.frequency)
                    df1 = float(proj.df(t1))
                    df2 = float(proj.df(t2))
                    idx_rate = (df1 / df2 - 1.0) / max(dcf_idx, 1e-9)

            eff_rate = min(max(idx_rate + spread, floor_v), cap_v)
            p_dcf = dcf(
                p.accrual_start,
                p.accrual_end,
                sheet.day_count,
                freq=sheet.frequency,
                ref_start=p.accrual_start,
                ref_end=p.accrual_end,
                is_regular=p.is_regular,
                is_maturity=(i == n - 1),
                eom=sheet.eom,
            )
            if p.accrual_start <= s_ord < p.accrual_end:
                acc_dcf = dcf(p.accrual_start, s_ord, sheet.day_count, freq=sheet.frequency)
                accrued = 100.0 * eff_rate * acc_dcf
            if p.payment_date > s_ord:
                cf_amt = 100.0 * eff_rate * p_dcf + (
                    float(sheet.redemption_price) if i == n - 1 else 0.0
                )
                t_pay = (p.payment_date - s_ord) / 365.0
                df_pay = float(discount_curve.df(t_pay)) * float(
                    np.exp(-(discount_margin + dm_shift) * t_pay)
                )
                pv += cf_amt * df_pay
        return pv, accrued

    p0, accrued = _pv(0.0)
    delta = 1e-4
    p_up, _ = _pv(delta)
    p_dn, _ = _pv(-delta)
    eff_dur = (p_dn - p_up) / (2.0 * p0 * delta)
    eff_conv = (p_dn + p_up - 2.0 * p0) / (p0 * delta * delta)
    return FrnResult(
        dirty=p0,
        clean=p0 - accrued,
        accrued=accrued,
        discount_margin=discount_margin,
        effective_duration=eff_dur,
        effective_convexity=eff_conv,
    )


def solve_discount_margin(
    sheet: TermSheet,
    settle: date,
    discount_curve: Curve,
    fixings: dict[date, float],
    dirty_target: float,
    projection_curve: Curve | None = None,
    cals: CalendarSet | None = None,
) -> float:
    """Solve FRN discount margin m so PV equals dirty_target."""
    lo, hi = -0.20, 0.50
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        pv = price_frn(
            sheet, settle, discount_curve, fixings, mid, projection_curve, cals
        ).dirty
        if abs(pv - dirty_target) < 1e-11 or (hi - lo) < 1e-12:
            return mid
        if pv > dirty_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
