"""Unit tests for NSS curve fitting, FRNs, and callable/puttable options."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np

from yubi_bonds.curves.bootstrap import bootstrap_par
from yubi_bonds.curves.nss import fit_nss
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.instruments.termsheet import CallPut, FixedCoupon, FloatingCoupon, TermSheet
from yubi_bonds.pricing.floating import price_frn, solve_discount_margin
from yubi_bonds.pricing.options import price_to_worst, yield_to_worst


def test_nss_fit_and_extrapolation() -> None:
    val_dt = date(2026, 12, 4)
    tenors = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]
    yields = [0.064, 0.066, 0.068, 0.070, 0.072, 0.073, 0.074, 0.075, 0.0755]
    curve, rmse = fit_nss(val_dt, tenors, yields)
    assert rmse < 1e-3
    # Flat zero extrapolation beyond last pillar
    assert np.isclose(curve.zero(40.0), curve.zero(30.0))


def test_frn_pricing_and_dm() -> None:
    val_dt = date(2026, 12, 4)
    curve = bootstrap_par(val_dt, [0.5, 1.0, 2.0, 5.0], [0.065, 0.067, 0.069, 0.072])
    frn = TermSheet(
        id="FRN-1",
        issue_date=date(2025, 3, 15),
        maturity_date=date(2029, 3, 15),
        coupon=FloatingCoupon(index="MIBOR-6M", spread=Decimal("0.0125"), floor=Decimal("0.05")),
        frequency=2,
        day_count=DayCount.ACT_365F,
    )
    fixings = {date(2026, 9, 15): 0.0645}
    res = price_frn(frn, val_dt, curve, fixings, discount_margin=0.0100, cals=CalendarSet())
    assert res.dirty > 95.0 and res.effective_duration > 0.0
    dm = solve_discount_margin(frn, val_dt, curve, fixings, res.dirty, cals=CalendarSet())
    assert abs(dm - 0.0100) < 1e-9


def test_callable_and_puttable_ytw_and_ptw() -> None:
    val_dt = date(2026, 12, 4)
    callable_b = TermSheet(
        id="CALL-1",
        issue_date=date(2024, 3, 15),
        maturity_date=date(2031, 3, 15),
        coupon=FixedCoupon(rate=Decimal("0.095")),
        frequency=2,
        day_count=DayCount.ACT_365F,
        options=[
            CallPut(date=date(2025, 3, 15), price=Decimal("100"), type="call"),  # past, ignored
            CallPut(date=date(2028, 3, 15), price=Decimal("100"), type="call"),
            CallPut(date=date(2029, 3, 15), price=Decimal("100"), type="put"),
        ],
    )
    ytw = yield_to_worst(callable_b, val_dt, clean_target=104.0, cals=CalendarSet())
    assert ytw.ytc is not None and ytw.ytp is not None
    assert ytw.ytw <= ytw.ytm
    assert ytw.binding_label == "call@2028-03-15"

    ptw = price_to_worst(callable_b, val_dt, quoted_yield=0.075, cals=CalendarSet())
    assert ptw.label == "call@2028-03-15"
