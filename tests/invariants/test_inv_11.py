"""INV-11: Z-spread repricing within 1e-9 and zero spread recovers curve price."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from yubi_bonds.curves.bootstrap import bootstrap_par
from yubi_bonds.curves.spreads import g_spread, price_on_curve, z_spread
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import FixedCoupon, TermSheet
from yubi_bonds.pricing.context import build_context
from yubi_bonds.status import OK


def test_inv_11_z_spread_and_g_spread() -> None:
    val_dt = date(2026, 12, 4)
    tenors = [0.5, 1.0, 2.0, 5.0, 10.0]
    par_yields = [0.065, 0.067, 0.069, 0.072, 0.075]
    curve = bootstrap_par(val_dt, tenors, par_yields)

    sheet = TermSheet(
        id="ZSP-TEST",
        issue_date=date(2025, 6, 1),
        maturity_date=date(2031, 6, 1),
        coupon=FixedCoupon(rate=Decimal("0.085")),
        frequency=2,
        day_count=DayCount.ACT_365F,
    )
    batch = compile_batch([sheet], CalendarSet())
    ctx = build_context(batch, val_dt.toordinal())

    # Zero spread recovers curve price
    p0 = price_on_curve(ctx, curve, spread_s=0.0)
    z0 = z_spread(ctx, curve, p0.dirty)
    assert z0.status[0] == OK
    assert abs(float(z0.yield_val[0])) < 1e-12

    # Non-zero spread reprices within 1e-9
    p_sp = price_on_curve(ctx, curve, spread_s=0.0125)
    z_sol = z_spread(ctx, curve, p_sp.dirty)
    assert z_sol.status[0] == OK
    assert abs(float(z_sol.yield_val[0]) - 0.0125) < 1e-10
    p_re = price_on_curve(ctx, curve, spread_s=z_sol.yield_val)
    assert abs(float(p_re.dirty[0]) - float(p_sp.dirty[0])) < 1e-9

    import numpy as np

    gs = g_spread(0.085, 4.5, np.array(tenors), np.array(par_yields))
    assert float(gs) > 0.0
