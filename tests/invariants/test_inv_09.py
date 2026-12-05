"""INV-09: Parity between fast NumPy engine and 50-digit Decimal reference engine."""

from __future__ import annotations

from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st

from tests.conftest import term_sheets
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import TermSheet
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield, risk_from_yield, yield_from_price
from yubi_bonds.pricing.reference import (
    price_from_yield_exact,
    risk_from_yield_exact,
    yield_from_price_exact,
)
from yubi_bonds.status import OK


@given(
    sheet=term_sheets(),
    y_bps=st.integers(min_value=-100, max_value=2500),
    settle_frac=st.floats(min_value=0.0, max_value=0.8),
)
def test_inv_09_fast_vs_exact_parity(sheet: TermSheet, y_bps: int, settle_frac: float) -> None:
    y = y_bps / 10000.0
    days = (sheet.maturity_date - sheet.issue_date).days
    settle = sheet.issue_date + timedelta(days=int(days * settle_frac))
    cals = CalendarSet()
    batch = compile_batch([sheet], cals)
    ctx = build_context(batch, settle.toordinal())
    if ctx.status[0] != OK:
        return

    fast_p = price_from_yield(ctx, y)
    exact_p = price_from_yield_exact(sheet, settle, str(y), cals)

    assert abs(float(fast_p.dirty[0]) - float(exact_p.dirty)) <= 1e-9
    assert abs(float(fast_p.clean[0]) - float(exact_p.clean)) <= 1e-9
    assert abs(float(fast_p.accrued[0]) - float(exact_p.accrued)) <= 1e-10

    fast_r = risk_from_yield(ctx, y)
    exact_r = risk_from_yield_exact(sheet, settle, str(y), cals)
    for fv, ev in (
        (float(fast_r.macaulay[0]), float(exact_r.macaulay)),
        (float(fast_r.modified[0]), float(exact_r.modified)),
        (float(fast_r.dv01[0]), float(exact_r.dv01)),
        (float(fast_r.convexity[0]), float(exact_r.convexity)),
    ):
        assert abs(fv - ev) <= 1e-9 * max(1.0, abs(ev))

    fast_y = yield_from_price(ctx, float(fast_p.clean[0]), kind="clean")
    exact_y = yield_from_price_exact(sheet, settle, exact_p.clean, kind="clean", cals=cals)
    assert abs(float(fast_y.yield_val[0]) - float(exact_y)) <= 1e-10
