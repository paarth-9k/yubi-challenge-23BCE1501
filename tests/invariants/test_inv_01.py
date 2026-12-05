"""INV-01: yield_from_price(price_from_yield(y)) == y within 1e-10."""

from __future__ import annotations

from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st

from tests.conftest import term_sheets
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import TermSheet
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield, yield_from_price
from yubi_bonds.status import OK


@given(
    sheet=term_sheets(),
    y_bps=st.integers(min_value=-200, max_value=6000),
    settle_frac=st.floats(min_value=0.0, max_value=0.85),
)
def test_inv_01_price_yield_roundtrip(sheet: TermSheet, y_bps: int, settle_frac: float) -> None:
    y = y_bps / 10000.0
    days = (sheet.maturity_date - sheet.issue_date).days
    settle = sheet.issue_date + timedelta(days=int(days * settle_frac))
    cals = CalendarSet()
    batch = compile_batch([sheet], cals)
    ctx = build_context(batch, settle.toordinal())
    if ctx.status[0] != OK:
        return
    p = price_from_yield(ctx, y)
    solved = yield_from_price(ctx, float(p.clean[0]), kind="clean")
    assert solved.status[0] == OK
    assert abs(float(solved.yield_val[0]) - y) < 1e-10
