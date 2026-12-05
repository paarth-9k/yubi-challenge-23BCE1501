"""INV-03: dP/dy < 0, convexity > 0, and Taylor error scales as O(dy^3)."""

from __future__ import annotations

from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st

from tests.conftest import term_sheets
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import TermSheet
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield, risk_from_yield
from yubi_bonds.status import OK


@given(
    sheet=term_sheets(),
    y_bps=st.integers(min_value=0, max_value=2000),
)
def test_inv_03_monotonicity_convexity_taylor(sheet: TermSheet, y_bps: int) -> None:
    y = y_bps / 10000.0
    settle = sheet.issue_date + timedelta(days=30)
    batch = compile_batch([sheet], CalendarSet())
    ctx = build_context(batch, settle.toordinal())
    if ctx.status[0] != OK:
        return

    p0 = float(price_from_yield(ctx, y).dirty[0])
    r = risk_from_yield(ctx, y)
    dmod = float(r.modified[0])
    conv = float(r.convexity[0])
    assert dmod > 0.0
    assert conv > 0.0

    dy1 = 1e-3
    dy2 = 5e-4
    p1 = float(price_from_yield(ctx, y + dy1).dirty[0])
    p2 = float(price_from_yield(ctx, y + dy2).dirty[0])
    err1 = abs((p1 - p0) - (-dmod * p0 * dy1 + 0.5 * conv * p0 * dy1 * dy1))
    err2 = abs((p2 - p0) - (-dmod * p0 * dy2 + 0.5 * conv * p0 * dy2 * dy2))
    assert err2 < err1 / 6.0 + 1e-12
