"""INV-15: Solver totality — any positive finite price returns a converged yield or status."""

from __future__ import annotations

from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st

from tests.conftest import term_sheets
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import TermSheet
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import yield_from_price
from yubi_bonds.status import OK, WARN_EXTREME_YIELD


@given(
    sheet=term_sheets(),
    price=st.floats(min_value=0.5, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_inv_15_solver_totality(sheet: TermSheet, price: float) -> None:
    settle = sheet.issue_date + timedelta(days=60)
    batch = compile_batch([sheet], CalendarSet())
    ctx = build_context(batch, settle.toordinal())
    if ctx.status[0] != OK:
        return
    res = yield_from_price(ctx, price, kind="dirty")
    assert res.status[0] in (OK, WARN_EXTREME_YIELD)
