"""INV-05: clean + accrued == dirty; accrued == 0 at accrual start; bounded."""

from __future__ import annotations

from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st

from tests.conftest import term_sheets
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import TermSheet
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield
from yubi_bonds.status import OK


@given(
    sheet=term_sheets(allow_zero=False),
    settle_frac=st.floats(min_value=0.0, max_value=0.85),
)
def test_inv_05_accrued_and_clean_dirty(sheet: TermSheet, settle_frac: float) -> None:
    days = (sheet.maturity_date - sheet.issue_date).days
    settle = sheet.issue_date + timedelta(days=int(days * settle_frac))
    batch = compile_batch([sheet], CalendarSet())

    # At issue date (accrual start), accrued == 0
    ctx_issue = build_context(batch, sheet.issue_date.toordinal())
    if ctx_issue.status[0] == OK:
        assert float(ctx_issue.accrued[0]) == 0.0

    ctx = build_context(batch, settle.toordinal())
    if ctx.status[0] != OK:
        return
    p = price_from_yield(ctx, 0.08)
    assert abs(float(p.clean[0]) + float(p.accrued[0]) - float(p.dirty[0])) < 1e-12
    assert float(p.accrued[0]) >= 0.0
