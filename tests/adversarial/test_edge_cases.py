"""Adversarial edge-case tests for Phase 2 core pricing."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from pydantic import ValidationError

from yubi_bonds.dates.bdc import BusinessDayConvention
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import (
    FixedCoupon,
    StepEntry,
    StepUpCoupon,
    TermSheet,
    ZeroCoupon,
)
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield, yield_from_price
from yubi_bonds.pricing.reference import price_from_yield_exact
from yubi_bonds.status import ERR_INVALID_TERMSHEET, OK


def test_empty_and_single_row_batches() -> None:
    cals = CalendarSet()
    empty = compile_batch([], cals)
    assert empty.n_rows == 0
    ctx_empty = build_context(empty, date(2026, 1, 1).toordinal())
    p_empty = price_from_yield(ctx_empty, np.empty(0, dtype=np.float64))
    assert p_empty.dirty.size == 0

    single = TermSheet(
        id="SINGLE",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2026, 1, 1),
        coupon=FixedCoupon(rate=Decimal("0.08")),
        frequency=1,
        day_count=DayCount.ACT_365F,
        bdc=BusinessDayConvention.UNADJUSTED,
    )
    one = compile_batch([single], cals)
    ctx_one = build_context(one, date(2025, 7, 1).toordinal())
    assert ctx_one.status[0] == OK
    p_one = price_from_yield(ctx_one, 0.08)
    assert np.isfinite(p_one.clean[0])


def test_when_issued_and_ex_coupon_and_premium_zero() -> None:
    cals = CalendarSet()
    # When-issued: settlement before issue_date
    wi_false = TermSheet(
        id="WI-FALSE",
        issue_date=date(2026, 3, 1),
        maturity_date=date(2028, 3, 1),
        coupon=FixedCoupon(rate=Decimal("0.08")),
        frequency=2,
        day_count=DayCount.ACT_365F,
        when_issued=False,
    )
    wi_true = wi_false.model_copy(update={"id": "WI-TRUE", "when_issued": True})
    batch = compile_batch([wi_false, wi_true], cals)
    ctx = build_context(batch, date(2026, 2, 15).toordinal())
    assert ctx.status[0] == ERR_INVALID_TERMSHEET
    assert ctx.status[1] == OK
    assert float(ctx.accrued[1]) == 0.0

    # Ex-coupon window: negative accrued
    ex_bond = TermSheet(
        id="EX-CPN",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon=FixedCoupon(rate=Decimal("0.10")),
        frequency=2,
        day_count=DayCount.ACT_365F,
        bdc=BusinessDayConvention.UNADJUSTED,
        ex_coupon_days=7,
    )
    ex_batch = compile_batch([ex_bond], cals)
    # 3 days before 2026-01-15 coupon
    settle_ex = date(2026, 1, 12)
    ex_ctx = build_context(ex_batch, settle_ex.toordinal())
    assert float(ex_ctx.accrued[0]) < 0.0
    p_fast = price_from_yield(ex_ctx, 0.09)
    p_exact = price_from_yield_exact(ex_bond, settle_ex, "0.09", cals)
    assert abs(float(p_fast.clean[0]) - float(p_exact.clean)) < 1e-10

    # Zero coupon with premium redemption
    prem_zero = TermSheet(
        id="PREM-ZERO",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        coupon=ZeroCoupon(),
        frequency=0,
        day_count=DayCount.ACT_365F,
        redemption_price=Decimal("110"),
    )
    zb = compile_batch([prem_zero], cals)
    zctx = build_context(zb, date(2025, 1, 1).toordinal())
    zp = price_from_yield(zctx, 0.0)
    assert float(zp.dirty[0]) == pytest.approx(110.0, abs=1e-12)
    zsol = yield_from_price(zctx, 100.0, kind="clean")
    assert zsol.status[0] == OK


def test_unsorted_step_up_rejected() -> None:
    with pytest.raises(ValidationError):
        StepUpCoupon(
            steps=[
                StepEntry(effective_date=date(2027, 1, 1), rate=Decimal("0.09")),
                StepEntry(effective_date=date(2026, 1, 1), rate=Decimal("0.08")),
            ]
        )
