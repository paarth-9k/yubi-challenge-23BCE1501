"""INV-13: Invalid inputs rejected with typed row errors; no NaN/inf in valid rows."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from pydantic import ValidationError

from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import FixedCoupon, TermSheet
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield, yield_from_price
from yubi_bonds.status import (
    ERR_CALENDAR_MISSING,
    ERR_INFEASIBLE_PRICE,
    ERR_SETTLE_AFTER_MATURITY,
    OK,
)


def test_inv_13_invalid_inputs_rejected() -> None:
    with pytest.raises(ValidationError):
        TermSheet(
            id="BAD-DATES",
            issue_date=date(2028, 1, 1),
            maturity_date=date(2025, 1, 1),
            coupon=FixedCoupon(rate=Decimal("0.08")),
            frequency=2,
            day_count=DayCount.ACT_365F,
        )

    missing_cal = TermSheet(
        id="NO-CAL",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon=FixedCoupon(rate=Decimal("0.08")),
        frequency=2,
        day_count=DayCount.ACT_365F,
        calendar="NONEXISTENT",
    )
    valid = TermSheet(
        id="GOOD",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon=FixedCoupon(rate=Decimal("0.08")),
        frequency=2,
        day_count=DayCount.ACT_365F,
    )
    batch = compile_batch([missing_cal, valid], CalendarSet())
    assert batch.status[0] == ERR_CALENDAR_MISSING
    assert batch.status[1] == OK

    ctx = build_context(batch, date(2026, 1, 1).toordinal())
    p = price_from_yield(ctx, 0.08)
    assert np.isfinite(p.clean[1])

    # Settlement after maturity
    ctx_late = build_context(batch, date(2030, 1, 1).toordinal())
    assert ctx_late.status[1] == ERR_SETTLE_AFTER_MATURITY

    # Non-positive price target
    sol = yield_from_price(ctx, np.array([100.0, -5.0]), kind="dirty")
    assert sol.status[1] == ERR_INFEASIBLE_PRICE
