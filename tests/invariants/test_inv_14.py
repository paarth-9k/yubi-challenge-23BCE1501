"""INV-14: Row isolation — 10% corrupt rows do not affect the valid 90%."""

from __future__ import annotations

from datetime import date

import numpy as np

from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield
from yubi_bonds.synth import make_portfolio


def test_inv_14_row_isolation() -> None:
    cals = CalendarSet()
    clean_sheets = make_portfolio(100, seed=42)
    settle_ord = date(2026, 12, 4).toordinal()

    clean_batch = compile_batch(clean_sheets, cals)
    clean_ctx = build_context(clean_batch, settle_ord)
    clean_p = price_from_yield(clean_ctx, 0.08)

    # Corrupt every 10th row with a missing calendar
    mixed_sheets = [
        s.model_copy(update={"calendar": "MISSING_CAL"}) if i % 10 == 0 else s
        for i, s in enumerate(clean_sheets)
    ]
    mixed_batch = compile_batch(mixed_sheets, cals)
    mixed_ctx = build_context(mixed_batch, settle_ord)
    mixed_p = price_from_yield(mixed_ctx, 0.08)

    valid_mask = np.array([i % 10 != 0 for i in range(100)])
    assert np.array_equal(mixed_p.clean[valid_mask], clean_p.clean[valid_mask])
    assert np.array_equal(mixed_p.dirty[valid_mask], clean_p.dirty[valid_mask])
    assert np.all(np.isnan(mixed_p.clean[~valid_mask]))
