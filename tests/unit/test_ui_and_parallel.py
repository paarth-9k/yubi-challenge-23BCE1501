"""Tests for static UI serving and multi-worker deterministic pricing."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
from fastapi.testclient import TestClient

from yubi_bonds.api.app import app
from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield
from yubi_bonds.synth import make_portfolio


def _worker_price(args: tuple[list, int]) -> np.ndarray:
    sheets, settle_ord = args
    batch = compile_batch(sheets, CalendarSet())
    ctx = build_context(batch, settle_ord)
    return price_from_yield(ctx, 0.085).clean


def test_ui_served_at_root() -> None:
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "yubi_bonds" in r.text
    assert "Deterministic Fixed-Income Engine" in r.text


def test_parallel_workers_bit_identical() -> None:
    sheets = make_portfolio(120, seed=77)
    settle_ord = date(2026, 12, 4).toordinal()
    single = _worker_price((sheets, settle_ord))

    chunks = [(sheets[i : i + 30], settle_ord) for i in range(0, 120, 30)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        parts = list(pool.map(_worker_price, chunks))
    merged = np.concatenate(parts)
    assert np.array_equal(single, merged)
