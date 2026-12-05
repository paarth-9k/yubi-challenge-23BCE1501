"""INV-08: Determinism D1 and D2 across runs, batch sizes, and row permutations."""

from __future__ import annotations

from datetime import date

import numpy as np

from yubi_bonds.dates.calendar import CalendarSet
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.io.writers import canonical_json, digest, format_result_row
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield
from yubi_bonds.status import STATUS_NAMES
from yubi_bonds.synth import make_portfolio


def _run_batched(sheets: list, batch_size: int, settle_ord: int) -> dict[str, dict]:
    cals = CalendarSet()
    out: dict[str, dict] = {}
    for start in range(0, len(sheets), batch_size):
        sub = sheets[start : start + batch_size]
        batch = compile_batch(sub, cals)
        ctx = build_context(batch, settle_ord)
        p = price_from_yield(ctx, 0.085)
        for i, s in enumerate(sub):
            out[s.id] = format_result_row(
                row_id=s.id,
                status_name=STATUS_NAMES[int(p.status[i])],
                message=ctx.messages[i],
                settlement_date="2026-12-04",
                clean=float(p.clean[i]),
                dirty=float(p.dirty[i]),
                accrued=float(p.accrued[i]),
            )
    return out


def test_inv_08_determinism_batch_and_permutation() -> None:
    sheets = make_portfolio(120, seed=99)
    settle_ord = date(2026, 12, 4).toordinal()

    base = _run_batched(sheets, batch_size=120, settle_ord=settle_ord)
    base_digest = digest(canonical_json(base))

    # D2: different batch sizes (1, 7, 64) produce bit-identical digests
    for bs in (1, 7, 64):
        other = _run_batched(sheets, batch_size=bs, settle_ord=settle_ord)
        assert digest(canonical_json(other)) == base_digest

    # D2: row permutation permutes outputs and nothing else
    rng = np.random.Generator(np.random.PCG64(123))
    perm = rng.permutation(len(sheets))
    shuffled = [sheets[int(i)] for i in perm]
    shuf_out = _run_batched(shuffled, batch_size=32, settle_ord=settle_ord)
    assert digest(canonical_json(shuf_out)) == base_digest
