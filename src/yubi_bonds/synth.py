"""Deterministic synthetic bond portfolio generator (PCG64)."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from yubi_bonds.dates.bdc import BusinessDayConvention
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.dates.schedule import StubRule
from yubi_bonds.instruments.termsheet import (
    Annuity,
    Bullet,
    EqualInstalments,
    FixedCoupon,
    TermSheet,
    ZeroCoupon,
)


def make_portfolio(
    n: int,
    seed: int = 20261205,
    base_date: date = date(2026, 12, 4),
) -> list[TermSheet]:
    """Generate n deterministic synthetic TermSheet instances using PCG64."""
    rng = np.random.Generator(np.random.PCG64(seed))

    freqs = np.array([0, 1, 2, 4, 12], dtype=np.int32)
    freq_probs = np.array([0.05, 0.35, 0.45, 0.10, 0.05])
    dcs = list(DayCount)
    bdcs = [
        BusinessDayConvention.MODIFIED_FOLLOWING,
        BusinessDayConvention.FOLLOWING,
        BusinessDayConvention.PRECEDING,
        BusinessDayConvention.UNADJUSTED,
    ]
    stubs = [
        StubRule.SHORT_FIRST,
        StubRule.LONG_FIRST,
        StubRule.SHORT_LAST,
        StubRule.LONG_LAST,
    ]

    chosen_freqs = rng.choice(freqs, size=n, p=freq_probs)
    issue_offsets = rng.integers(0, 365 * 10, size=n)  # 10-year window before base_date
    tenors = rng.integers(1, 31, size=n)  # 1 to 30 years after base_date
    cpn_bps = rng.integers(500, 1301, size=n)
    dc_idx = rng.integers(0, len(dcs), size=n)
    bdc_idx = rng.integers(0, len(bdcs), size=n)
    eom_flags = rng.random(size=n) < 0.10
    stub_flags = rng.random(size=n) < 0.05
    stub_choices = rng.integers(0, len(stubs), size=n)
    amort_draw = rng.random(size=n)

    earliest_issue = base_date - timedelta(days=365 * 10)
    sheets: list[TermSheet] = []
    for i in range(n):
        iss = earliest_issue + timedelta(days=int(issue_offsets[i]))
        mat_yr = base_date.year + int(tenors[i])
        mat = date(mat_yr, iss.month, min(iss.day, 28))
        if mat <= iss:
            mat = date(iss.year + 1, iss.month, min(iss.day, 28))

        freq = int(chosen_freqs[i])
        if freq == 0:
            cpn: FixedCoupon | ZeroCoupon = ZeroCoupon()
            amort: Bullet | EqualInstalments | Annuity = Bullet()
        else:
            cpn = FixedCoupon(rate=Decimal(int(cpn_bps[i])) / Decimal(10000))
            ad = float(amort_draw[i])
            if ad < 0.04:
                amort = EqualInstalments()
            elif ad < 0.08:
                amort = Annuity()
            else:
                amort = Bullet()

        stub = stubs[int(stub_choices[i])] if stub_flags[i] else StubRule.SHORT_FIRST
        sheets.append(
            TermSheet(
                id=f"SYNTH-{seed}-{i:06d}",
                issue_date=iss,
                maturity_date=mat,
                coupon=cpn,
                frequency=freq,
                day_count=dcs[int(dc_idx[i])],
                bdc=bdcs[int(bdc_idx[i])],
                calendar="WEEKENDS",
                eom=bool(eom_flags[i]),
                stub=stub,
                amortisation=amort,
            )
        )
    return sheets
