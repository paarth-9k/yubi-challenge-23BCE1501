"""INV-07: Day-count convention invariants."""

from __future__ import annotations

from datetime import date

from hypothesis import given
from hypothesis import strategies as st

from yubi_bonds.dates.daycount import DayCount, dcf, dcf_exact


@given(
    d0_off=st.integers(min_value=0, max_value=7000),
    d1_off=st.integers(min_value=1, max_value=2000),
    d2_off=st.integers(min_value=1, max_value=2000),
    conv=st.sampled_from(list(DayCount)),
)
def test_inv_07_daycount_invariants(
    d0_off: int,
    d1_off: int,
    d2_off: int,
    conv: DayCount,
) -> None:
    base = date(2000, 1, 1).toordinal()
    a = base + d0_off
    b = a + d1_off
    c = b + d2_off

    assert dcf(a, a, conv) == 0.0
    assert dcf(a, b, conv) >= 0.0
    assert dcf_exact(a, a, conv) == 0
    assert dcf_exact(a, b, conv) >= 0

    if conv == DayCount.ACT_ACT_ISDA:
        lhs = dcf(a, c, conv)
        rhs = dcf(a, b, conv) + dcf(b, c, conv)
        assert abs(lhs - rhs) < 1e-14
