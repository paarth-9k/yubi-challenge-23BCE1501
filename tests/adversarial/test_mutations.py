"""Mutation checks proving our test suite catches real convention bugs."""

from __future__ import annotations

from datetime import date

import pytest

from tests.unit.test_dates import test_published_daycount_anchors, test_schedule_leap_eom_and_stubs
from yubi_bonds.dates import daycount


def test_mutation_daycount_off_by_one(monkeypatch: pytest.MonkeyPatch) -> None:
    orig = daycount._thirty_360_us_days

    def broken(d1: date, d2: date) -> int:
        return orig(d1, d2) + 1

    monkeypatch.setattr(daycount, "_thirty_360_us_days", broken)
    with pytest.raises(AssertionError):
        test_published_daycount_anchors()


def test_mutation_swapped_bond_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daycount, "_thirty_360_us_days", daycount._thirty_e_360_days)
    with pytest.raises(AssertionError):
        test_published_daycount_anchors()


def test_mutation_wrong_eom_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_add_months = daycount.add_months

    def broken_add_months(
        d: date, months: int, target_day: int | None = None, eom: bool = False
    ) -> date:
        return orig_add_months(d, months, target_day=target_day, eom=False)

    from yubi_bonds.dates import schedule

    monkeypatch.setattr(schedule, "add_months", broken_add_months)
    with pytest.raises(AssertionError):
        test_schedule_leap_eom_and_stubs()
