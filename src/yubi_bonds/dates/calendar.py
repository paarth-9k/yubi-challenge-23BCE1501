"""Holiday calendars and vectorised business-day lookup."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from yubi_bonds.errors import CalendarLoadError


def _weekday_from_ordinal(ordinal: int) -> int:
    """Return ISO-0 weekday (Monday=0 .. Sunday=6) from proleptic Gregorian ordinal."""
    return (ordinal - 1) % 7


def _weekdays_from_ordinals(ordinals: NDArray[np.int32]) -> NDArray[np.int32]:
    """Vectorised weekday (Monday=0 .. Sunday=6) from int32 ordinals."""
    return (ordinals - 1) % 7


@dataclass(frozen=True)
class Calendar:
    """Immutable business-day calendar backed by a sorted int32 holiday array."""

    name: str
    holidays: NDArray[np.int32]
    weekend_mask: tuple[bool, bool, bool, bool, bool, bool, bool] = (
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    )

    @classmethod
    def weekends_only(cls, name: str = "WEEKENDS") -> Calendar:
        """Return a calendar with Saturday/Sunday weekends and no holidays."""
        return cls(name=name, holidays=np.empty(0, dtype=np.int32))

    @classmethod
    def from_json_file(cls, path: Path) -> Calendar:
        """Load a calendar definition from a JSON file."""
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            name = str(raw["name"])
            weekends = [int(w) for w in raw.get("weekends", [5, 6])]
            mask = tuple(i in weekends for i in range(7))
            if len(mask) != 7:
                raise CalendarLoadError(f"Invalid weekend mask in {path}")
            hol_ordinals = sorted(
                {date.fromisoformat(d).toordinal() for d in raw.get("holidays", [])}
            )
            return cls(
                name=name,
                holidays=np.array(hol_ordinals, dtype=np.int32),
                weekend_mask=(
                    mask[0],
                    mask[1],
                    mask[2],
                    mask[3],
                    mask[4],
                    mask[5],
                    mask[6],
                ),
            )
        except CalendarLoadError:
            raise
        except Exception as exc:
            raise CalendarLoadError(f"Failed to load calendar from {path}: {exc}") from exc

    def union(self, other: Calendar, name: str | None = None) -> Calendar:
        """Return the joint calendar whose holidays/weekends are the union of both."""
        merged_holidays = np.union1d(self.holidays, other.holidays).astype(np.int32)
        merged_mask = tuple(
            a or b for a, b in zip(self.weekend_mask, other.weekend_mask, strict=True)
        )
        return Calendar(
            name=name or f"{self.name}+{other.name}",
            holidays=merged_holidays,
            weekend_mask=(
                merged_mask[0],
                merged_mask[1],
                merged_mask[2],
                merged_mask[3],
                merged_mask[4],
                merged_mask[5],
                merged_mask[6],
            ),
        )

    def is_holiday(self, ordinal: int) -> bool:
        """Return True if ordinal is in the holiday array."""
        if self.holidays.size == 0:
            return False
        idx = int(np.searchsorted(self.holidays, ordinal))
        return idx < self.holidays.size and int(self.holidays[idx]) == ordinal

    def is_business_day(self, ordinal: int) -> bool:
        """Return True if ordinal is neither a weekend nor a holiday."""
        if self.weekend_mask[_weekday_from_ordinal(ordinal)]:
            return False
        return not self.is_holiday(ordinal)

    def is_business_day_vec(self, ordinals: NDArray[np.int32]) -> NDArray[np.bool_]:
        """Vectorised business-day check for an int32 array of ordinals."""
        wd = _weekdays_from_ordinals(ordinals)
        mask_arr = np.array(self.weekend_mask, dtype=np.bool_)
        is_wknd = mask_arr[wd]
        if self.holidays.size == 0:
            return np.asarray(~is_wknd, dtype=np.bool_)
        idx = np.searchsorted(self.holidays, ordinals)
        clipped = np.minimum(idx, self.holidays.size - 1)
        is_hol = (idx < self.holidays.size) & (self.holidays[clipped] == ordinals)
        return np.asarray(~(is_wknd | is_hol), dtype=np.bool_)

    def next_business_day(self, ordinal: int) -> int:
        """Return ordinal if business day, else the next business day."""
        cur = ordinal
        while not self.is_business_day(cur):
            cur += 1
        return cur

    def prev_business_day(self, ordinal: int) -> int:
        """Return ordinal if business day, else the previous business day."""
        cur = ordinal
        while not self.is_business_day(cur):
            cur -= 1
        return cur

    def next_business_day_vec(self, ordinals: NDArray[np.int32]) -> NDArray[np.int32]:
        """Vectorised next business day (inclusive) using searchsorted + mask loop."""
        out = ordinals.astype(np.int32, copy=True)
        pending = ~self.is_business_day_vec(out)
        while np.any(pending):
            out[pending] += 1
            pending = ~self.is_business_day_vec(out)
        return out

    def prev_business_day_vec(self, ordinals: NDArray[np.int32]) -> NDArray[np.int32]:
        """Vectorised previous business day (inclusive)."""
        out = ordinals.astype(np.int32, copy=True)
        pending = ~self.is_business_day_vec(out)
        while np.any(pending):
            out[pending] -= 1
            pending = ~self.is_business_day_vec(out)
        return out

    def add_business_days(self, ordinal: int, n: int) -> int:
        """Shift ordinal by n business days (positive or negative)."""
        cur = ordinal
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        while remaining > 0:
            cur += step
            if self.is_business_day(cur):
                remaining -= 1
        return cur


class CalendarSet:
    """Registry of named calendars, supporting joint '+' names."""

    def __init__(self, calendars: Iterable[Calendar] = ()) -> None:
        self._cals: dict[str, Calendar] = {"WEEKENDS": Calendar.weekends_only()}
        for cal in calendars:
            self._cals[cal.name] = cal

    @classmethod
    def from_directory(cls, directory: Path) -> CalendarSet:
        """Load all *.json calendars from a directory."""
        cals: list[Calendar] = []
        if directory.exists():
            for path in sorted(directory.glob("*.json")):
                cals.append(Calendar.from_json_file(path))
        return cls(cals)

    def get(self, name: str) -> Calendar | None:
        """Return calendar by name, or union if '+'-separated, or None if missing."""
        if name in self._cals:
            return self._cals[name]
        if "+" in name:
            parts = [p.strip() for p in name.split("+") if p.strip()]
            resolved: list[Calendar] = []
            for part in parts:
                cal = self._cals.get(part)
                if cal is None:
                    return None
                resolved.append(cal)
            if not resolved:
                return None
            acc = resolved[0]
            for extra in resolved[1:]:
                acc = acc.union(extra, name=name)
            return acc
        return None

    def names(self) -> list[str]:
        """Return sorted list of registered calendar names."""
        return sorted(self._cals.keys())


def default_calendar_dir() -> Path:
    """Locate the shipped sample calendars directory."""
    return Path(__file__).resolve().parents[3] / "data" / "sample" / "calendars"
