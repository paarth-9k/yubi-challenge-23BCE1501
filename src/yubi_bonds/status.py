"""Row-level status codes for per-bond error isolation."""

from __future__ import annotations

from enum import IntEnum


class RowStatus(IntEnum):
    """Status codes returned per bond row; one bad row never corrupts a batch."""

    OK = 0
    WARN_EXTREME_YIELD = 1
    ERR_INVALID_TERMSHEET = 2
    ERR_SETTLE_AFTER_MATURITY = 3
    ERR_INFEASIBLE_PRICE = 4
    ERR_NO_CONVERGENCE = 5
    ERR_CALENDAR_MISSING = 6


OK = RowStatus.OK
WARN_EXTREME_YIELD = RowStatus.WARN_EXTREME_YIELD
ERR_INVALID_TERMSHEET = RowStatus.ERR_INVALID_TERMSHEET
ERR_SETTLE_AFTER_MATURITY = RowStatus.ERR_SETTLE_AFTER_MATURITY
ERR_INFEASIBLE_PRICE = RowStatus.ERR_INFEASIBLE_PRICE
ERR_NO_CONVERGENCE = RowStatus.ERR_NO_CONVERGENCE
ERR_CALENDAR_MISSING = RowStatus.ERR_CALENDAR_MISSING

STATUS_NAMES: dict[int, str] = {s.value: s.name for s in RowStatus}


def is_error(code: int) -> bool:
    """Return True if the status code represents an error (not OK or warning)."""
    return code >= ERR_INVALID_TERMSHEET
