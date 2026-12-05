"""Business-day conventions and settlement-date calculation."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from yubi_bonds.dates.calendar import Calendar


class BusinessDayConvention(StrEnum):
    """Supported business-day adjustment conventions."""

    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "ModifiedFollowing"
    PRECEDING = "Preceding"
    MODIFIED_PRECEDING = "ModifiedPreceding"
    UNADJUSTED = "Unadjusted"


def _month_of_ordinal(ordinal: int) -> int:
    return date.fromordinal(ordinal).month


def adjust_date(ordinal: int, bdc: BusinessDayConvention, cal: Calendar) -> int:
    """Adjust a single ordinal date according to the business-day convention."""
    if bdc == BusinessDayConvention.UNADJUSTED:
        return ordinal
    if bdc == BusinessDayConvention.FOLLOWING:
        return cal.next_business_day(ordinal)
    if bdc == BusinessDayConvention.PRECEDING:
        return cal.prev_business_day(ordinal)
    if bdc == BusinessDayConvention.MODIFIED_FOLLOWING:
        adj = cal.next_business_day(ordinal)
        if _month_of_ordinal(adj) != _month_of_ordinal(ordinal):
            return cal.prev_business_day(ordinal)
        return adj
    if bdc == BusinessDayConvention.MODIFIED_PRECEDING:
        adj = cal.prev_business_day(ordinal)
        if _month_of_ordinal(adj) != _month_of_ordinal(ordinal):
            return cal.next_business_day(ordinal)
        return adj
    raise ValueError(f"Unsupported BusinessDayConvention: {bdc}")


def adjust_dates(
    ordinals: NDArray[np.int32],
    bdc: BusinessDayConvention,
    cal: Calendar,
) -> NDArray[np.int32]:
    """Adjust an array of ordinal dates according to the business-day convention."""
    if bdc == BusinessDayConvention.UNADJUSTED:
        return ordinals.astype(np.int32, copy=True)
    if bdc == BusinessDayConvention.FOLLOWING:
        return cal.next_business_day_vec(ordinals)
    if bdc == BusinessDayConvention.PRECEDING:
        return cal.prev_business_day_vec(ordinals)
    if bdc == BusinessDayConvention.MODIFIED_FOLLOWING:
        adj = cal.next_business_day_vec(ordinals)
        orig_months = np.array([date.fromordinal(int(x)).month for x in ordinals], dtype=np.int32)
        adj_months = np.array([date.fromordinal(int(x)).month for x in adj], dtype=np.int32)
        crossed = orig_months != adj_months
        if np.any(crossed):
            adj[crossed] = cal.prev_business_day_vec(ordinals[crossed])
        return adj
    if bdc == BusinessDayConvention.MODIFIED_PRECEDING:
        adj = cal.prev_business_day_vec(ordinals)
        orig_months = np.array([date.fromordinal(int(x)).month for x in ordinals], dtype=np.int32)
        adj_months = np.array([date.fromordinal(int(x)).month for x in adj], dtype=np.int32)
        crossed = orig_months != adj_months
        if np.any(crossed):
            adj[crossed] = cal.next_business_day_vec(ordinals[crossed])
        return adj
    raise ValueError(f"Unsupported BusinessDayConvention: {bdc}")


def settlement_date_from_trade(trade_ordinal: int, settlement_lag: int, cal: Calendar) -> int:
    """Compute settlement date ordinal as trade_date + settlement_lag business days."""
    return cal.add_business_days(trade_ordinal, settlement_lag)
