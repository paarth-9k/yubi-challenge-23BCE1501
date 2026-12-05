"""Cold-path compilation from TermSheet to flow-major CashflowBatch arrays."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from yubi_bonds.config import FLOW_BUCKETS
from yubi_bonds.dates.calendar import Calendar, CalendarSet
from yubi_bonds.dates.daycount import DayCount, dcf
from yubi_bonds.dates.schedule import SchedulePeriod, ScheduleValidationError, generate_schedule
from yubi_bonds.instruments.termsheet import (
    Annuity,
    Bullet,
    CustomPrincipal,
    EqualInstalments,
    FixedCoupon,
    FloatingCoupon,
    StepUpCoupon,
    TermSheet,
    YieldMethod,
    ZeroCoupon,
)
from yubi_bonds.status import ERR_CALENDAR_MISSING, ERR_INVALID_TERMSHEET, OK

DAY_COUNT_LIST: tuple[DayCount, ...] = tuple(DayCount)
DAY_COUNT_TO_CODE: dict[DayCount, int] = {dc: idx for idx, dc in enumerate(DAY_COUNT_LIST)}
CODE_TO_DAY_COUNT: dict[int, DayCount] = {idx: dc for idx, dc in enumerate(DAY_COUNT_LIST)}

YIELD_METHOD_LIST: tuple[YieldMethod, ...] = tuple(YieldMethod)
YIELD_METHOD_TO_CODE: dict[YieldMethod, int] = {ym: idx for idx, ym in enumerate(YIELD_METHOD_LIST)}
CODE_TO_YIELD_METHOD: dict[int, YieldMethod] = {idx: ym for idx, ym in enumerate(YIELD_METHOD_LIST)}


def _bucket_width(max_flows: int) -> int:
    if max_flows <= 0:
        return 1
    for b in FLOW_BUCKETS:
        if max_flows <= b:
            return b
    return max_flows


def _resolve_yield_method(sheet: TermSheet, periods: list[SchedulePeriod]) -> YieldMethod:
    if sheet.yield_method is not None:
        return sheet.yield_method
    if sheet.frequency == 0:
        return YieldMethod.ANNUAL_ACT365
    if any(not p.is_regular for p in periods):
        return YieldMethod.PERIODIC
    return YieldMethod.PERIODIC


def _period_rate(sheet: TermSheet, accr_start: int) -> float:
    cpn = sheet.coupon
    if isinstance(cpn, ZeroCoupon):
        return 0.0
    if isinstance(cpn, FixedCoupon):
        return float(cpn.rate)
    if isinstance(cpn, StepUpCoupon):
        start_dt = date.fromordinal(accr_start)
        chosen = float(cpn.steps[0].rate)
        for step in cpn.steps:
            if step.effective_date <= start_dt:
                chosen = float(step.rate)
            else:
                break
        return chosen
    if isinstance(cpn, FloatingCoupon):
        return float(cpn.spread)
    return 0.0


def _compute_principal_and_interest(
    sheet: TermSheet,
    periods: list[SchedulePeriod],
    dcfs: list[float],
) -> tuple[list[float], list[float], list[float], list[float]]:
    n = len(periods)
    rates = [_period_rate(sheet, p.accrual_start) for p in periods]
    redemption_scale = float(sheet.redemption_price) / 100.0
    amort = sheet.amortisation

    principals = [0.0] * n
    if isinstance(amort, Bullet):
        principals[-1] = 100.0 * redemption_scale
    elif isinstance(amort, EqualInstalments):
        cnt = amort.count if amort.count is not None else n
        if cnt > n:
            raise ScheduleValidationError(
                f"EqualInstalments count ({cnt}) exceeds number of periods ({n})"
            )
        inst = 100.0 / cnt
        for idx in range(n - cnt, n):
            principals[idx] = inst
        principals[-1] *= redemption_scale
    elif isinstance(amort, Annuity):
        period_rates = [rates[i] * dcfs[i] for i in range(n)]
        if all(r == 0.0 for r in period_rates):
            inst = 100.0 / n
            principals = [inst] * n
        else:
            disc_factors: list[float] = []
            acc = 1.0
            for r in period_rates:
                acc *= 1.0 + r
                disc_factors.append(acc)
            pv_sum = sum(1.0 / d for d in disc_factors)
            pmt = 100.0 / pv_sum
            out = 100.0
            for i in range(n):
                interest_i = out * period_rates[i]
                princ_i = pmt - interest_i
                principals[i] = princ_i
                out -= princ_i
            principals[-1] *= redemption_scale
    elif isinstance(amort, CustomPrincipal):
        pay_ords = [p.payment_date for p in periods]
        end_ords = [p.accrual_end for p in periods]
        for entry in amort.schedule:
            e_ord = entry.date.toordinal()
            amt = 100.0 * float(entry.fraction)
            if e_ord in pay_ords:
                principals[pay_ords.index(e_ord)] += amt
            elif e_ord in end_ords:
                principals[end_ords.index(e_ord)] += amt
            else:
                # Assign to nearest period >= e_ord
                placed = False
                for idx, p_ord in enumerate(pay_ords):
                    if p_ord >= e_ord:
                        principals[idx] += amt
                        placed = True
                        break
                if not placed:
                    principals[-1] += amt
        principals[-1] *= redemption_scale

    interests: list[float] = []
    outstandings: list[float] = []
    outstanding = 100.0
    for i in range(n):
        outstandings.append(outstanding)
        interests.append(outstanding * rates[i] * dcfs[i])
        unscaled_p = principals[i] / redemption_scale if i == n - 1 else principals[i]
        outstanding = max(0.0, outstanding - unscaled_p)

    return interests, principals, rates, outstandings


@dataclass(frozen=True)
class _CompiledBond:
    id: str
    pay_date: NDArray[np.int32]
    accr_start: NDArray[np.int32]
    accr_end: NDArray[np.int32]
    dcf_period: NDArray[np.float64]
    interest: NDArray[np.float64]
    principal: NDArray[np.float64]
    rate: NDArray[np.float64]
    outstanding: NDArray[np.float64]
    is_regular: NDArray[np.bool_]
    day_count_code: int
    frequency: int
    yield_method_code: int
    ex_coupon_days: int
    eom: bool
    issue_date: int
    maturity_date: int
    redemption_price: float
    when_issued: bool
    status: int
    message: str


_COMPILE_CACHE: dict[str, _CompiledBond] = {}


def _cache_key(sheet: TermSheet, cal: Calendar) -> str:
    payload = sheet.model_dump(mode="json")
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    cal_bytes = cal.holidays.tobytes() + bytes(cal.weekend_mask)
    return hashlib.sha256(raw + b"|" + cal_bytes).hexdigest()


def _compile_single(sheet: TermSheet, cals: CalendarSet) -> _CompiledBond:
    cal = cals.get(sheet.calendar)
    if cal is None:
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=np.bool_)
        return _CompiledBond(
            id=sheet.id,
            pay_date=empty_i,
            accr_start=empty_i,
            accr_end=empty_i,
            dcf_period=empty_f,
            interest=empty_f,
            principal=empty_f,
            rate=empty_f,
            outstanding=empty_f,
            is_regular=empty_b,
            day_count_code=DAY_COUNT_TO_CODE[sheet.day_count],
            frequency=sheet.frequency,
            yield_method_code=YIELD_METHOD_TO_CODE[
                sheet.yield_method or YieldMethod.PERIODIC
            ],
            ex_coupon_days=sheet.ex_coupon_days,
            eom=sheet.eom,
            issue_date=sheet.issue_date.toordinal(),
            maturity_date=sheet.maturity_date.toordinal(),
            redemption_price=float(sheet.redemption_price),
            when_issued=sheet.when_issued,
            status=int(ERR_CALENDAR_MISSING),
            message=f"Calendar '{sheet.calendar}' not found",
        )

    key = _cache_key(sheet, cal)
    cached = _COMPILE_CACHE.get(key)
    if cached is not None and cached.id == sheet.id:
        return cached

    try:
        periods = generate_schedule(
            issue_date=sheet.issue_date,
            maturity_date=sheet.maturity_date,
            frequency=sheet.frequency,
            calendar=cal,
            bdc=sheet.bdc,
            eom=sheet.eom,
            stub=sheet.stub,
            first_coupon_date=sheet.first_coupon_date,
            accrual_adjusted=sheet.accrual_adjusted,
        )
        n = len(periods)
        dcfs = [
            dcf(
                p.accrual_start,
                p.accrual_end,
                sheet.day_count,
                freq=sheet.frequency,
                ref_start=p.accrual_start,
                ref_end=p.accrual_end,
                is_regular=p.is_regular,
                is_maturity=(i == n - 1),
                stub_side=p.stub_side,
                eom=sheet.eom,
            )
            for i, p in enumerate(periods)
        ]
        interests, principals, rates, outstandings = _compute_principal_and_interest(
            sheet, periods, dcfs
        )
        ym = _resolve_yield_method(sheet, periods)
    except (ScheduleValidationError, ValueError) as exc:
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=np.bool_)
        return _CompiledBond(
            id=sheet.id,
            pay_date=empty_i,
            accr_start=empty_i,
            accr_end=empty_i,
            dcf_period=empty_f,
            interest=empty_f,
            principal=empty_f,
            rate=empty_f,
            outstanding=empty_f,
            is_regular=empty_b,
            day_count_code=DAY_COUNT_TO_CODE[sheet.day_count],
            frequency=sheet.frequency,
            yield_method_code=YIELD_METHOD_TO_CODE[
                sheet.yield_method or YieldMethod.PERIODIC
            ],
            ex_coupon_days=sheet.ex_coupon_days,
            eom=sheet.eom,
            issue_date=sheet.issue_date.toordinal(),
            maturity_date=sheet.maturity_date.toordinal(),
            redemption_price=float(sheet.redemption_price),
            when_issued=sheet.when_issued,
            status=int(ERR_INVALID_TERMSHEET),
            message=str(exc),
        )

    compiled = _CompiledBond(
        id=sheet.id,
        pay_date=np.array([p.payment_date for p in periods], dtype=np.int32),
        accr_start=np.array([p.accrual_start for p in periods], dtype=np.int32),
        accr_end=np.array([p.accrual_end for p in periods], dtype=np.int32),
        dcf_period=np.array(dcfs, dtype=np.float64),
        interest=np.array(interests, dtype=np.float64),
        principal=np.array(principals, dtype=np.float64),
        rate=np.array(rates, dtype=np.float64),
        outstanding=np.array(outstandings, dtype=np.float64),
        is_regular=np.array([p.is_regular for p in periods], dtype=np.bool_),
        day_count_code=DAY_COUNT_TO_CODE[sheet.day_count],
        frequency=sheet.frequency,
        yield_method_code=YIELD_METHOD_TO_CODE[ym],
        ex_coupon_days=sheet.ex_coupon_days,
        eom=sheet.eom,
        issue_date=sheet.issue_date.toordinal(),
        maturity_date=sheet.maturity_date.toordinal(),
        redemption_price=float(sheet.redemption_price),
        when_issued=sheet.when_issued,
        status=int(OK),
        message="OK",
    )
    if len(_COMPILE_CACHE) < 100_000:
        _COMPILE_CACHE[key] = compiled
    return compiled


@dataclass(frozen=True)
class CashflowBatch:
    """Flow-major [width, rows] compiled cash-flow arrays for a batch of bonds."""

    ids: tuple[str, ...]
    pay_date: NDArray[np.int32]
    accr_start: NDArray[np.int32]
    accr_end: NDArray[np.int32]
    dcf_period: NDArray[np.float64]
    interest: NDArray[np.float64]
    principal: NDArray[np.float64]
    rate: NDArray[np.float64]
    outstanding: NDArray[np.float64]
    is_regular: NDArray[np.bool_]
    mask: NDArray[np.bool_]
    day_count: NDArray[np.int8]
    frequency: NDArray[np.int32]
    yield_method: NDArray[np.int8]
    ex_coupon_days: NDArray[np.int32]
    eom: NDArray[np.bool_]
    issue_date: NDArray[np.int32]
    maturity_date: NDArray[np.int32]
    redemption_price: NDArray[np.float64]
    when_issued: NDArray[np.bool_]
    status: NDArray[np.int8]
    messages: tuple[str, ...]
    n_flows: NDArray[np.int32]

    @property
    def n_rows(self) -> int:
        return len(self.ids)

    @property
    def width(self) -> int:
        return int(self.pay_date.shape[0])


def compile_batch(sheets: Sequence[TermSheet], cals: CalendarSet) -> CashflowBatch:
    """Compile a sequence of TermSheet objects into a flow-major CashflowBatch."""
    compiled_list = [_compile_single(s, cals) for s in sheets]
    n_rows = len(compiled_list)
    max_flows = max((int(c.pay_date.size) for c in compiled_list), default=0)
    width = _bucket_width(max_flows)

    pay_date = np.zeros((width, n_rows), dtype=np.int32)
    accr_start = np.zeros((width, n_rows), dtype=np.int32)
    accr_end = np.zeros((width, n_rows), dtype=np.int32)
    dcf_period = np.zeros((width, n_rows), dtype=np.float64)
    interest = np.zeros((width, n_rows), dtype=np.float64)
    principal = np.zeros((width, n_rows), dtype=np.float64)
    rate = np.zeros((width, n_rows), dtype=np.float64)
    outstanding = np.zeros((width, n_rows), dtype=np.float64)
    is_regular = np.zeros((width, n_rows), dtype=np.bool_)
    mask = np.zeros((width, n_rows), dtype=np.bool_)

    day_count = np.zeros(n_rows, dtype=np.int8)
    frequency = np.zeros(n_rows, dtype=np.int32)
    yield_method = np.zeros(n_rows, dtype=np.int8)
    ex_coupon_days = np.zeros(n_rows, dtype=np.int32)
    eom = np.zeros(n_rows, dtype=np.bool_)
    issue_date = np.zeros(n_rows, dtype=np.int32)
    maturity_date = np.zeros(n_rows, dtype=np.int32)
    redemption_price = np.zeros(n_rows, dtype=np.float64)
    when_issued = np.zeros(n_rows, dtype=np.bool_)
    status = np.zeros(n_rows, dtype=np.int8)
    n_flows = np.zeros(n_rows, dtype=np.int32)
    ids: list[str] = []
    messages: list[str] = []

    for col, c in enumerate(compiled_list):
        ids.append(c.id)
        messages.append(c.message)
        day_count[col] = c.day_count_code
        frequency[col] = c.frequency
        yield_method[col] = c.yield_method_code
        ex_coupon_days[col] = c.ex_coupon_days
        eom[col] = c.eom
        issue_date[col] = c.issue_date
        maturity_date[col] = c.maturity_date
        redemption_price[col] = c.redemption_price
        when_issued[col] = c.when_issued
        status[col] = c.status
        k = int(c.pay_date.size)
        n_flows[col] = k
        if k > 0 and c.status == OK:
            pay_date[:k, col] = c.pay_date
            accr_start[:k, col] = c.accr_start
            accr_end[:k, col] = c.accr_end
            dcf_period[:k, col] = c.dcf_period
            interest[:k, col] = c.interest
            principal[:k, col] = c.principal
            rate[:k, col] = c.rate
            outstanding[:k, col] = c.outstanding
            is_regular[:k, col] = c.is_regular
            mask[:k, col] = True

    return CashflowBatch(
        ids=tuple(ids),
        pay_date=pay_date,
        accr_start=accr_start,
        accr_end=accr_end,
        dcf_period=dcf_period,
        interest=interest,
        principal=principal,
        rate=rate,
        outstanding=outstanding,
        is_regular=is_regular,
        mask=mask,
        day_count=day_count,
        frequency=frequency,
        yield_method=yield_method,
        ex_coupon_days=ex_coupon_days,
        eom=eom,
        issue_date=issue_date,
        maturity_date=maturity_date,
        redemption_price=redemption_price,
        when_issued=when_issued,
        status=status,
        messages=tuple(messages),
        n_flows=n_flows,
    )
