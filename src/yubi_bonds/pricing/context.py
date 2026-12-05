"""SettlementContext construction (depends on CashflowBatch and settlement date)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from yubi_bonds.dates.daycount import DayCount, dcf
from yubi_bonds.instruments.compile import CODE_TO_DAY_COUNT, CashflowBatch
from yubi_bonds.status import ERR_INVALID_TERMSHEET, ERR_SETTLE_AFTER_MATURITY, OK


@dataclass(frozen=True)
class SettlementContext:
    """Precomputed settlement-dependent arrays ready for hot-path pricing/solving."""

    batch: CashflowBatch
    settle: NDArray[np.int32]
    cf: NDArray[np.float64]
    tau: NDArray[np.float64]
    t365: NDArray[np.float64]
    included: NDArray[np.bool_]
    accrued: NDArray[np.float64]
    current_rate: NDArray[np.float64]
    status: NDArray[np.int8]
    messages: tuple[str, ...]


def _compute_row_dcf(
    a: int,
    b: int,
    dc: DayCount,
    freq: int,
    ref_start: int,
    ref_end: int,
    is_regular: bool,
    is_maturity: bool,
    eom: bool,
) -> float:
    if b <= a:
        return 0.0
    return dcf(
        a,
        b,
        dc,
        freq=freq,
        ref_start=ref_start,
        ref_end=ref_end,
        is_regular=is_regular,
        is_maturity=is_maturity,
        eom=eom,
    )


def build_context(
    batch: CashflowBatch,
    settle: int | NDArray[np.int32],
) -> SettlementContext:
    """Build SettlementContext for a CashflowBatch at a given settlement ordinal(s)."""
    n_rows = batch.n_rows
    width = batch.width

    if isinstance(settle, (int, np.integer)):
        settle_arr = np.full(n_rows, int(settle), dtype=np.int32)
    else:
        settle_arr = np.asarray(settle, dtype=np.int32)
        if settle_arr.shape != (n_rows,):
            raise ValueError(f"Expected settle shape ({n_rows},), got {settle_arr.shape}")

    included = (batch.pay_date > settle_arr[None, :]) & batch.mask
    cf = batch.interest + batch.principal
    tau = np.zeros((width, n_rows), dtype=np.float64)
    t365 = np.where(included, (batch.pay_date - settle_arr[None, :]) / 365.0, 0.0)
    accrued = np.zeros(n_rows, dtype=np.float64)
    current_rate = np.zeros(n_rows, dtype=np.float64)
    status = batch.status.copy()
    messages = list(batch.messages)

    for col in range(n_rows):
        if status[col] != OK:
            included[:, col] = False
            cf[:, col] = 0.0
            continue

        s = int(settle_arr[col])
        if s < int(batch.issue_date[col]) and not bool(batch.when_issued[col]):
            status[col] = int(ERR_INVALID_TERMSHEET)
            messages[col] = "Settlement date precedes issue_date (when_issued=False)"
            included[:, col] = False
            cf[:, col] = 0.0
            continue

        if s >= int(batch.maturity_date[col]) or not np.any(included[:, col]):
            status[col] = int(ERR_SETTLE_AFTER_MATURITY)
            messages[col] = "Settlement date is on or after maturity / last payment"
            included[:, col] = False
            cf[:, col] = 0.0
            continue

        dc = CODE_TO_DAY_COUNT[int(batch.day_count[col])]
        freq = int(batch.frequency[col])
        eom = bool(batch.eom[col])
        ex_days = int(batch.ex_coupon_days[col])
        n_f = int(batch.n_flows[col])

        # Ex-coupon adjustment on included flows
        if ex_days > 0:
            for k in range(n_f):
                if included[k, col]:
                    p_k = int(batch.pay_date[k, col])
                    if p_k - ex_days <= s < p_k:
                        cf[k, col] = batch.principal[k, col]

        # Accrued interest for current period
        if s >= int(batch.issue_date[col]):
            for k in range(n_f):
                a_k = int(batch.accr_start[k, col])
                e_k = int(batch.accr_end[k, col])
                p_k = int(batch.pay_date[k, col])
                if a_k <= s < e_k or (e_k <= s < p_k and k == n_f - 1):
                    r_k = float(batch.rate[k, col])
                    out_k = float(batch.outstanding[k, col])
                    current_rate[col] = r_k
                    is_reg = bool(batch.is_regular[k, col])
                    is_mat = k == n_f - 1
                    if ex_days > 0 and (p_k - ex_days <= s < p_k):
                        rem = _compute_row_dcf(s, e_k, dc, freq, a_k, e_k, is_reg, is_mat, eom)
                        accrued[col] = -out_k * r_k * rem
                    elif s > a_k:
                        acc_dcf = _compute_row_dcf(
                            a_k, min(s, e_k), dc, freq, a_k, e_k, is_reg, is_mat, eom
                        )
                        accrued[col] = out_k * r_k * acc_dcf
                    break

        # ICMA exponents tau_k for included flows
        first_idx = -1
        for k in range(n_f):
            if included[k, col]:
                first_idx = k
                break
        if first_idx >= 0 and freq > 0:
            a_0 = int(batch.accr_start[first_idx, col])
            e_0 = int(batch.accr_end[first_idx, col])
            is_reg_0 = bool(batch.is_regular[first_idx, col])
            is_mat_0 = first_idx == n_f - 1
            if s >= e_0:
                w = 0.0
            else:
                rem_dcf = _compute_row_dcf(
                    s, e_0, dc, freq, a_0, e_0, is_reg_0, is_mat_0, eom
                )
                period_dcf = float(batch.dcf_period[first_idx, col])
                if is_reg_0 and period_dcf > 0.0:
                    w = rem_dcf / period_dcf
                else:
                    w = freq * rem_dcf
            tau[first_idx, col] = w
            prev_tau = w
            for k in range(first_idx + 1, n_f):
                if included[k, col]:
                    if bool(batch.is_regular[k, col]):
                        prev_tau += 1.0
                    else:
                        prev_tau += freq * float(batch.dcf_period[k, col])
                    tau[k, col] = prev_tau

        cf[:, col] = np.where(included[:, col], cf[:, col], 0.0)

    return SettlementContext(
        batch=batch,
        settle=settle_arr,
        cf=cf,
        tau=tau,
        t365=t365,
        included=included,
        accrued=accrued,
        current_rate=current_rate,
        status=status,
        messages=tuple(messages),
    )
