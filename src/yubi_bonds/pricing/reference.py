"""Exact 50-digit Decimal reference oracle for single-bond pricing, risk, and yield.

This module is completely independent of ``pricing.engine``, ``pricing.context``,
``pricing.yieldmodels``, and ``instruments.compile``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from yubi_bonds.config import REFERENCE_DECIMAL_PREC
from yubi_bonds.dates.calendar import CalendarSet, default_calendar_dir
from yubi_bonds.dates.daycount import dcf_exact
from yubi_bonds.dates.schedule import SchedulePeriod, generate_schedule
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


@dataclass(frozen=True)
class ExactPriceResult:
    dirty: Decimal
    clean: Decimal
    accrued: Decimal


@dataclass(frozen=True)
class ExactRiskResult:
    macaulay: Decimal
    modified: Decimal
    dv01: Decimal
    convexity: Decimal


def _exact_period_rate(sheet: TermSheet, accr_start: int) -> Decimal:
    cpn = sheet.coupon
    if isinstance(cpn, ZeroCoupon):
        return Decimal(0)
    if isinstance(cpn, FixedCoupon):
        return cpn.rate
    if isinstance(cpn, StepUpCoupon):
        dt = date.fromordinal(accr_start)
        chosen = cpn.steps[0].rate
        for step in cpn.steps:
            if step.effective_date <= dt:
                chosen = step.rate
            else:
                break
        return chosen
    if isinstance(cpn, FloatingCoupon):
        return cpn.spread
    return Decimal(0)


def _exact_flows(
    sheet: TermSheet,
    periods: list[SchedulePeriod],
) -> list[tuple[SchedulePeriod, Decimal, Decimal, Decimal, Decimal]]:
    """Return list of (period, interest, principal, rate, outstanding) in Decimal."""
    n = len(periods)
    dcfs = [
        dcf_exact(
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
    rates = [_exact_period_rate(sheet, p.accrual_start) for p in periods]
    red_scale = sheet.redemption_price / Decimal(100)
    amort = sheet.amortisation

    principals = [Decimal(0)] * n
    if isinstance(amort, Bullet):
        principals[-1] = Decimal(100) * red_scale
    elif isinstance(amort, EqualInstalments):
        cnt = amort.count if amort.count is not None else n
        inst = Decimal(100) / Decimal(cnt)
        for idx in range(n - cnt, n):
            principals[idx] = inst
        principals[-1] *= red_scale
    elif isinstance(amort, Annuity):
        period_rates = [rates[i] * dcfs[i] for i in range(n)]
        if all(r == 0 for r in period_rates):
            inst = Decimal(100) / Decimal(n)
            principals = [inst] * n
        else:
            acc = Decimal(1)
            pv_sum = Decimal(0)
            for r in period_rates:
                acc *= Decimal(1) + r
                pv_sum += Decimal(1) / acc
            pmt = Decimal(100) / pv_sum
            out = Decimal(100)
            for i in range(n):
                intr = out * period_rates[i]
                princ = pmt - intr
                principals[i] = princ
                out -= princ
            principals[-1] *= red_scale
    elif isinstance(amort, CustomPrincipal):
        pay_ords = [p.payment_date for p in periods]
        end_ords = [p.accrual_end for p in periods]
        for entry in amort.schedule:
            e_ord = entry.date.toordinal()
            amt = Decimal(100) * entry.fraction
            if e_ord in pay_ords:
                principals[pay_ords.index(e_ord)] += amt
            elif e_ord in end_ords:
                principals[end_ords.index(e_ord)] += amt
            else:
                placed = False
                for idx, p_ord in enumerate(pay_ords):
                    if p_ord >= e_ord:
                        principals[idx] += amt
                        placed = True
                        break
                if not placed:
                    principals[-1] += amt
        principals[-1] *= red_scale

    rows: list[tuple[SchedulePeriod, Decimal, Decimal, Decimal, Decimal]] = []
    out = Decimal(100)
    for i, p in enumerate(periods):
        intr = out * rates[i] * dcfs[i]
        rows.append((p, intr, principals[i], rates[i], out))
        unscaled = principals[i] / red_scale if i == n - 1 else principals[i]
        out = max(Decimal(0), out - unscaled)
    return rows


def _resolve_ym(sheet: TermSheet) -> YieldMethod:
    if sheet.yield_method is not None:
        return sheet.yield_method
    return YieldMethod.ANNUAL_ACT365 if sheet.frequency == 0 else YieldMethod.PERIODIC


def _exact_accrued_and_flows(
    sheet: TermSheet,
    settle_ord: int,
    cals: CalendarSet,
) -> tuple[Decimal, list[tuple[SchedulePeriod, Decimal, Decimal, Decimal]]]:
    cal = cals.get(sheet.calendar)
    if cal is None:
        raise ValueError(f"Calendar '{sheet.calendar}' not found")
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
    rows = _exact_flows(sheet, periods)
    n = len(rows)
    ex_days = sheet.ex_coupon_days

    accrued = Decimal(0)
    if settle_ord >= sheet.issue_date.toordinal():
        for i, (p, _intr, _princ, r, out) in enumerate(rows):
            if p.accrual_start <= settle_ord < p.accrual_end or (
                p.accrual_end <= settle_ord < p.payment_date and i == n - 1
            ):
                if ex_days > 0 and (p.payment_date - ex_days <= settle_ord < p.payment_date):
                    rem = dcf_exact(
                        settle_ord,
                        p.accrual_end,
                        sheet.day_count,
                        freq=sheet.frequency,
                        ref_start=p.accrual_start,
                        ref_end=p.accrual_end,
                        is_regular=p.is_regular,
                        is_maturity=(i == n - 1),
                        eom=sheet.eom,
                    )
                    accrued = -out * r * rem
                elif settle_ord > p.accrual_start:
                    acc_dcf = dcf_exact(
                        p.accrual_start,
                        min(settle_ord, p.accrual_end),
                        sheet.day_count,
                        freq=sheet.frequency,
                        ref_start=p.accrual_start,
                        ref_end=p.accrual_end,
                        is_regular=p.is_regular,
                        is_maturity=(i == n - 1),
                        eom=sheet.eom,
                    )
                    accrued = out * r * acc_dcf
                break

    included: list[tuple[SchedulePeriod, Decimal, Decimal, Decimal]] = []
    tau_prev = Decimal(0)
    first = True
    f_dec = Decimal(sheet.frequency)
    for i, (p, intr, princ, _r, _out) in enumerate(rows):
        if p.payment_date <= settle_ord:
            continue
        is_ex = ex_days > 0 and p.payment_date - ex_days <= settle_ord < p.payment_date
        cf_amt = princ if is_ex else (intr + princ)
        p_dcf = dcf_exact(
            p.accrual_start,
            p.accrual_end,
            sheet.day_count,
            freq=sheet.frequency,
            ref_start=p.accrual_start,
            ref_end=p.accrual_end,
            is_regular=p.is_regular,
            is_maturity=(i == n - 1),
            eom=sheet.eom,
        )
        if sheet.frequency > 0:
            if first:
                if settle_ord >= p.accrual_end:
                    tau_k = Decimal(0)
                else:
                    rem = dcf_exact(
                        settle_ord,
                        p.accrual_end,
                        sheet.day_count,
                        freq=sheet.frequency,
                        ref_start=p.accrual_start,
                        ref_end=p.accrual_end,
                        is_regular=p.is_regular,
                        is_maturity=(i == n - 1),
                        eom=sheet.eom,
                    )
                    tau_k = rem / p_dcf if (p.is_regular and p_dcf > 0) else f_dec * rem
                first = False
            else:
                tau_k = tau_prev + (Decimal(1) if p.is_regular else f_dec * p_dcf)
            tau_prev = tau_k
        else:
            tau_k = Decimal(0)
        t365_k = Decimal(p.payment_date - settle_ord) / Decimal(365)
        included.append((p, cf_amt, tau_k, t365_k))

    return accrued, included


def _eval_exact(
    ym: YieldMethod,
    freq: int,
    y_dec: Decimal,
    included: list[tuple[SchedulePeriod, Decimal, Decimal, Decimal]],
) -> tuple[Decimal, Decimal, Decimal]:
    """Return (P, dP/dy, d2P/dy2) in Decimal."""
    p_sum = Decimal(0)
    dp_sum = Decimal(0)
    d2p_sum = Decimal(0)
    f_dec = Decimal(freq if freq > 0 else 1)

    for _p, cf_amt, tau_k, t365_k in included:
        if ym == YieldMethod.PERIODIC:
            base = Decimal(1) + y_dec / f_dec
            df = base ** (-tau_k)
            ddf = -(tau_k / f_dec) * df / base
            d2df = (tau_k * (tau_k + Decimal(1)) / (f_dec * f_dec)) * df / (base * base)
        elif ym == YieldMethod.ANNUAL_ACT365:
            base = Decimal(1) + y_dec
            df = base ** (-t365_k)
            ddf = -t365_k * df / base
            d2df = t365_k * (t365_k + Decimal(1)) * df / (base * base)
        elif ym == YieldMethod.CONTINUOUS:
            df = (-y_dec * t365_k).exp()
            ddf = -t365_k * df
            d2df = t365_k * t365_k * df
        else:
            denom = Decimal(1) + y_dec * t365_k
            df = Decimal(1) / denom
            ddf = -t365_k * df * df
            d2df = Decimal(2) * t365_k * t365_k * df * df * df

        p_sum += cf_amt * df
        dp_sum += cf_amt * ddf
        d2p_sum += cf_amt * d2df

    return p_sum, dp_sum, d2p_sum


def price_from_yield_exact(
    sheet: TermSheet,
    settle: date,
    y: Decimal | float | str,
    cals: CalendarSet | None = None,
) -> ExactPriceResult:
    """Compute exact 50-digit Decimal dirty, clean, and accrued price per 100 face."""
    cal_set = cals if cals is not None else CalendarSet.from_directory(default_calendar_dir())
    with localcontext() as ctx:
        ctx.prec = REFERENCE_DECIMAL_PREC
        y_dec = Decimal(str(y)) if not isinstance(y, Decimal) else y
        accrued, included = _exact_accrued_and_flows(sheet, settle.toordinal(), cal_set)
        if not included:
            raise ValueError("Settlement date is on or after maturity")
        ym = _resolve_ym(sheet)
        dirty, _, _ = _eval_exact(ym, sheet.frequency, y_dec, included)
        return ExactPriceResult(dirty=dirty, clean=dirty - accrued, accrued=accrued)


def risk_from_yield_exact(
    sheet: TermSheet,
    settle: date,
    y: Decimal | float | str,
    cals: CalendarSet | None = None,
) -> ExactRiskResult:
    """Compute exact 50-digit Decimal Macaulay, modified duration, DV01, and convexity."""
    cal_set = cals if cals is not None else CalendarSet.from_directory(default_calendar_dir())
    with localcontext() as ctx:
        ctx.prec = REFERENCE_DECIMAL_PREC
        y_dec = Decimal(str(y)) if not isinstance(y, Decimal) else y
        _, included = _exact_accrued_and_flows(sheet, settle.toordinal(), cal_set)
        if not included:
            raise ValueError("Settlement date is on or after maturity")
        ym = _resolve_ym(sheet)
        dirty, dp, d2p = _eval_exact(ym, sheet.frequency, y_dec, included)
        dmod = -dp / dirty
        conv = d2p / dirty
        dv01 = -dp * Decimal("0.0001")
        f_dec = Decimal(sheet.frequency if sheet.frequency > 0 else 1)
        if ym == YieldMethod.PERIODIC:
            dmac = dmod * (Decimal(1) + y_dec / f_dec)
        elif ym == YieldMethod.ANNUAL_ACT365:
            dmac = dmod * (Decimal(1) + y_dec)
        else:
            dmac = dmod
        return ExactRiskResult(macaulay=dmac, modified=dmod, dv01=dv01, convexity=conv)


def yield_from_price_exact(
    sheet: TermSheet,
    settle: date,
    target: Decimal | float | str,
    kind: str = "clean",
    cals: CalendarSet | None = None,
) -> Decimal:
    """Solve exact 50-digit Decimal yield from clean or dirty price target."""
    cal_set = cals if cals is not None else CalendarSet.from_directory(default_calendar_dir())
    with localcontext() as ctx:
        ctx.prec = REFERENCE_DECIMAL_PREC
        t_dec = Decimal(str(target)) if not isinstance(target, Decimal) else target
        accrued, included = _exact_accrued_and_flows(sheet, settle.toordinal(), cal_set)
        if not included:
            raise ValueError("Settlement date is on or after maturity")
        dirty_target = t_dec + accrued if kind == "clean" else t_dec
        if dirty_target <= 0:
            raise ValueError("Dirty target must be positive")
        ym = _resolve_ym(sheet)
        f_dec = Decimal(sheet.frequency if sheet.frequency > 0 else 1)
        bound = (
            -f_dec
            if ym == YieldMethod.PERIODIC
            else (Decimal(-1) if ym == YieldMethod.ANNUAL_ACT365 else Decimal("-1e9"))
        )
        y_cur = Decimal("0.08")
        for _ in range(80):
            p_val, dp_val, _ = _eval_exact(ym, sheet.frequency, y_cur, included)
            g = p_val - dirty_target
            if abs(g) <= Decimal("1e-35") * dirty_target:
                return y_cur
            y_cand = y_cur - g / dp_val
            y_next = (y_cur + bound) / Decimal(2) if y_cand <= bound else y_cand
            if abs(y_next - y_cur) <= Decimal("1e-35") * max(Decimal(1), abs(y_next)):
                return y_next
            y_cur = y_next
        return y_cur
