"""Callable and puttable bond pricing: YTC, YTP, YTW, and Price-to-Worst."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from yubi_bonds.dates.calendar import CalendarSet, default_calendar_dir
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import CallPut, TermSheet
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield, yield_from_price
from yubi_bonds.status import OK, WARN_EXTREME_YIELD


@dataclass(frozen=True)
class OptionScenarioResult:
    label: str
    exercise_date: date
    exercise_price: float
    yield_val: float
    clean_price: float


@dataclass(frozen=True)
class WorstResult:
    ytm: float
    ytc: float | None
    ytp: float | None
    ytw: float
    binding_label: str
    scenarios: tuple[OptionScenarioResult, ...]


def _truncate_sheet_for_exercise(sheet: TermSheet, opt: CallPut) -> TermSheet:
    return sheet.model_copy(
        update={
            "id": f"{sheet.id}@{opt.type.upper()}-{opt.date.isoformat()}",
            "maturity_date": opt.date,
            "redemption_price": opt.price,
            "options": [],
        }
    )


def yield_to_worst(
    sheet: TermSheet,
    settle: date,
    clean_target: float,
    cals: CalendarSet | None = None,
) -> WorstResult:
    """Compute YTM, YTC, YTP, and Yield-to-Worst from a clean price target."""
    cal_set = cals if cals is not None else CalendarSet.from_directory(default_calendar_dir())
    s_ord = settle.toordinal()

    candidates: list[tuple[str, date, float, TermSheet]] = [
        ("maturity", sheet.maturity_date, float(sheet.redemption_price), sheet)
    ]
    for opt in sheet.options:
        if opt.date > settle and opt.date <= sheet.maturity_date:
            label = f"{opt.type}@{opt.date.isoformat()}"
            candidates.append(
                (label, opt.date, float(opt.price), _truncate_sheet_for_exercise(sheet, opt))
            )

    sub_sheets = [c[3] for c in candidates]
    batch = compile_batch(sub_sheets, cal_set)
    ctx = build_context(batch, s_ord)
    sol = yield_from_price(ctx, clean_target, kind="clean")

    scenarios: list[OptionScenarioResult] = []
    call_yields: list[float] = []
    put_yields: list[float] = []
    ytm_val = float("nan")
    best_y = float("inf")
    best_label = "maturity"

    for idx, (label, ex_dt, ex_px, _) in enumerate(candidates):
        if sol.status[idx] not in (OK, WARN_EXTREME_YIELD):
            continue
        yv = float(sol.yield_val[idx])
        scenarios.append(
            OptionScenarioResult(
                label=label,
                exercise_date=ex_dt,
                exercise_price=ex_px,
                yield_val=yv,
                clean_price=clean_target,
            )
        )
        if label == "maturity":
            ytm_val = yv
        elif label.startswith("call@"):
            call_yields.append(yv)
        elif label.startswith("put@"):
            put_yields.append(yv)

        # YTW = min over maturity and all calls dated after S (put is holder's right)
        if (label == "maturity" or label.startswith("call@")) and yv < best_y:
            best_y = yv
            best_label = label

    return WorstResult(
        ytm=ytm_val,
        ytc=min(call_yields) if call_yields else None,
        ytp=min(put_yields) if put_yields else None,
        ytw=best_y,
        binding_label=best_label,
        scenarios=tuple(scenarios),
    )


def price_to_worst(
    sheet: TermSheet,
    settle: date,
    quoted_yield: float,
    cals: CalendarSet | None = None,
) -> OptionScenarioResult:
    """Compute Price-to-Worst (minimum scenario clean price) at a quoted yield."""
    cal_set = cals if cals is not None else CalendarSet.from_directory(default_calendar_dir())
    s_ord = settle.toordinal()
    candidates: list[tuple[str, date, float, TermSheet]] = [
        ("maturity", sheet.maturity_date, float(sheet.redemption_price), sheet)
    ]
    for opt in sheet.options:
        if opt.date > settle and opt.date <= sheet.maturity_date and opt.type == "call":
            candidates.append(
                (
                    f"call@{opt.date.isoformat()}",
                    opt.date,
                    float(opt.price),
                    _truncate_sheet_for_exercise(sheet, opt),
                )
            )
    batch = compile_batch([c[3] for c in candidates], cal_set)
    ctx = build_context(batch, s_ord)
    prices = price_from_yield(ctx, quoted_yield)
    best_idx = 0
    best_clean = float("inf")
    for idx in range(len(candidates)):
        if prices.status[idx] == OK and float(prices.clean[idx]) < best_clean:
            best_clean = float(prices.clean[idx])
            best_idx = idx
    label, ex_dt, ex_px, _ = candidates[best_idx]
    return OptionScenarioResult(
        label=label,
        exercise_date=ex_dt,
        exercise_price=ex_px,
        yield_val=quoted_yield,
        clean_price=best_clean,
    )
