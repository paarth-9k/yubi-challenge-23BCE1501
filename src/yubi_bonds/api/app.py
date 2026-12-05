"""Stateless FastAPI application for yubi_bonds."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from yubi_bonds import __version__
from yubi_bonds.api.schemas import (
    BatchPriceRequest,
    CurveBootstrapRequest,
    DemandClearRequest,
    DemandFitRequest,
    PriceRequest,
    ScheduleRequest,
)
from yubi_bonds.curves.bootstrap import bootstrap_par
from yubi_bonds.curves.curve import Curve
from yubi_bonds.curves.interpolation import InterpMethod
from yubi_bonds.curves.spreads import price_on_curve
from yubi_bonds.dates.bdc import BusinessDayConvention
from yubi_bonds.dates.calendar import CalendarSet, default_calendar_dir
from yubi_bonds.dates.daycount import DayCount, dcf
from yubi_bonds.dates.schedule import generate_schedule
from yubi_bonds.demand.bookbuild import clearing_yield
from yubi_bonds.demand.elasticity import elasticity, fit_demand
from yubi_bonds.errors import InvalidCurveError
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import TermSheet, YieldMethod
from yubi_bonds.io.adapters import adapt_term_sheet_row
from yubi_bonds.io.writers import canonical_json, digest, format_result_row
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield, risk_from_yield, yield_from_price
from yubi_bonds.status import OK, STATUS_NAMES, WARN_EXTREME_YIELD

app = FastAPI(title="yubi_bonds Pricing Engine", version=__version__)


def _cals() -> CalendarSet:
    return CalendarSet.from_directory(default_calendar_dir())


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    ui_path = Path(__file__).resolve().parents[1] / "ui" / "index.html"
    if ui_path.exists():
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>yubi_bonds API</h1><p>See <a href='/docs'>/docs</a>.</p>")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/v1/conventions")
def conventions() -> dict[str, list[str]]:
    return {
        "day_counts": [d.value for d in DayCount],
        "bdcs": [b.value for b in BusinessDayConvention],
        "yield_methods": [y.value for y in YieldMethod],
        "interpolation_methods": [m.value for m in InterpMethod],
        "calendars": _cals().names(),
    }


@app.post("/v1/schedule")
def schedule_endpoint(req: ScheduleRequest) -> dict[str, Any]:
    cals = _cals()
    cal = cals.get(req.term_sheet.calendar)
    if cal is None:
        raise HTTPException(
            status_code=422, detail=f"Calendar '{req.term_sheet.calendar}' not found"
        )
    periods = generate_schedule(
        issue_date=req.term_sheet.issue_date,
        maturity_date=req.term_sheet.maturity_date,
        frequency=req.term_sheet.frequency,
        calendar=cal,
        bdc=req.term_sheet.bdc,
        eom=req.term_sheet.eom,
        stub=req.term_sheet.stub,
        first_coupon_date=req.term_sheet.first_coupon_date,
        accrual_adjusted=req.term_sheet.accrual_adjusted,
    )
    s_ord = req.settlement_date.toordinal() if req.settlement_date else None
    batch = compile_batch([req.term_sheet], cals)
    flows = []
    for i, p in enumerate(periods):
        if s_ord is not None and p.payment_date <= s_ord:
            continue
        val_dcf = dcf(
            p.accrual_start,
            p.accrual_end,
            req.term_sheet.day_count,
            freq=req.term_sheet.frequency,
            ref_start=p.accrual_start,
            ref_end=p.accrual_end,
            is_regular=p.is_regular,
            is_maturity=(i == len(periods) - 1),
            stub_side=p.stub_side,
            eom=req.term_sheet.eom,
        )
        flows.append(
            {
                "period": i + 1,
                "accrual_start": date.fromordinal(p.accrual_start).isoformat(),
                "accrual_end": date.fromordinal(p.accrual_end).isoformat(),
                "payment_date": date.fromordinal(p.payment_date).isoformat(),
                "is_regular": p.is_regular,
                "dcf": round(val_dcf, 10),
                "interest": round(float(batch.interest[i, 0]), 6),
                "principal": round(float(batch.principal[i, 0]), 6),
            }
        )
    return {"id": req.term_sheet.id, "flows": flows}


@app.post("/v1/price")
def price_endpoint(req: PriceRequest) -> dict[str, Any]:
    cals = _cals()
    batch = compile_batch([req.term_sheet], cals)
    ctx = build_context(batch, req.settlement_date.toordinal())
    if ctx.status[0] != OK:
        return format_result_row(
            row_id=req.term_sheet.id,
            status_name=STATUS_NAMES[int(ctx.status[0])],
            message=ctx.messages[0],
            settlement_date=req.settlement_date.isoformat(),
        )

    if req.yield_val is not None:
        y = req.yield_val
        p = price_from_yield(ctx, y)
        rk = risk_from_yield(ctx, y)
        st_code = int(p.status[0])
        msg = ctx.messages[0]
    elif req.z_spread_bp is not None:
        assert req.curve_tenors is not None and req.curve_zeros is not None
        curve = Curve.from_zero_rates(req.settlement_date, req.curve_tenors, req.curve_zeros)
        p = price_on_curve(ctx, curve, spread_s=req.z_spread_bp / 10000.0)
        sol = yield_from_price(ctx, float(p.clean[0]), kind="clean")
        y = float(sol.yield_val[0])
        rk = risk_from_yield(ctx, y)
        st_code = int(sol.status[0])
        msg = sol.messages[0]
    else:
        kind = "clean" if req.clean_price is not None else "dirty"
        target = float(req.clean_price if req.clean_price is not None else req.dirty_price)
        sol = yield_from_price(ctx, target, kind=kind)
        st_code = int(sol.status[0])
        msg = sol.messages[0]
        if st_code not in (OK, WARN_EXTREME_YIELD):
            return format_result_row(
                row_id=req.term_sheet.id,
                status_name=STATUS_NAMES[st_code],
                message=msg,
                settlement_date=req.settlement_date.isoformat(),
            )
        y = float(sol.yield_val[0])
        p = price_from_yield(ctx, y)
        rk = risk_from_yield(ctx, y)

    return format_result_row(
        row_id=req.term_sheet.id,
        status_name=STATUS_NAMES[st_code],
        message=msg,
        settlement_date=req.settlement_date.isoformat(),
        clean=float(p.clean[0]),
        dirty=float(p.dirty[0]),
        accrued=float(p.accrued[0]),
        yield_val=y,
        macaulay=float(rk.macaulay[0]),
        modified=float(rk.modified[0]),
        dv01=float(rk.dv01[0]),
        convexity=float(rk.convexity[0]),
        z_spread_bp=req.z_spread_bp,
    )


@app.post("/v1/price/batch")
def price_batch_endpoint(req: BatchPriceRequest) -> dict[str, Any]:
    cals = _cals()
    settle_str = req.settlement_date.isoformat()
    settle_ord = req.settlement_date.toordinal()
    valid_sheets: list[TermSheet] = []
    valid_indices: list[int] = []
    valid_yields: list[float] = []
    results: list[dict[str, Any]] = []

    for idx, row in enumerate(req.rows):
        row_id = str(row.term_sheet.get("id", f"ROW-{idx}"))
        sheet, err = adapt_term_sheet_row(row.term_sheet)
        if sheet is None:
            results.append(
                format_result_row(
                    row_id=row_id,
                    status_name="ERR_INVALID_TERMSHEET",
                    message=err or "Invalid term sheet",
                    settlement_date=settle_str,
                )
            )
            continue
        valid_sheets.append(sheet)
        valid_indices.append(idx)
        valid_yields.append(row.yield_val if row.yield_val is not None else 0.08)
        results.append({})

    if valid_sheets:
        batch = compile_batch(valid_sheets, cals)
        ctx = build_context(batch, settle_ord)
        y_arr = np.array(valid_yields, dtype=np.float64)
        p = price_from_yield(ctx, y_arr)
        rk = risk_from_yield(ctx, y_arr)
        for pos, orig_idx in enumerate(valid_indices):
            st_code = int(p.status[pos])
            ok_row = st_code in (OK, WARN_EXTREME_YIELD)
            results[orig_idx] = format_result_row(
                row_id=valid_sheets[pos].id,
                status_name=STATUS_NAMES[st_code],
                message=ctx.messages[pos],
                settlement_date=settle_str,
                clean=float(p.clean[pos]) if ok_row else None,
                dirty=float(p.dirty[pos]) if ok_row else None,
                accrued=float(p.accrued[pos]) if ok_row else None,
                yield_val=float(y_arr[pos]) if ok_row else None,
                macaulay=float(rk.macaulay[pos]) if ok_row else None,
                modified=float(rk.modified[pos]) if ok_row else None,
                dv01=float(rk.dv01[pos]) if ok_row else None,
                convexity=float(rk.convexity[pos]) if ok_row else None,
            )

    return {"rows": results, "digest": digest(canonical_json(results))}


@app.post("/v1/curve/bootstrap")
def curve_bootstrap_endpoint(req: CurveBootstrapRequest) -> dict[str, Any]:
    try:
        curve = bootstrap_par(
            req.valuation_date, req.tenors, req.par_yields, method=req.method, freq=req.freq
        )
    except InvalidCurveError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "valuation_date": req.valuation_date.isoformat(),
        "method": req.method.value,
        "tenors": [float(x) for x in curve.tenors],
        "zeros": [round(float(x), 10) for x in curve.zeros],
        "dfs": [round(float(curve.df(float(t))), 10) for t in curve.tenors],
    }


@app.post("/v1/demand/fit")
def demand_fit_endpoint(req: DemandFitRequest) -> dict[str, Any]:
    bids = [{"yield": b.yield_val, "price": b.price, "quantity": b.quantity} for b in req.bids]
    fit = fit_demand(bids, model=req.model)
    mid_p = float(np.median(fit.prices))
    el = elasticity(fit, mid_p)
    return {
        "model": fit.model,
        "yields": [float(x) for x in fit.yields],
        "prices": [round(float(x), 6) for x in fit.prices],
        "cum_demand": [float(x) for x in fit.cum_demand],
        "ols_elasticity": round(fit.ols_elasticity, 6),
        "ci_low": round(fit.ci_low, 6),
        "ci_high": round(fit.ci_high, 6),
        "point_elasticity_qp": round(el.point_elasticity_qp, 6),
    }


@app.post("/v1/demand/clear")
def demand_clear_endpoint(req: DemandClearRequest) -> dict[str, Any]:
    bids = [{"yield": b.yield_val, "price": b.price, "quantity": b.quantity} for b in req.bids]
    fit = fit_demand(bids, model=req.model)
    res = clearing_yield(fit, req.target_quantity)
    return {
        "target_quantity": res.target_quantity,
        "clearing_yield": round(res.clearing_yield, 10),
        "implied_price": round(res.implied_price, 6),
        "total_demand": res.total_demand,
        "oversubscription": round(res.oversubscription, 4),
        "elasticity_qp": round(res.elasticity_qp, 6),
        "cleared": res.cleared,
    }
