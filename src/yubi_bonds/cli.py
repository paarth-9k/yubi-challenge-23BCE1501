"""Command-line interface for yubi-bonds."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from yubi_bonds import __version__
from yubi_bonds.bench.runner import run_and_save
from yubi_bonds.config import (
    DEFAULT_DEMO_PORTFOLIO_SIZE,
    DEFAULT_DEMO_SEED,
    DEFAULT_DEMO_VALUATION_DATE,
)
from yubi_bonds.curves.bootstrap import bootstrap_par
from yubi_bonds.curves.nss import fit_nss
from yubi_bonds.curves.spreads import g_spread, z_spread
from yubi_bonds.dates.calendar import CalendarSet, default_calendar_dir
from yubi_bonds.dates.daycount import dcf
from yubi_bonds.dates.schedule import generate_schedule
from yubi_bonds.demand.bookbuild import clearing_yield
from yubi_bonds.demand.elasticity import elasticity, fit_demand
from yubi_bonds.errors import YubiBondsError
from yubi_bonds.instruments.compile import compile_batch
from yubi_bonds.instruments.termsheet import TermSheet
from yubi_bonds.io.adapters import parse_date_flex
from yubi_bonds.io.loaders import (
    load_govt_par_curve,
    load_orderbook,
    load_quotes,
    load_term_sheets,
)
from yubi_bonds.io.writers import (
    format_result_row,
    write_results_csv,
    write_results_json,
)
from yubi_bonds.pricing.context import build_context
from yubi_bonds.pricing.engine import price_from_yield, risk_from_yield, yield_from_price
from yubi_bonds.status import OK, STATUS_NAMES, WARN_EXTREME_YIELD
from yubi_bonds.synth import make_portfolio


def _sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "sample"


def _cmd_schedule(args: argparse.Namespace) -> int:
    rows = load_term_sheets(Path(args.input))
    cals = CalendarSet.from_directory(default_calendar_dir())
    match = [r for r in rows if r.id == args.id]
    if not match:
        print(f"Instrument '{args.id}' not found in {args.input}", file=sys.stderr)
        return 2
    row = match[0]
    if row.sheet is None:
        print(f"Invalid term sheet '{args.id}': {row.error}", file=sys.stderr)
        return 2
    sheet = row.sheet
    cal = cals.get(sheet.calendar)
    if cal is None:
        print(f"Calendar '{sheet.calendar}' not found", file=sys.stderr)
        return 2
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
    print(f"Schedule for {sheet.id} ({sheet.day_count.value}, freq={sheet.frequency}):")
    print(f"{'#':>3} {'AccrStart':>10} {'AccrEnd':>10} {'PayDate':>10} {'Reg':>5} {'DCF':>10}")
    for idx, p in enumerate(periods, start=1):
        val = dcf(
            p.accrual_start,
            p.accrual_end,
            sheet.day_count,
            freq=sheet.frequency,
            ref_start=p.accrual_start,
            ref_end=p.accrual_end,
            is_regular=p.is_regular,
            is_maturity=(idx == len(periods)),
            stub_side=p.stub_side,
            eom=sheet.eom,
        )
        print(
            f"{idx:>3} {date.fromordinal(p.accrual_start)} "
            f"{date.fromordinal(p.accrual_end)} {date.fromordinal(p.payment_date)} "
            f"{str(p.is_regular):>5} {val:>10.6f}"
        )
    return 0


def _cmd_price(args: argparse.Namespace) -> int:
    rows = load_term_sheets(Path(args.input))
    cals = CalendarSet.from_directory(default_calendar_dir())
    settle_dt = parse_date_flex(args.settle)
    settle_ord = settle_dt.toordinal()
    out_dir = Path(args.out)

    valid_sheets: list[TermSheet] = []
    valid_indices: list[int] = []
    for idx, r in enumerate(rows):
        if r.sheet is not None:
            valid_sheets.append(r.sheet)
            valid_indices.append(idx)

    results: list[dict[str, Any]] = [
        format_result_row(
            row_id=r.id,
            status_name="ERR_INVALID_TERMSHEET",
            message=r.error or "Invalid term sheet",
            settlement_date=settle_dt.isoformat(),
        )
        for r in rows
    ]

    if valid_sheets:
        batch = compile_batch(valid_sheets, cals)
        ctx = build_context(batch, settle_ord)
        if args.price_val is not None:
            target = float(args.price_val)
            sol = yield_from_price(ctx, target, kind=args.price_kind)
            y_arr = sol.yield_val
            y_safe = np.where(np.isfinite(y_arr), y_arr, 0.0)
            p = price_from_yield(ctx, y_safe)
            rk = risk_from_yield(ctx, y_safe)
            statuses = sol.status
            msgs = sol.messages
        else:
            y_arr = np.full(len(valid_sheets), float(args.yield_val), dtype=np.float64)
            p = price_from_yield(ctx, y_arr)
            rk = risk_from_yield(ctx, y_arr)
            statuses = p.status
            msgs = ctx.messages

        for pos, orig_idx in enumerate(valid_indices):
            st_code = int(statuses[pos])
            ok_row = st_code in (OK, WARN_EXTREME_YIELD)
            results[orig_idx] = format_result_row(
                row_id=valid_sheets[pos].id,
                status_name=STATUS_NAMES.get(st_code, "ERR_INVALID_TERMSHEET"),
                message=msgs[pos],
                settlement_date=settle_dt.isoformat(),
                clean=float(p.clean[pos]) if ok_row else None,
                dirty=float(p.dirty[pos]) if ok_row else None,
                accrued=float(p.accrued[pos]) if ok_row else None,
                yield_val=float(y_arr[pos]) if ok_row else None,
                macaulay=float(rk.macaulay[pos]) if ok_row else None,
                modified=float(rk.modified[pos]) if ok_row else None,
                dv01=float(rk.dv01[pos]) if ok_row else None,
                convexity=float(rk.convexity[pos]) if ok_row else None,
            )

    digest_hex = write_results_json(out_dir / "results.json", results)
    write_results_csv(out_dir / "results.csv", results)
    (out_dir / "digest.txt").write_text(digest_hex + "\n", encoding="utf-8")
    print(f"Priced {len(results)} rows -> {out_dir} (SHA-256: {digest_hex})")
    return 0


def _run_verify_checks(n: int, seed: int) -> dict[str, bool]:
    sheets = make_portfolio(n, seed=seed)
    cals = CalendarSet()
    settle_ord = parse_date_flex(DEFAULT_DEMO_VALUATION_DATE).toordinal()
    batch = compile_batch(sheets, cals)
    ctx = build_context(batch, settle_ord)
    y = np.full(n, 0.08, dtype=np.float64)
    p = price_from_yield(ctx, y)
    rk = risk_from_yield(ctx, y)
    sol = yield_from_price(ctx, p.clean, kind="clean")

    ok = ctx.status == OK
    inv01 = bool(np.all(np.abs(sol.yield_val[ok] - 0.08) < 1e-10))
    inv03 = bool(np.all(rk.modified[ok] > 0) and np.all(rk.convexity[ok] > 0))
    inv05 = bool(np.all(np.abs((p.clean[ok] + p.accrued[ok]) - p.dirty[ok]) < 1e-11))
    inv15 = bool(np.all(np.isin(sol.status[ok], [OK, WARN_EXTREME_YIELD])))
    return {"INV-01": inv01, "INV-03": inv03, "INV-05": inv05, "INV-15": inv15}


def _cmd_verify(args: argparse.Namespace) -> int:
    res = _run_verify_checks(args.n, args.seed)
    all_ok = all(res.values())
    for k, v in res.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")
    return 0 if all_ok else 1


def _price_sample_rows(
    sheets: list[TermSheet],
    cals: CalendarSet,
    val_dt: date,
    yields: np.ndarray,
) -> list[dict[str, Any]]:
    batch = compile_batch(sheets, cals)
    ctx = build_context(batch, val_dt.toordinal())
    p = price_from_yield(ctx, yields)
    rk = risk_from_yield(ctx, yields)
    return [
        format_result_row(
            row_id=sheets[i].id,
            status_name=STATUS_NAMES.get(int(p.status[i]), "OK"),
            message=ctx.messages[i],
            settlement_date=val_dt.isoformat(),
            clean=float(p.clean[i]),
            dirty=float(p.dirty[i]),
            accrued=float(p.accrued[i]),
            yield_val=float(yields[i]),
            macaulay=float(rk.macaulay[i]),
            modified=float(rk.modified[i]),
            dv01=float(rk.dv01[i]),
            convexity=float(rk.convexity[i]),
        )
        for i in range(len(sheets))
    ]


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = _sample_dir()
    cals = CalendarSet.from_directory(default_calendar_dir())
    val_dt = parse_date_flex(DEFAULT_DEMO_VALUATION_DATE)

    loaded = load_term_sheets(sample / "term_sheets.json")
    quotes = {q.id: q for q in load_quotes(sample / "quotes.csv")}
    sample_sheets = [r.sheet for r in loaded if r.sheet is not None]
    s_yields = np.array(
        [
            quotes[s.id].value
            if (s.id in quotes and quotes[s.id].quote_type == "yield")
            else 0.08
            for s in sample_sheets
        ],
        dtype=np.float64,
    )
    sample_rows = _price_sample_rows(sample_sheets, cals, val_dt, s_yields)
    digest_1 = write_results_json(out_dir / "results.json", sample_rows)
    write_results_csv(out_dir / "results.csv", sample_rows)

    t0 = time.perf_counter()
    synth_sheets = make_portfolio(
        DEFAULT_DEMO_PORTFOLIO_SIZE, seed=DEFAULT_DEMO_SEED, base_date=val_dt
    )
    synth_batch = compile_batch(synth_sheets, cals)
    t_compile = time.perf_counter() - t0
    synth_ctx = build_context(synth_batch, val_dt.toordinal())
    t1 = time.perf_counter()
    synth_p = price_from_yield(synth_ctx, 0.085)
    t_hot = time.perf_counter() - t1
    throughput = DEFAULT_DEMO_PORTFOLIO_SIZE / max(t_hot, 1e-9)

    inv_res = _run_verify_checks(2000, seed=7)
    bench_res = run_and_save(profile="quick", out_path=out_dir / "bench.json")
    b1_bps = bench_res["b1_price_from_yield"]["bonds_per_s"]
    b2_bps = bench_res["b2_yield_from_price"]["bonds_per_s"]
    max_err = bench_res["b8_accuracy"]["max_clean_err"]

    sample_rows2 = _price_sample_rows(sample_sheets, cals, val_dt, s_yields)
    digest_2 = write_results_json(out_dir / "results_run2.json", sample_rows2)
    (out_dir / "digest.txt").write_text(digest_1 + "\n", encoding="utf-8")

    print("=== yubi_bonds Demo Summary ===")
    print(f"Sample instruments priced : {len(sample_sheets)}")
    print(
        f"Synthetic portfolio       : {DEFAULT_DEMO_PORTFOLIO_SIZE:,} bonds "
        f"(compile={t_compile:.2f}s, hot={t_hot:.4f}s, {throughput:,.0f} bonds/s)"
    )
    print(f"Valid synthetic prices    : {int(np.sum(np.isfinite(synth_p.clean))):,}")
    print(
        f"Quick bench (10k)         : price={b1_bps:,.0f}/s, "
        f"solve={b2_bps:,.0f}/s, max_err={max_err:.2e}"
    )
    inv_str = ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in inv_res.items())
    print(f"Invariants (2,000 bonds)  : {inv_str}")
    print(f"Determinism SHA-256 match : {digest_1 == digest_2} ({digest_1[:16]}...)")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    res = run_and_save(profile=args.profile, out_path=Path(args.out))
    b1 = res["b1_price_from_yield"]["bonds_per_s"]
    b2 = res["b2_yield_from_price"]["bonds_per_s"]
    err = res["b8_accuracy"]["max_clean_err"]
    print(f"Bench ({args.profile}): B1={b1:,.0f} bonds/s, B2={b2:,.0f} bonds/s, max_err={err:.2e}")
    return 0


def _cmd_curve(args: argparse.Namespace) -> int:
    tenors, yields = load_govt_par_curve(Path(args.input))
    val_dt = parse_date_flex(DEFAULT_DEMO_VALUATION_DATE)
    if args.curve_cmd == "bootstrap":
        c = bootstrap_par(val_dt, tenors, yields)
        for t in c.tenors:
            z_v = float(c.zero(float(t)))
            df_v = float(c.df(float(t)))
            print(f"T={float(t):5.1f}y  zero={z_v:.6f}  df={df_v:.8f}")
    else:
        c, rmse = fit_nss(val_dt, tenors, yields)
        print(f"NSS RMSE: {rmse:.6e}")
        for t in c.tenors:
            print(f"T={float(t):5.1f}y  fitted={float(c.zero(float(t))):.6f}")
    return 0


def _cmd_spread(args: argparse.Namespace) -> int:
    rows = load_term_sheets(Path(args.input))
    tenors, par_y = load_govt_par_curve(Path(args.curve))
    val_dt = parse_date_flex(args.settle)
    curve = bootstrap_par(val_dt, tenors, par_y)
    sheets = [r.sheet for r in rows if r.sheet is not None]
    batch = compile_batch(sheets, CalendarSet.from_directory(default_calendar_dir()))
    ctx = build_context(batch, val_dt.toordinal())
    p = price_from_yield(ctx, args.yield_val)
    z_res = z_spread(ctx, curve, p.dirty)
    t_arr = np.array(tenors, dtype=np.float64)
    y_arr = np.array(par_y, dtype=np.float64)
    for i, s in enumerate(sheets):
        if z_res.status[i] == OK:
            mat_yr = (s.maturity_date - val_dt).days / 365.0
            gs = float(g_spread(args.yield_val, mat_yr, t_arr, y_arr)) * 10000.0
            zs = float(z_res.yield_val[i]) * 10000.0
            print(f"{s.id:<16} Z-spread={zs:8.2f} bp  G-spread={gs:8.2f} bp")
    return 0


def _cmd_demand(args: argparse.Namespace) -> int:
    bids = load_orderbook(Path(args.input))
    fit = fit_demand(bids, model="isotonic")
    if args.demand_cmd == "fit":
        el = elasticity(fit, float(np.median(fit.prices)))
        print(
            f"OLS eps={fit.ols_elasticity:.4f} (95% CI [{fit.ci_low:.4f}, {fit.ci_high:.4f}]), "
            f"PAVA point eps={el.point_elasticity_qp:.4f}"
        )
    else:
        res = clearing_yield(fit, float(args.target))
        print(
            f"Target={res.target_quantity:,.0f} cleared={res.cleared} "
            f"y*={res.clearing_yield:.6f} P*={res.implied_price:.4f} "
            f"oversub={res.oversubscription:.2f}x eps={res.elasticity_qp:.4f}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("yubi_bonds.api.app:app", host="127.0.0.1", port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yubi-bonds", description="High-precision bond pricing engine"
    )
    parser.add_argument("--version", action="store_true", help="Print version and exit")
    sub = parser.add_subparsers(dest="command")

    p_sched = sub.add_parser("schedule", help="Print cash-flow schedule for one instrument")
    p_sched.add_argument("--input", required=True)
    p_sched.add_argument("--id", required=True)

    p_price = sub.add_parser("price", help="Price a batch of instruments")
    p_price.add_argument("--input", required=True)
    p_price.add_argument("--settle", required=True)
    p_price.add_argument("--yield", dest="yield_val", type=float, default=0.08)
    p_price.add_argument("--price", dest="price_val", type=float, default=None)
    p_price.add_argument("--price-kind", choices=["clean", "dirty"], default="clean")
    p_price.add_argument("--out", required=True)

    p_ver = sub.add_parser("verify", help="Run invariant checks on random bonds")
    p_ver.add_argument("--n", type=int, default=2000)
    p_ver.add_argument("--seed", type=int, default=7)

    p_demo = sub.add_parser("demo", help="Run end-to-end demo")
    p_demo.add_argument("--out", default="out")

    p_bench = sub.add_parser("bench", help="Run benchmark suite")
    p_bench.add_argument("--profile", choices=["quick", "full"], default="quick")
    p_bench.add_argument("--out", default="out/bench.json")

    p_curve = sub.add_parser("curve", help="Curve bootstrap or NSS fit")
    p_curve.add_argument("curve_cmd", choices=["bootstrap", "fit-nss"])
    p_curve.add_argument("--input", required=True)

    p_spread = sub.add_parser("spread", help="Compute Z-spread and G-spread")
    p_spread.add_argument("--input", required=True)
    p_spread.add_argument("--curve", required=True)
    p_spread.add_argument("--settle", default=DEFAULT_DEMO_VALUATION_DATE)
    p_spread.add_argument("--yield", dest="yield_val", type=float, default=0.085)

    p_demand = sub.add_parser("demand", help="Demand elasticity and book-building")
    p_demand.add_argument("demand_cmd", choices=["fit", "clear"])
    p_demand.add_argument("--input", required=True)
    p_demand.add_argument("--target", type=float, default=500_000_000.0)

    p_serve = sub.add_parser("serve", help="Start FastAPI server")
    p_serve.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.version:
        print(f"yubi-bonds {__version__}")
        return 0
    try:
        if args.command == "schedule":
            return _cmd_schedule(args)
        if args.command == "price":
            return _cmd_price(args)
        if args.command == "verify":
            return _cmd_verify(args)
        if args.command == "demo":
            return _cmd_demo(args)
        if args.command == "bench":
            return _cmd_bench(args)
        if args.command == "curve":
            return _cmd_curve(args)
        if args.command == "spread":
            return _cmd_spread(args)
        if args.command == "demand":
            return _cmd_demand(args)
        if args.command == "serve":
            return _cmd_serve(args)
        parser.print_help()
        return 0
    except YubiBondsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
