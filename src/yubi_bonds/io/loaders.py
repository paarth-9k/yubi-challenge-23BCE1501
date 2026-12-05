"""Input loaders for term sheets, quotes, curves, fixings, and order books."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from yubi_bonds.errors import InputFileError
from yubi_bonds.instruments.termsheet import TermSheet
from yubi_bonds.io.adapters import adapt_term_sheet_row, parse_date_flex


@dataclass(frozen=True)
class LoadedTermSheetRow:
    id: str
    sheet: TermSheet | None
    error: str | None


@dataclass(frozen=True)
class QuoteRow:
    id: str
    quote_type: str
    value: float
    settlement_date: date


def load_term_sheets(path: Path) -> list[LoadedTermSheetRow]:
    """Load term sheets from JSON array or flat CSV with row-level error isolation."""
    if not path.exists():
        raise InputFileError(f"Term sheet file not found: {path}")

    suffix = path.suffix.lower()
    raw_rows: list[dict[str, object]]
    try:
        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise InputFileError(f"Expected JSON array in {path}")
            raw_rows = data
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as f:
                raw_rows = list(csv.DictReader(f))
        else:
            raise InputFileError(f"Unsupported term sheet format '{suffix}' in {path}")
    except InputFileError:
        raise
    except Exception as exc:
        raise InputFileError(f"Failed to read {path}: {exc}") from exc

    out: list[LoadedTermSheetRow] = []
    for idx, row in enumerate(raw_rows):
        row_id = str(row.get("id", f"ROW-{idx}"))
        sheet, err = adapt_term_sheet_row(row)
        out.append(LoadedTermSheetRow(id=row_id, sheet=sheet, error=err))
    return out


def load_quotes(path: Path) -> list[QuoteRow]:
    """Load quotes CSV (id, quote_type, value, settlement_date)."""
    if not path.exists():
        raise InputFileError(f"Quotes file not found: {path}")
    try:
        rows: list[QuoteRow] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            for raw in csv.DictReader(f):
                rows.append(
                    QuoteRow(
                        id=str(raw["id"]),
                        quote_type=str(raw["quote_type"]).strip(),
                        value=float(raw["value"]),
                        settlement_date=parse_date_flex(raw["settlement_date"]),
                    )
                )
        return rows
    except Exception as exc:
        raise InputFileError(f"Failed to read quotes from {path}: {exc}") from exc


def load_govt_par_curve(path: Path) -> tuple[list[float], list[float]]:
    """Load synthetic government par yield curve CSV (tenor_years, par_yield)."""
    if not path.exists():
        raise InputFileError(f"Curve file not found: {path}")
    try:
        tenors: list[float] = []
        yields: list[float] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            lines = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
        for raw in csv.DictReader(lines):
            tenors.append(float(raw["tenor_years"]))
            yields.append(float(raw["par_yield"]))
        return tenors, yields
    except Exception as exc:
        raise InputFileError(f"Failed to read curve from {path}: {exc}") from exc


def load_orderbook(path: Path) -> list[dict[str, object]]:
    """Load order-book bids CSV (yield or price, quantity, optional bidder_id)."""
    if not path.exists():
        raise InputFileError(f"Orderbook file not found: {path}")
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            lines = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
        out: list[dict[str, object]] = []
        for raw in csv.DictReader(lines):
            entry: dict[str, object] = {"quantity": float(raw["quantity"])}
            if raw.get("yield"):
                entry["yield"] = float(raw["yield"])
            if raw.get("price"):
                entry["price"] = float(raw["price"])
            if raw.get("bidder_id"):
                entry["bidder_id"] = str(raw["bidder_id"])
            out.append(entry)
        return out
    except Exception as exc:
        raise InputFileError(f"Failed to read orderbook from {path}: {exc}") from exc
