"""Canonical JSON/CSV output writers, boundary rounding, and SHA-256 digests."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Any

from yubi_bonds.config import PRICE_DECIMALS, RISK_DECIMALS, YIELD_DECIMALS


def round_half_even(value: float | None, decimals: int) -> float | None:
    """Round float at serialisation boundary using ROUND_HALF_EVEN; None for NaN/inf."""
    if value is None or not math.isfinite(value):
        return None
    q = Decimal(10) ** -decimals
    rounded = Decimal(str(value)).quantize(q, rounding=ROUND_HALF_EVEN)
    return float(rounded)


def format_result_row(
    row_id: str,
    status_name: str,
    message: str,
    settlement_date: str,
    clean: float | None = None,
    dirty: float | None = None,
    accrued: float | None = None,
    yield_val: float | None = None,
    macaulay: float | None = None,
    modified: float | None = None,
    dv01: float | None = None,
    convexity: float | None = None,
    z_spread_bp: float | None = None,
    g_spread_bp: float | None = None,
) -> dict[str, Any]:
    """Construct a canonical rounded result dictionary for one bond."""
    out: dict[str, Any] = {
        "id": row_id,
        "status": status_name,
        "message": message,
        "settlement_date": settlement_date,
        "clean": round_half_even(clean, PRICE_DECIMALS),
        "dirty": round_half_even(dirty, PRICE_DECIMALS),
        "accrued": round_half_even(accrued, PRICE_DECIMALS),
        "yield": round_half_even(yield_val, YIELD_DECIMALS),
        "macaulay": round_half_even(macaulay, RISK_DECIMALS),
        "modified": round_half_even(modified, RISK_DECIMALS),
        "dv01": round_half_even(dv01, RISK_DECIMALS),
        "convexity": round_half_even(convexity, RISK_DECIMALS),
    }
    if z_spread_bp is not None:
        out["z_spread_bp"] = round_half_even(z_spread_bp, PRICE_DECIMALS)
    if g_spread_bp is not None:
        out["g_spread_bp"] = round_half_even(g_spread_bp, PRICE_DECIMALS)
    return out


def canonical_json(obj: Any) -> bytes:
    """Serialise obj to canonical UTF-8 JSON with sorted keys and LF endings."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return (text + "\n").encode("utf-8")


def digest(path_or_bytes: Path | bytes) -> str:
    """Return lowercase SHA-256 hex digest of bytes or file."""
    data = path_or_bytes.read_bytes() if isinstance(path_or_bytes, Path) else path_or_bytes
    return hashlib.sha256(data).hexdigest()


def write_results_json(path: Path, rows: list[dict[str, Any]]) -> str:
    """Write canonical results JSON and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json(rows)
    path.write_bytes(raw)
    return digest(raw)


def write_results_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write results CSV with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "status",
        "message",
        "settlement_date",
        "clean",
        "dirty",
        "accrued",
        "yield",
        "macaulay",
        "modified",
        "dv01",
        "convexity",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
