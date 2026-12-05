"""Input alias adapters and strict row-level validation."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import ValidationError

from yubi_bonds.instruments.termsheet import TermSheet

_FIELD_ALIASES: dict[str, str] = {
    "coupon_rate": "coupon",
    "cpn": "coupon",
    "rate": "coupon",
    "maturity": "maturity_date",
    "mat": "maturity_date",
    "freq": "frequency",
    "payments_per_year": "frequency",
    "daycount": "day_count",
    "dcc": "day_count",
    "basis": "day_count",
}

_DAYCOUNT_ALIASES: dict[str, str] = {
    "ACT/365": "ACT/365F",
    "ACT/365F": "ACT/365F",
    "ACT/360": "ACT/360",
    "30/360": "30/360 US",
    "30U/360": "30/360 US",
    "30/360 US": "30/360 US",
    "BOND BASIS": "30/360 US",
    "30E/360": "30E/360",
    "EUROBOND": "30E/360",
    "30E/360 ISDA": "30E/360 ISDA",
    "ACT/ACT ISDA": "ACT/ACT ISDA",
    "ACT/ACT ICMA": "ACT/ACT ICMA",
}


def parse_date_flex(value: Any) -> date:
    """Parse ISO YYYY-MM-DD (preferred) or day-first DD-MM-YYYY / DD/MM/YYYY."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid date value: {value!r}")
    s = value.strip()
    try:
        return date.fromisoformat(s)
    except ValueError:
        pass
    for fmt in ("%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(
        f"Unrecognised date format '{s}' (expected YYYY-MM-DD, DD-MM-YYYY, DD/MM/YYYY)"
    )


def normalize_day_count(label: str) -> str:
    """Map accepted day-count aliases; reject bare ACT/ACT as ambiguous (ADR-005)."""
    key = label.strip().upper()
    if key == "ACT/ACT":
        raise ValueError("Ambiguous day_count 'ACT/ACT'; specify 'ACT/ACT ISDA' or 'ACT/ACT ICMA'")
    if key in _DAYCOUNT_ALIASES:
        return _DAYCOUNT_ALIASES[key]
    raise ValueError(f"Unknown day_count '{label}'")


def adapt_term_sheet_row(raw: dict[str, Any]) -> tuple[TermSheet | None, str | None]:
    """Adapt an external dict/CSV row into a TermSheet, or return (None, error_msg)."""
    mapped: dict[str, Any] = {}
    for k, v in raw.items():
        if v == "" or v is None:
            continue
        target_key = _FIELD_ALIASES.get(k, k)
        if target_key in mapped:
            return None, f"Duplicate field alias '{k}' -> '{target_key}'"
        mapped[target_key] = v

    try:
        for dt_field in ("issue_date", "maturity_date", "first_coupon_date"):
            if dt_field in mapped:
                mapped[dt_field] = parse_date_flex(mapped[dt_field])

        if "frequency" in mapped:
            mapped["frequency"] = int(mapped["frequency"])

        if "day_count" in mapped:
            mapped["day_count"] = normalize_day_count(str(mapped["day_count"]))

        if "coupon" in mapped and not isinstance(mapped["coupon"], dict):
            freq = mapped.get("frequency")
            if str(mapped["coupon"]).strip().lower() == "zero" or freq == 0:
                mapped["coupon"] = {"type": "zero"}
            else:
                mapped["coupon"] = {"type": "fixed", "rate": str(mapped["coupon"])}

        if "amortisation" in mapped and isinstance(mapped["amortisation"], str):
            mapped["amortisation"] = {"type": mapped["amortisation"]}

        return TermSheet.model_validate(mapped), None
    except (ValidationError, ValueError, TypeError) as exc:
        return None, str(exc)
