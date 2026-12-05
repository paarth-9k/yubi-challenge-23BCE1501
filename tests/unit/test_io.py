"""Unit tests for io.adapters, io.loaders, and io.writers."""

from __future__ import annotations

from pathlib import Path

from yubi_bonds.cli import main
from yubi_bonds.io.adapters import adapt_term_sheet_row
from yubi_bonds.io.loaders import load_term_sheets


def test_adapters_aliases_and_rejections() -> None:
    good, err = adapt_term_sheet_row(
        {
            "id": "ALIAS-1",
            "issue_date": "15/01/2025",
            "mat": "15-01-2028",
            "cpn": "0.085",
            "freq": "2",
            "dcc": "ACT/365",
        }
    )
    assert err is None and good is not None
    assert good.day_count.value == "ACT/365F"

    # Bare ACT/ACT rejected
    bad_dc, err_dc = adapt_term_sheet_row(
        {
            "id": "BAD-DC",
            "issue_date": "2025-01-15",
            "maturity_date": "2028-01-15",
            "coupon": "0.08",
            "frequency": 2,
            "day_count": "ACT/ACT",
        }
    )
    assert bad_dc is None and err_dc is not None and "ACT/ACT" in err_dc

    # Unknown field rejected with field name
    bad_f, err_f = adapt_term_sheet_row(
        {
            "id": "BAD-FIELD",
            "issue_date": "2025-01-15",
            "maturity_date": "2028-01-15",
            "coupon": "0.08",
            "frequency": 2,
            "day_count": "ACT/365F",
            "mystery_col": 123,
        }
    )
    assert bad_f is None and err_f is not None and "mystery_col" in err_f


def test_load_sample_30_and_cli_demo(tmp_path: Path) -> None:
    sample = Path(__file__).resolve().parents[2] / "data" / "sample" / "term_sheets.json"
    rows = load_term_sheets(sample)
    assert len(rows) == 30
    assert all(r.sheet is not None for r in rows)

    assert main(["schedule", "--input", str(sample), "--id", "DEMO-NCD-014"]) == 0
    assert main(["verify", "--n", "200", "--seed", "7"]) == 0
    assert main(["demo", "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "results.json").exists()
    assert (tmp_path / "out" / "digest.txt").exists()
