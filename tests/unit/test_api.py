"""FastAPI REST endpoint tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from yubi_bonds.api.app import app

client = TestClient(app)


def test_health_and_conventions() -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    c = client.get("/v1/conventions")
    assert c.status_code == 200
    assert "ACT/ACT ICMA" in c.json()["day_counts"]


def test_schedule_price_batch_curve_demand_endpoints() -> None:
    ts = {
        "id": "API-01",
        "issue_date": "2025-01-15",
        "maturity_date": "2028-01-15",
        "coupon": {"type": "fixed", "rate": "0.10"},
        "frequency": 1,
        "day_count": "ACT/ACT ICMA",
        "bdc": "Unadjusted",
    }
    rs = client.post("/v1/schedule", json={"term_sheet": ts})
    assert rs.status_code == 200
    assert len(rs.json()["flows"]) == 3

    rp = client.post(
        "/v1/price",
        json={"term_sheet": ts, "settlement_date": "2025-01-15", "yield": 0.08},
    )
    assert rp.status_code == 200
    assert round(rp.json()["clean"], 4) == 105.1542

    rb = client.post(
        "/v1/price/batch",
        json={
            "settlement_date": "2025-01-15",
            "rows": [
                {"term_sheet": ts, "yield": 0.08},
                {"term_sheet": {"id": "BAD", "issue_date": "bad"}, "yield": 0.08},
            ],
        },
    )
    assert rb.status_code == 200
    data = rb.json()
    assert data["rows"][0]["status"] == "OK"
    assert data["rows"][1]["status"] == "ERR_INVALID_TERMSHEET"
    assert len(data["digest"]) == 64

    rc = client.post(
        "/v1/curve/bootstrap",
        json={
            "valuation_date": "2026-12-04",
            "tenors": [0.5, 1.0, 2.0, 5.0],
            "par_yields": [0.065, 0.067, 0.069, 0.072],
        },
    )
    assert rc.status_code == 200
    assert len(rc.json()["zeros"]) == 4

    bids = [
        {"yield": 0.078, "quantity": 100.0},
        {"yield": 0.080, "quantity": 150.0},
        {"yield": 0.083, "quantity": 200.0},
    ]
    rd = client.post("/v1/demand/clear", json={"bids": bids, "target_quantity": 200.0})
    assert rd.status_code == 200
    assert rd.json()["cleared"] is True
