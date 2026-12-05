"""Pydantic request/response schemas for the FastAPI REST service."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from yubi_bonds.curves.interpolation import InterpMethod
from yubi_bonds.instruments.termsheet import TermSheet


class ScheduleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: TermSheet
    settlement_date: date | None = None


class PriceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: TermSheet
    settlement_date: date
    yield_val: float | None = Field(default=None, alias="yield")
    clean_price: float | None = None
    dirty_price: float | None = None
    z_spread_bp: float | None = None
    curve_tenors: list[float] | None = None
    curve_zeros: list[float] | None = None

    @model_validator(mode="after")
    def _exactly_one_quote(self) -> PriceRequest:
        supplied = sum(
            x is not None
            for x in (self.yield_val, self.clean_price, self.dirty_price, self.z_spread_bp)
        )
        if supplied != 1:
            raise ValueError(
                "Supply exactly one of 'yield', 'clean_price', 'dirty_price', or 'z_spread_bp'"
            )
        if self.z_spread_bp is not None and (not self.curve_tenors or not self.curve_zeros):
            raise ValueError("curve_tenors and curve_zeros are required when z_spread_bp is set")
        return self


class BatchRowInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: dict[str, Any]
    yield_val: float | None = Field(default=None, alias="yield")
    clean_price: float | None = None
    dirty_price: float | None = None


class BatchPriceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    settlement_date: date
    rows: list[BatchRowInput] = Field(max_length=100_000)


class CurveBootstrapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    valuation_date: date
    tenors: list[float] = Field(min_length=1)
    par_yields: list[float] = Field(min_length=1)
    method: InterpMethod = InterpMethod.LOG_LINEAR_DF
    freq: int = 2


class BidInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    yield_val: float | None = Field(default=None, alias="yield")
    price: float | None = None
    quantity: float = Field(gt=0)


class DemandFitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bids: list[BidInput] = Field(min_length=1)
    model: str = "isotonic"


class DemandClearRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bids: list[BidInput] = Field(min_length=1)
    target_quantity: float = Field(gt=0)
    model: str = "isotonic"
