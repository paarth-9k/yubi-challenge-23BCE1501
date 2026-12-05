"""Pydantic v2 term-sheet models with strict validation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from yubi_bonds.dates.bdc import BusinessDayConvention
from yubi_bonds.dates.daycount import DayCount
from yubi_bonds.dates.schedule import StubRule


class YieldMethod(StrEnum):
    """Supported yield compounding/discounting conventions."""

    PERIODIC = "PERIODIC"
    ANNUAL_ACT365 = "ANNUAL_ACT365"
    CONTINUOUS = "CONTINUOUS"
    SIMPLE = "SIMPLE"


class FixedCoupon(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["fixed"] = "fixed"
    rate: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))


class StepEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    effective_date: date
    rate: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))


class StepUpCoupon(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["step_up"] = "step_up"
    steps: list[StepEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_sorted_steps(self) -> StepUpCoupon:
        dates = [s.effective_date for s in self.steps]
        if any(dates[i] >= dates[i + 1] for i in range(len(dates) - 1)):
            raise ValueError("Step-up effective_date values must be strictly increasing")
        return self


class FloatingCoupon(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["floating"] = "floating"
    index: str
    spread: Decimal = Decimal("0")
    floor: Decimal | None = None
    cap: Decimal | None = None

    @model_validator(mode="after")
    def _check_floor_cap(self) -> FloatingCoupon:
        if self.floor is not None and self.cap is not None and self.floor > self.cap:
            raise ValueError("Floating coupon floor cannot exceed cap")
        return self


class ZeroCoupon(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["zero"] = "zero"


CouponSpec = Annotated[
    FixedCoupon | StepUpCoupon | FloatingCoupon | ZeroCoupon,
    Field(discriminator="type"),
]


class Bullet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["bullet"] = "bullet"


class EqualInstalments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["equal_instalments"] = "equal_instalments"
    count: int | None = Field(default=None, ge=1)


class Annuity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["annuity"] = "annuity"


class PrincipalEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    date: date
    fraction: Decimal = Field(gt=Decimal("0"), le=Decimal("1"))


class CustomPrincipal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["custom"] = "custom"
    schedule: list[PrincipalEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_fractions(self) -> CustomPrincipal:
        total = sum((p.fraction for p in self.schedule), Decimal("0"))
        if abs(total - Decimal("1")) > Decimal("1e-9"):
            raise ValueError(f"Custom principal fractions must sum to 1, got {total}")
        dates = [p.date for p in self.schedule]
        if any(dates[i] >= dates[i + 1] for i in range(len(dates) - 1)):
            raise ValueError("Custom principal dates must be strictly increasing")
        return self


AmortisationSpec = Annotated[
    Bullet | EqualInstalments | Annuity | CustomPrincipal,
    Field(discriminator="type"),
]


class CallPut(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    date: date
    price: Decimal = Field(gt=Decimal("0"))
    type: Literal["call", "put"]


class TermSheet(BaseModel):
    """Canonical bond term sheet (frozen, extra fields forbidden)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    currency: str = "INR"
    issue_date: date
    maturity_date: date
    face_value: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))
    coupon: CouponSpec
    frequency: int
    day_count: DayCount
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: str = "WEEKENDS"
    eom: bool = False
    stub: StubRule = StubRule.SHORT_FIRST
    first_coupon_date: date | None = None
    amortisation: AmortisationSpec = Bullet()
    redemption_price: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))
    options: list[CallPut] = Field(default_factory=list)
    yield_method: YieldMethod | None = None
    ex_coupon_days: int = Field(default=0, ge=0)
    settlement_lag: int = Field(default=1, ge=0)
    when_issued: bool = False
    accrual_adjusted: bool = False

    @model_validator(mode="after")
    def _check_dates_and_freq(self) -> TermSheet:
        if self.issue_date >= self.maturity_date:
            raise ValueError("issue_date must be strictly before maturity_date")
        if self.frequency not in (0, 1, 2, 4, 12):
            raise ValueError(f"frequency must be one of 0, 1, 2, 4, 12; got {self.frequency}")
        if isinstance(self.coupon, ZeroCoupon) and self.frequency != 0:
            raise ValueError("ZeroCoupon bond must have frequency=0")
        return self
