"""Request schemas. Responses are documented JSON objects."""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config.settings import MAX_BATCH

Level = Literal[0.8, 0.9, 0.95]


class BondInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    bond_id: str = Field(min_length=1, max_length=64)
    issuer: str = Field(min_length=1, max_length=120)
    face_value: float = Field(gt=0, le=1e12)
    coupon_rate: float = Field(ge=0, le=1, description="decimal, 0.085 = 8.5%")
    coupon_frequency: Literal[1, 2, 4, 12]
    day_count: Literal["30/360", "ACT/ACT", "ACT/365F"] = "30/360"
    issue_date: date
    maturity_date: date
    rating: str = Field(min_length=1, max_length=20)
    sector: Optional[str] = None
    currency: str = "INR"
    observation_date: Optional[date] = Field(None, description="valuation date; default latest curve")
    market_price: Optional[float] = Field(None, gt=0, description="shown for comparison, never a model input")
    yield_to_maturity: Optional[float] = Field(None, ge=-0.5, le=5)
    trades_90d: Optional[float] = Field(None, ge=0)
    bid_ask_bps: Optional[float] = Field(None, ge=0, le=100000)
    days_since_last_trade: Optional[float] = Field(None, ge=0)
    volume_90d: Optional[float] = Field(None, ge=0)
    issue_size: Optional[float] = Field(None, gt=0, description="INR crore")

    @model_validator(mode="after")
    def check_dates(self):
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")
        if self.observation_date and not self.issue_date <= self.observation_date < self.maturity_date:
            raise ValueError("observation_date must be on/after issue and before maturity")
        return self

    def record(self) -> dict:
        return self.model_dump(mode="json")


class BondRef(BaseModel):
    """Either a stored bond_id or a full bond definition."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    bond_id: Optional[str] = None
    bond: Optional[BondInput] = None
    confidence_level: Level = 0.9

    @model_validator(mode="after")
    def one_of(self):
        if (self.bond_id is None) == (self.bond is None):
            raise ValueError("provide exactly one of bond_id or bond")
        return self


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bonds: list[BondInput] = Field(default_factory=list, max_length=MAX_BATCH)
    bond_ids: list[str] = Field(default_factory=list, max_length=MAX_BATCH)
    confidence_level: Level = 0.9

    @model_validator(mode="after")
    def non_empty(self):
        if not 0 < len(self.bonds) + len(self.bond_ids) <= MAX_BATCH:
            raise ValueError(f"provide between 1 and {MAX_BATCH} bonds")
        return self


class StressRequest(BondRef):
    severities: list[float] = Field([0.1, 0.2, 0.3, 0.5], min_length=1, max_length=20)


class Changes(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    rate_shift_bps: float = Field(0, ge=-500, le=1000)
    coupon_rate: Optional[float] = Field(None, ge=0, le=1)
    rating: Optional[str] = None
    remaining_years: Optional[float] = Field(None, ge=0.1, le=40)
    liquidity_stress: float = Field(0, ge=0, le=0.95)


class ScenarioRequest(BondRef):
    changes: Changes = Changes()
