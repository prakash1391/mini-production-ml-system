"""Pydantic v2 input/output contracts for the online scoring API."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TransactionRequest(BaseModel):
    """One pre-authorisation transaction. Unknown fields are rejected so client/server contracts cannot drift."""
    model_config = ConfigDict(extra="forbid")

    trans_num: str = Field(..., min_length=3, max_length=64, description="Unique transaction reference ID")
    amt: float = Field(..., gt=0.0, le=1_000_000.0, description="Transaction amount")
    city_pop: Optional[int] = Field(default=None, ge=0, le=50_000_000, description="Cardholder city population")
    trans_hour: int = Field(..., ge=0, le=23, description="Hour of day [0-23]")
    trans_dayofweek: int = Field(..., ge=0, le=6, description="Day of week [0=Mon .. 6=Sun]")
    is_night_tx: int = Field(..., ge=0, le=1, description="1 if hour is in 00:00-05:59, else 0")
    cardholder_age: Optional[float] = Field(default=None, ge=18.0, le=110.0, description="Cardholder age (years)")
    geo_distance_km: Optional[float] = Field(default=None, ge=0.0, le=25_000.0, description="Billing-to-merchant distance (km)")
    category: str = Field(..., min_length=2, max_length=40, description="Merchant category")
    gender: str = Field(..., min_length=1, max_length=10, description="Cardholder gender code")
    state: Optional[str] = Field(default=None, min_length=2, max_length=20, description="State code")

    @field_validator("category", "gender")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Categorical string cannot be whitespace-only")
        return v

    @model_validator(mode="after")
    def _night_flag_consistent(self):
        if self.is_night_tx != int(self.trans_hour <= 5):
            raise ValueError("is_night_tx is inconsistent with trans_hour (night = hours 0-5)")
        return self


class PredictionResponse(BaseModel):
    trans_num: str
    fraud_probability: float
    decision_threshold: float
    is_flagged: bool
    risk_tier: Literal["LOW_APPROVE", "MEDIUM_STEP_UP_OTP", "HIGH_AUTO_BLOCK"]
    model_version: str
    model_status: Literal["HEALTHY_PRIMARY", "DEGRADED_FALLBACK"]
    fallback_reason: Optional[str] = None
    guardrail_applied: bool = False
    inference_latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str
    artifact_sha256_prefix: str
    optimal_threshold: float
    circuit_breaker: str
