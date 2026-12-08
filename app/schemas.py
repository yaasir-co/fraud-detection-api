from typing import Literal
from pydantic import BaseModel, Field


class FraudApplicationRequest(BaseModel):
    income: float = Field(..., ge=0.0, le=1.0, examples=[0.3])
    name_email_similarity: float = Field(..., ge=0.0, le=1.0, examples=[0.9865])
    prev_address_months_count: int = Field(..., ge=-1, examples=[-1])
    current_address_months_count: int = Field(..., ge=-1, examples=[25])
    customer_age: int = Field(..., ge=10, le=120, examples=[40])
    days_since_request: float = Field(..., ge=0.0, examples=[0.0067])
    intended_balcon_amount: float = Field(..., examples=[102.45])
    payment_type: Literal["AA", "AB", "AC", "AD", "AE"] = Field(..., examples=["AA"])
    zip_count_4w: int = Field(..., ge=0, examples=[1059])
    velocity_6h: float = Field(..., examples=[13096.0])
    velocity_24h: float = Field(..., examples=[7850.0])
    velocity_4w: float = Field(..., examples=[6742.0])
    bank_branch_count_8w: int = Field(..., ge=0, examples=[5])
    date_of_birth_distinct_emails_4w: int = Field(..., ge=0, examples=[5])
    employment_status: Literal["CA", "CB", "CC", "CD", "CE", "CF", "CG"] = Field(
        ..., examples=["CB"]
    )
    credit_risk_score: int = Field(..., examples=[163])
    email_is_free: int = Field(..., ge=0, le=1, examples=[1])
    housing_status: Literal["BA", "BB", "BC", "BD", "BE", "BF", "BG"] = Field(
        ..., examples=["BC"]
    )
    phone_home_valid: int = Field(..., ge=0, le=1, examples=[0])
    phone_mobile_valid: int = Field(..., ge=0, le=1, examples=[1])
    bank_months_count: int = Field(..., ge=-1, examples=[9])
    has_other_cards: int = Field(..., ge=0, le=1, examples=[0])
    proposed_credit_limit: float = Field(..., ge=0.0, examples=[1500.0])
    foreign_request: int = Field(..., ge=0, le=1, examples=[0])
    source: Literal["INTERNET", "TELEAPP"] = Field(..., examples=["INTERNET"])
    session_length_in_minutes: float = Field(..., ge=-1.0, examples=[16.22])
    device_os: Literal["windows", "macintosh", "linux", "x11", "other"] = Field(
        ..., examples=["linux"]
    )
    keep_alive_session: int = Field(..., ge=0, le=1, examples=[1])
    device_distinct_emails_8w: int = Field(..., ge=-1, examples=[1])
    device_fraud_count: int = Field(..., ge=0, examples=[0])


class RiskFactor(BaseModel):
    feature: str
    shap_contribution: float
    direction: Literal["INCREASES_RISK", "DECREASES_RISK"]


class FraudPredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    threshold_used: float
    top_risk_factors: list[RiskFactor]


class BatchFraudRequest(BaseModel):
    applications: list[FraudApplicationRequest] = Field(..., min_length=1, max_length=1000)


class BatchFraudResponse(BaseModel):
    count: int
    flagged_count: int
    predictions: list[FraudPredictionResponse]