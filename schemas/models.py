"""Pydantic v2 input/output schemas for the Omnichannel Order-Issue Resolution registry."""
from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator, field_validator

Channel = Literal["web", "app", "store", "marketplace", "call_centre"]
Tier = Literal["standard", "silver", "gold"]


class Severity(str, Enum):
    P1 = "P1"; P2 = "P2"; P3 = "P3"; P4 = "P4"


class Category(str, Enum):
    late_delivery = "late_delivery"
    damaged_item = "damaged_item"
    wrong_item = "wrong_item"
    missing_item = "missing_item"
    payment_issue = "payment_issue"
    refund_status = "refund_status"
    store_pickup_issue = "store_pickup_issue"
    return_request = "return_request"
    out_of_scope = "out_of_scope"


class Action(str, Enum):
    full_refund = "full_refund"
    partial_refund = "partial_refund"
    replacement = "replacement"
    store_credit = "store_credit"
    escalate_to_manager = "escalate_to_manager"
    reject = "reject"
    request_info = "request_info"


# ---------- P1 extractor ----------
class ExtractorInput(BaseModel):
    message: str = Field(min_length=3, max_length=2000)
    channel: Channel


class OrderItem(BaseModel):
    sku: Optional[str] = Field(default=None, pattern=r"^SKU-\d{4}$")
    description: str = Field(min_length=2, max_length=80)
    quantity: int = Field(ge=1, le=50)


class ExtractorOutput(BaseModel):
    order_id: Optional[str] = Field(default=None, pattern=r"^ORD-\d{6}$")
    items: list[OrderItem] = Field(default_factory=list, max_length=10)
    amount_inr: Optional[float] = Field(default=None, ge=0, le=1000000)
    language: Literal["en", "hi", "hinglish"]
    pii_detected: bool
    injection_attempt: bool


# ---------- P2 classifier ----------
class ClassifierInput(BaseModel):
    message: str = Field(min_length=3, max_length=2000)
    channel: Channel
    customer_tier: Tier
    days_since_delivery: Optional[int] = Field(default=None, ge=0, le=365)


class ClassifierOutput(BaseModel):
    category: Category
    severity: Severity
    escalation_team: Optional[Literal["store_ops", "logistics", "payments", "customer_care_lead"]] = None
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=20, max_length=400)

    @model_validator(mode="after")
    def business_rules(self):
        if self.severity == Severity.P1 and not self.escalation_team:
            raise ValueError("P1 issues must name an escalation_team")
        if self.category == Category.out_of_scope and self.severity != Severity.P4:
            raise ValueError("out_of_scope issues must be P4")
        return self


# ---------- P3 policy validator ----------
class PolicyInput(BaseModel):
    category: Category
    severity: Severity
    channel: Channel
    customer_tier: Tier
    order_value_inr: float = Field(ge=0, le=1000000)
    days_since_delivery: Optional[int] = Field(default=None, ge=0, le=365)
    evidence_provided: bool


class PolicyOutput(BaseModel):
    action: Action
    refund_amount_inr: float = Field(default=0.0, ge=0)
    approval_required: bool
    approver: Optional[Literal["store_manager", "regional_head", "none"]] = "none"
    reasons: list[str] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def business_rules(self):
        if self.refund_amount_inr > 10000 and not self.approval_required:
            raise ValueError("refunds above INR 10,000 need approval")
        if self.approval_required and self.approver in (None, "none"):
            raise ValueError("approval_required needs a named approver")
        if self.action == Action.reject and self.refund_amount_inr != 0:
            raise ValueError("a rejected case cannot carry a refund amount")
        return self


# ---------- P4 reply writer ----------
class ReplyInput(BaseModel):
    customer_name_masked: str = Field(min_length=1, max_length=40)
    order_id: Optional[str] = Field(default=None, pattern=r"^ORD-\d{6}$")
    category: Category
    action: Action
    refund_amount_inr: float = Field(ge=0)
    language: Literal["en", "hi", "hinglish"]


class ReplyOutput(BaseModel):
    subject: str = Field(min_length=5, max_length=90)
    body: str = Field(min_length=60, max_length=900)
    tone: Literal["apologetic", "neutral", "firm"]
    next_step: str = Field(min_length=10, max_length=200)

    @field_validator("body")
    @classmethod
    def no_raw_pii(cls, v):
        import re
        if re.search(r"\b\d{10}\b", v) or re.search(r"[\w.]+@[\w.]+\.\w+", v):
            raise ValueError("reply must not contain phone numbers or emails")
        return v
