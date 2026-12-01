"""Pydantic schemas for AI-Ready financial & insurance ingestion."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class QualityIssue(BaseModel):
    """Single data quality violation detected during validation."""

    row_index: int
    record_id: str
    dimension: Literal["completeness", "consistency", "accuracy"]
    reason: str


class QualityAuditReport(BaseModel):
    """Structured audit summary following Completeness, Consistency, and Accuracy."""

    total_rows: int
    valid_rows: int
    rejected_rows: int
    issues: list[QualityIssue] = Field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        if self.total_rows == 0:
            return 0.0
        return round((self.valid_rows / self.total_rows) * 100.0, 2)


class CustomerRiskProfile(BaseModel):
    """Semantic customer profile attached to a financial/insurance event."""

    customer_id: str
    name: str
    age: int
    risk_score: int
    risk_profile: Literal["Stable", "Watch"]
    join_date: str


class MonetaryAmount(BaseModel):
    """Schema.org MonetaryAmount representation for JSON-LD."""

    model_config = ConfigDict(populate_by_name=True)

    schema_type: Literal["MonetaryAmount"] = Field(default="MonetaryAmount", alias="@type")
    value: int
    currency: str = Field(default="KRW")


class ClaimRelationship(BaseModel):
    """Explicit link between related customer events (Relationship Representation)."""

    related_claim_id: str
    relation_type: str
    time_diff_minutes: int
    description: str


class MedicalClaimEvent(BaseModel):
    """Enriched medical claim event with semantic context tags and relations."""

    who: str
    when: str
    amount: MonetaryAmount
    status: str
    severity: Literal["High", "Normal"]
    tags: list[str] = Field(default_factory=list)
    relationships: list[ClaimRelationship] = Field(default_factory=list)


class AIReadyMedicalClaim(BaseModel):
    """JSON-LD compliant AI-Ready medical claim document."""

    model_config = ConfigDict(populate_by_name=True)

    schema_context: str = Field(default="https://schema.org", alias="@context")
    schema_type: Literal["MedicalClaim"] = Field(default="MedicalClaim", alias="@type")
    id: str
    customer: CustomerRiskProfile
    event: MedicalClaimEvent
    ai_hint: str
