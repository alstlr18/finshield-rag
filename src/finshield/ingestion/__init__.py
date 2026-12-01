"""FinShield ingestion package: AI-Ready ETL and document preprocessing."""

from finshield.ingestion.ai_ready import (
    build_ai_ready_claims,
    detect_related_claims,
    export_jsonld,
    export_markdown,
    infer_claim_context,
    merge_holistic,
    render_claim_markdown,
    validate_and_clean_claims,
)
from finshield.ingestion.schemas import (
    AIReadyMedicalClaim,
    ClaimRelationship,
    CustomerRiskProfile,
    MedicalClaimEvent,
    MonetaryAmount,
    QualityAuditReport,
    QualityIssue,
)

__all__ = [
    "AIReadyMedicalClaim",
    "ClaimRelationship",
    "CustomerRiskProfile",
    "MedicalClaimEvent",
    "MonetaryAmount",
    "QualityAuditReport",
    "QualityIssue",
    "build_ai_ready_claims",
    "detect_related_claims",
    "export_jsonld",
    "export_markdown",
    "infer_claim_context",
    "merge_holistic",
    "render_claim_markdown",
    "validate_and_clean_claims",
]
