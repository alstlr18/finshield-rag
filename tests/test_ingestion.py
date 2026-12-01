"""Unit tests for Week 2 AI-Ready data ingestion pipeline."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from finshield.ingestion import (
    build_ai_ready_claims,
    export_jsonld,
    export_markdown,
    infer_claim_context,
    render_claim_markdown,
)

SAMPLE_CUSTOMERS = """customer_id,name,age,risk_score,join_date
C001,김철수,35,750,2020-01-15
C002,이영희,28,820,2021-05-20
C003,박지민,45,680,2019-11-03
C004,최현우,31,0,2022-08-14
"""

SAMPLE_CLAIMS = """claim_id,customer_id,amount,hospital_name,time,status
CL01,C001,15000,서울내과,09:30,승인
CL02,C002,85000,강남정형외과,19:20,심사중
CL03,C003,500000,-,14:00,거절
CL04,C001,4500,스타약국,09:50,승인
CL05,C004,120000,튼튼소아과,23:45,승인
CL06,C002,오류값,강남정형외과,19:30,오류
"""


def _load_sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(io.StringIO(SAMPLE_CUSTOMERS)), pd.read_csv(io.StringIO(SAMPLE_CLAIMS))


def test_quality_audit_rejects_invalid_rows() -> None:
    customers_df, claims_df = _load_sample()
    claims, audit = build_ai_ready_claims(customers_df, claims_df)

    assert audit.total_rows == 6
    assert audit.valid_rows == 4
    assert audit.rejected_rows == 2
    assert {c.id for c in claims} == {"CL01", "CL02", "CL04", "CL05"}
    rejected_ids = {i.record_id for i in audit.issues}
    assert rejected_ids == {"CL03", "CL06"}


def test_quality_audit_catches_consistency_and_accuracy_errors() -> None:
    customers_df, _ = _load_sample()
    bad_claims = pd.DataFrame(
        [
            {
                "claim_id": "CL_BAD_TIME",
                "customer_id": "C001",
                "amount": 10000,
                "hospital_name": "서울내과",
                "time": "25:99",
                "status": "승인",
            },
            {
                "claim_id": "CL_NEG_AMT",
                "customer_id": "C001",
                "amount": -5000,
                "hospital_name": "서울내과",
                "time": "10:00",
                "status": "승인",
            },
            {
                "claim_id": "CL_ORPHAN",
                "customer_id": "C999",
                "amount": 10000,
                "hospital_name": "서울내과",
                "time": "10:00",
                "status": "승인",
            },
        ]
    )
    claims, audit = build_ai_ready_claims(customers_df, bad_claims)
    assert len(claims) == 0
    dimensions = {i.dimension for i in audit.issues}
    assert {"consistency", "accuracy"}.issubset(dimensions)


def test_context_enrichment_and_relationship_detection() -> None:
    customers_df, claims_df = _load_sample()
    claims, _ = build_ai_ready_claims(customers_df, claims_df)
    by_id = {c.id: c for c in claims}

    # CL05: 23:45 pediatric clinic, 120,000 KRW -> emergency + child + High
    cl05 = by_id["CL05"]
    assert "심야/새벽" in cl05.event.tags
    assert "자녀 관련" in cl05.event.tags
    assert "응급 가능성" in cl05.event.tags
    assert cl05.event.severity == "High"
    assert cl05.customer.risk_profile == "Watch"

    # CL01 (09:30 서울내과) <-> CL04 (09:50 스타약국) linked within 20 minutes
    cl01_rels = by_id["CL01"].event.relationships
    assert len(cl01_rels) == 1
    assert cl01_rels[0].related_claim_id == "CL04"
    assert cl01_rels[0].relation_type == "진료_후_처방약_연계"
    assert cl01_rels[0].time_diff_minutes == 20


def test_jsonld_and_markdown_export(tmp_path: Path) -> None:
    customers_df, claims_df = _load_sample()
    claims, _ = build_ai_ready_claims(customers_df, claims_df)

    json_file = tmp_path / "claims.jsonld"
    md_file = tmp_path / "claims.md"
    json_text = export_jsonld(claims, json_file)
    md_standard = export_markdown(claims, md_file, compact=False)
    md_compact = render_claim_markdown(claims[0], compact=True)

    parsed = json.loads(json_text)
    assert parsed[0]["@context"] == "https://schema.org"
    assert parsed[0]["@type"] == "MedicalClaim"
    assert parsed[0]["event"]["amount"]["@type"] == "MonetaryAmount"
    assert parsed[0]["event"]["amount"]["currency"] == "KRW"
    assert len(md_compact) < len(render_claim_markdown(claims[0], compact=False))
    assert "의료비 청구 리포트: CL01" in md_standard


def test_infer_claim_context_orthopedic_evening() -> None:
    tags, severity = infer_claim_context("강남정형외과", "19:20", 85000)
    assert "저녁/야간" in tags
    assert "물리치료/사고" in tags
    assert severity == "Normal"
