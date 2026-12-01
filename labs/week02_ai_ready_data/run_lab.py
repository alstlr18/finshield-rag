"""Week 2 Lab (2-5차시): AI-Ready Financial & Medical Claim Data Pipeline.

Reproduces the K-MOOC Week 2 5-stage lab and demonstrates FinShield AI upgrades:
1. Holistic merge (static customer profile + dynamic medical claims)
2. Quality Control & Audit Report (Completeness / Consistency / Accuracy)
3. Contextual Enrichment + Automatic Relationship Detection (Clinic -> Pharmacy)
4. JSON-LD (Schema.org) & Markdown (Standard vs Token-Compact) export
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from finshield.ingestion import (
    build_ai_ready_claims,
    export_jsonld,
    export_markdown,
    render_claim_markdown,
)

CUSTOMER_RAW = """customer_id,name,age,risk_score,join_date
C001,김철수,35,750,2020-01-15
C002,이영희,28,820,2021-05-20
C003,박지민,45,680,2019-11-03
C004,최현우,31,0,2022-08-14
"""

CLAIMS_RAW = """claim_id,customer_id,amount,hospital_name,time,status
CL01,C001,15000,서울내과,09:30,승인
CL02,C002,85000,강남정형외과,19:20,심사중
CL03,C003,500000,-,14:00,거절
CL04,C001,4500,스타약국,09:50,승인
CL05,C004,120000,튼튼소아과,23:45,승인
CL06,C002,오류값,강남정형외과,19:30,오류
"""


def main() -> None:
    df_customers = pd.read_csv(io.StringIO(CUSTOMER_RAW))
    df_claims = pd.read_csv(io.StringIO(CLAIMS_RAW))

    print("=== [Week 2 Lab] AI-Ready 데이터 변환 파이프라인 실행 ===")
    print(f"원본 입력: 고객 {len(df_customers)}명, 의료비 청구 {len(df_claims)}건\n")

    claims, audit = build_ai_ready_claims(df_customers, df_claims)

    print("=== [2단계] 품질 감사 리포트 (Completeness / Consistency / Accuracy) ===")
    print(
        f"총 {audit.total_rows}건 중 통과 {audit.valid_rows}건 / 격리 {audit.rejected_rows}건 "
        f"(통과율: {audit.pass_rate}%)"
    )
    for issue in audit.issues:
        print(f"  - [{issue.dimension.upper()}] {issue.record_id}: {issue.reason}")

    print("\n=== [3단계] 맥락 태그 & 자동 관계성 탐지 결과 ===")
    for c in claims:
        rels = [f"{r.related_claim_id}({r.relation_type})" for r in c.event.relationships]
        print(
            f"  - {c.id} | {c.customer.name} | {c.event.who} {c.event.when} "
            f"| {c.event.amount.value:,}원({c.event.severity}) "
            f"| tags={c.event.tags} | relations={rels}"
        )

    out_dir = Path("data/processed")
    json_path = out_dir / "week02_medical_claims.jsonld"
    md_path = out_dir / "week02_medical_claims.md"
    md_compact_path = out_dir / "week02_medical_claims_compact.md"

    export_jsonld(claims, json_path)
    md_standard = export_markdown(claims, md_path, compact=False)
    md_compact = export_markdown(claims, md_compact_path, compact=True)

    saved_pct = round((1 - len(md_compact) / len(md_standard)) * 100, 1)
    print("\n=== [4~5단계] 산출물 저장 & 포맷 비교 ===")
    print(f"  - JSON-LD 저장: {json_path}")
    print(f"  - Standard Markdown: {md_path} ({len(md_standard)} chars)")
    print(f"  - Compact Markdown : {md_compact_path} ({len(md_compact)} chars, {saved_pct}% 절감)")
    print("\n--- [샘플 출력: CL01 Standard Markdown] ---")
    print(render_claim_markdown(claims[0], compact=False))


if __name__ == "__main__":
    main()
