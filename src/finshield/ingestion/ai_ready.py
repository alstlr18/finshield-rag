"""AI-Ready ETL pipeline for holistic financial and medical claim datasets."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from finshield.ingestion.schemas import (
    AIReadyMedicalClaim,
    ClaimRelationship,
    CustomerRiskProfile,
    MedicalClaimEvent,
    MonetaryAmount,
    QualityAuditReport,
    QualityIssue,
)

TIME_PATTERN = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


def merge_holistic(claims_df: pd.DataFrame, customers_df: pd.DataFrame) -> pd.DataFrame:
    """Merge dynamic claim events with static customer profiles on customer_id."""
    return pd.merge(claims_df, customers_df, on="customer_id", how="left")


def validate_and_clean_claims(
    df_merged: pd.DataFrame,
) -> tuple[pd.DataFrame, QualityAuditReport]:
    """Validate merged claims across Completeness, Consistency, and Accuracy.

    Invalid rows are quarantined into the returned QualityAuditReport rather than
    silently dropped.
    """
    issues: list[QualityIssue] = []
    valid_indices: list[int] = []
    parsed_amounts: dict[int, int] = {}

    for idx, row in df_merged.iterrows():
        record_id = str(row.get("claim_id", f"row_{idx}"))
        row_failed = False

        # 1. Completeness checks
        hospital = row.get("hospital_name")
        time_val = row.get("time")
        raw_amount = row.get("amount")

        if pd.isna(hospital) or str(hospital).strip() in ("", "-"):
            issues.append(
                QualityIssue(
                    row_index=int(idx),
                    record_id=record_id,
                    dimension="completeness",
                    reason=f"필수 항목 누락 또는 무의미 값(hospital_name={hospital!r})",
                )
            )
            row_failed = True

        if pd.isna(time_val) or str(time_val).strip() == "":
            issues.append(
                QualityIssue(
                    row_index=int(idx),
                    record_id=record_id,
                    dimension="completeness",
                    reason="필수 항목 누락(time)",
                )
            )
            row_failed = True

        numeric_amount = pd.to_numeric(raw_amount, errors="coerce")
        if pd.isna(numeric_amount):
            issues.append(
                QualityIssue(
                    row_index=int(idx),
                    record_id=record_id,
                    dimension="completeness",
                    reason=f"청구 금액 파싱 불가(amount={raw_amount!r})",
                )
            )
            row_failed = True

        # 2. Consistency checks (referential integrity + HH:MM format)
        if pd.isna(row.get("name")):
            issues.append(
                QualityIssue(
                    row_index=int(idx),
                    record_id=record_id,
                    dimension="consistency",
                    reason=f"고객 프로필 미존재(customer_id={row.get('customer_id')!r})",
                )
            )
            row_failed = True

        if not pd.isna(time_val) and not TIME_PATTERN.match(str(time_val).strip()):
            issues.append(
                QualityIssue(
                    row_index=int(idx),
                    record_id=record_id,
                    dimension="consistency",
                    reason=f"시간 포맷 불일치(expected HH:MM, got {time_val!r})",
                )
            )
            row_failed = True

        # 3. Accuracy checks (domain bounds)
        if not pd.isna(numeric_amount) and float(numeric_amount) <= 0:
            issues.append(
                QualityIssue(
                    row_index=int(idx),
                    record_id=record_id,
                    dimension="accuracy",
                    reason=f"청구 금액 범위 오류(amount={numeric_amount} <= 0)",
                )
            )
            row_failed = True

        risk_score = pd.to_numeric(row.get("risk_score"), errors="coerce")
        if pd.isna(risk_score) or not (0 <= float(risk_score) <= 1000):
            issues.append(
                QualityIssue(
                    row_index=int(idx),
                    record_id=record_id,
                    dimension="accuracy",
                    reason=f"신용 점수 범위 오류(risk_score={row.get('risk_score')!r}, 허용 0~1000)",
                )
            )
            row_failed = True

        if not row_failed:
            valid_indices.append(int(idx))
            parsed_amounts[int(idx)] = round(float(numeric_amount))

    df_clean = df_merged.loc[valid_indices].copy()
    df_clean["amount"] = [parsed_amounts[i] for i in valid_indices]
    df_clean["risk_score"] = df_clean["risk_score"].astype(int)
    df_clean["age"] = df_clean["age"].astype(int)
    df_clean = df_clean.reset_index(drop=True)

    report = QualityAuditReport(
        total_rows=len(df_merged),
        valid_rows=len(df_clean),
        rejected_rows=len(df_merged) - len(df_clean),
        issues=issues,
    )
    return df_clean, report


def infer_claim_context(hospital_name: str, time_str: str, amount: int) -> tuple[list[str], str]:
    """Infer semantic context tags and severity from time, facility, and amount."""
    tags: list[str] = []
    hour = int(time_str.split(":")[0])

    # 1. Temporal context
    if 9 <= hour <= 18:
        tags.append("일과시간")
    elif 19 <= hour <= 21:
        tags.append("저녁/야간")
    elif hour >= 22 or hour <= 5:
        tags.append("심야/새벽")
    else:
        tags.append("이른아침")

    # 2. Facility / medical domain context
    if "소아과" in hospital_name:
        tags.append("자녀 관련")
    elif "정형외과" in hospital_name:
        tags.append("물리치료/사고")
    elif "약국" in hospital_name:
        tags.append("처방/의약품")
    elif "내과" in hospital_name:
        tags.append("일반진료")

    if "심야/새벽" in tags and "약국" not in hospital_name:
        tags.append("응급 가능성")

    # 3. Amount-based severity
    severity = "High" if amount >= 100_000 else "Normal"
    return tags, severity


def _to_minutes(time_str: str) -> int:
    hour, minute = time_str.split(":")
    return int(hour) * 60 + int(minute)


def detect_related_claims(
    df_clean: pd.DataFrame,
    max_window_minutes: int = 60,
) -> dict[str, list[ClaimRelationship]]:
    """Detect same-customer related claim events within a short time window.

    Implements Relationship Representation from Week 2 (e.g., linking a clinic
    visit at 09:30 with a pharmacy claim at 09:50).
    """
    relations: dict[str, list[ClaimRelationship]] = {
        str(cid): [] for cid in df_clean["claim_id"].tolist()
    }

    for _, group in df_clean.groupby("customer_id"):
        if len(group) < 2:
            continue
        ordered = group.assign(_mins=group["time"].map(_to_minutes)).sort_values("_mins")
        rows = ordered.to_dict("records")
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                prev_row, next_row = rows[i], rows[j]
                diff = int(next_row["_mins"] - prev_row["_mins"])
                if diff > max_window_minutes:
                    continue

                prev_id = str(prev_row["claim_id"])
                next_id = str(next_row["claim_id"])
                prev_hosp = str(prev_row["hospital_name"])
                next_hosp = str(next_row["hospital_name"])

                if "약국" in next_hosp and "약국" not in prev_hosp:
                    rel_type = "진료_후_처방약_연계"
                    fwd_desc = f"{prev_hosp} 진료 후 {diff}분 만에 {next_hosp} 방문(처방 연계)"
                    bwd_desc = f"{prev_hosp}({prev_id}) 진료로부터 {diff}분 후 연계된 약국 청구"
                else:
                    rel_type = "동일_시간대_연관_청구"
                    fwd_desc = f"{diff}분 이내 연속 의료 청구({next_hosp})"
                    bwd_desc = f"{diff}분 전 선행 의료 청구({prev_hosp})"

                relations[prev_id].append(
                    ClaimRelationship(
                        related_claim_id=next_id,
                        relation_type=rel_type,
                        time_diff_minutes=diff,
                        description=fwd_desc,
                    )
                )
                relations[next_id].append(
                    ClaimRelationship(
                        related_claim_id=prev_id,
                        relation_type=rel_type,
                        time_diff_minutes=-diff,
                        description=bwd_desc,
                    )
                )

    return relations


def build_ai_ready_claims(
    customers_df: pd.DataFrame,
    claims_df: pd.DataFrame,
    max_relation_window_minutes: int = 60,
) -> tuple[list[AIReadyMedicalClaim], QualityAuditReport]:
    """Execute the full 5-stage AI-Ready ETL pipeline for medical claims."""
    df_merged = merge_holistic(claims_df, customers_df)
    df_clean, audit_report = validate_and_clean_claims(df_merged)
    relations_map = detect_related_claims(df_clean, max_window_minutes=max_relation_window_minutes)

    records: list[AIReadyMedicalClaim] = []
    for _, row in df_clean.iterrows():
        claim_id = str(row["claim_id"])
        hospital_name = str(row["hospital_name"])
        time_str = str(row["time"])
        amount = int(row["amount"])
        risk_score = int(row["risk_score"])
        risk_profile = "Stable" if risk_score > 700 else "Watch"

        tags, severity = infer_claim_context(hospital_name, time_str, amount)
        rels = relations_map.get(claim_id, [])

        hint_parts = [
            f"{row['name']}님이 {time_str}에 {hospital_name}에 방문하여 {amount:,}원을 청구했습니다."
        ]
        if tags:
            hint_parts.append(f"추론 맥락: {', '.join(tags)}.")
        if rels:
            hint_parts.append(f"연관 이벤트: {rels[0].description}.")

        records.append(
            AIReadyMedicalClaim(
                id=claim_id,
                customer=CustomerRiskProfile(
                    customer_id=str(row["customer_id"]),
                    name=str(row["name"]),
                    age=int(row["age"]),
                    risk_score=risk_score,
                    risk_profile=risk_profile,
                    join_date=str(row["join_date"]),
                ),
                event=MedicalClaimEvent(
                    who=hospital_name,
                    when=time_str,
                    amount=MonetaryAmount(value=amount),
                    status=str(row["status"]),
                    severity=severity,
                    tags=tags,
                    relationships=rels,
                ),
                ai_hint=" ".join(hint_parts),
            )
        )

    return records, audit_report


def render_claim_markdown(claim: AIReadyMedicalClaim, *, compact: bool = False) -> str:
    """Render an AI-Ready claim into readable or token-compact Markdown for RAG."""
    tags_str = ", ".join(claim.event.tags) if claim.event.tags else "일반"
    rel_lines = [
        f"- 연관 청구({r.related_claim_id}): {r.description}" for r in claim.event.relationships
    ]

    if compact:
        customer_line = (
            f"고객: {claim.customer.name}({claim.customer.customer_id}, "
            f"{claim.customer.age}세, 신용등급 {claim.customer.risk_profile})"
        )
        amount_line = (
            f"청구액: {claim.event.amount.value:,}원 | 상태: {claim.event.status} "
            f"| 중요도: {claim.event.severity}"
        )
        lines = [
            f"## 의료비 청구 {claim.id}",
            customer_line,
            f"장소: {claim.event.who} | 시간: {claim.event.when} ({tags_str})",
            amount_line,
            f"요약: {claim.ai_hint}",
        ]
        lines.extend(rel_lines)
        return "\n".join(lines)

    customer_md = (
        f"- **고객 정보**: {claim.customer.name} (`{claim.customer.customer_id}`, "
        f"{claim.customer.age}세, 신용등급: **{claim.customer.risk_profile}** / "
        f"{claim.customer.risk_score}점)"
    )
    lines = [
        f"## 의료비 청구 리포트: {claim.id}",
        customer_md,
        "",
        "### 발생 내역",
        f"- **장소**: {claim.event.who}",
        f"- **시간**: {claim.event.when} ({tags_str})",
        f"- **청구액**: {claim.event.amount.value:,}원 (중요도: {claim.event.severity}, 상태: {claim.event.status})",
        f"- **AI 맥락 요약**: {claim.ai_hint}",
    ]
    if rel_lines:
        lines.append("")
        lines.append("### 연관 이벤트")
        lines.extend(rel_lines)
    lines.append("\n---")
    return "\n".join(lines)


def export_jsonld(claims: list[AIReadyMedicalClaim], output_path: Path) -> str:
    """Serialize AI-Ready claims to UTF-8 JSON-LD and write to disk."""
    payload = [c.model_dump(by_alias=True) for c in claims]
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return text


def export_markdown(
    claims: list[AIReadyMedicalClaim],
    output_path: Path,
    *,
    compact: bool = False,
) -> str:
    """Serialize AI-Ready claims to Markdown report and write to disk."""
    text = "\n\n".join(render_claim_markdown(c, compact=compact) for c in claims)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return text
