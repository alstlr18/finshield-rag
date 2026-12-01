"""Week 3 Lab (3-5차시): Real Banking CSV -> AI-Ready -> Chunking -> FAISS -> LLM RAG.

Reproduces K-MOOC Week 3 with FinShield upgrades:
- Multi-provider LLM & Embedding support (works out-of-the-box with free Gemini API!)
- Cosine-similarity FAISS (L2-normalized IndexFlatIP) with disk persistence
- Stratified sampling option for fast free-tier execution without rate-limit friction
- Response caching demonstration (2nd identical query returns in ~0ms)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from finshield.config import get_settings
from finshield.llm import MultiProviderEmbedder, MultiProviderLLM
from finshield.retrieval import ChunkRecord, FAISSVectorStore, chunk_text


def format_bank_customer_ai_ready(row: pd.Series) -> str:
    """Convert a merged banking customer+event row into an AI-Ready document."""
    return (
        f"[Customer Profile]\n"
        f"- Customer ID: {row['customer_id']}\n"
        f"- Age: {row['age']}\n"
        f"- Job: {row['job']}\n"
        f"- Marital: {row['marital']}\n"
        f"- Education: {row['education']}\n"
        f"- Default: {row['default']}\n"
        f"- Housing Loan: {row['housing']}\n"
        f"- Personal Loan: {row['loan']}\n\n"
        f"[Interaction]\n"
        f"- Contact: {row['contact']}\n"
        f"- Month / Day: {row['month']} / {row['day_of_week']}\n"
        f"- Campaign Count: {row['campaign']}\n"
        f"- Days Since Last: {row['pdays']}\n"
        f"- Previous Contacts: {row['previous']}\n"
        f"- Previous Outcome: {row['poutcome']}\n\n"
        f"[Outcome]\n"
        f"- Deposit Subscribed: {row['deposit_subscribed']}"
    )


def load_and_merge_bank_data(
    customers_path: Path,
    events_path: Path,
    sample_size: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Load real Week 3 CSVs, merge on customer_id, and optionally stratified-sample."""
    customers_df = pd.read_csv(customers_path)
    events_df = pd.read_csv(events_path)
    merged = customers_df.merge(events_df, on="customer_id", how="left")

    if sample_size > 0 and sample_size < len(merged):
        yes_df = merged[merged["deposit_subscribed"] == "yes"]
        no_df = merged[merged["deposit_subscribed"] != "yes"]
        n_yes = min(len(yes_df), sample_size // 2)
        n_no = min(len(no_df), sample_size - n_yes)
        sampled = pd.concat(
            [
                yes_df.sample(n=n_yes, random_state=seed),
                no_df.sample(n=n_no, random_state=seed),
            ],
            ignore_index=True,
        )
        return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return merged


def build_or_load_faiss_store(
    merged_df: pd.DataFrame,
    embedder: MultiProviderEmbedder,
    store_dir: Path,
    *,
    chunk_size: int = 500,
    overlap: int = 50,
    batch_size: int = 50,
    rebuild: bool = False,
) -> FAISSVectorStore:
    """Load persisted FAISS index if present, otherwise chunk, embed, and save."""
    if not rebuild and (store_dir / "index.faiss").exists() and (store_dir / "records.json").exists():
        print(f"[Cache Hit] 저장된 FAISS 인덱스를 불러옵니다: {store_dir}")
        return FAISSVectorStore.load(store_dir)

    records: list[ChunkRecord] = []
    for _, row in merged_df.iterrows():
        content = format_bank_customer_ai_ready(row)
        pieces = chunk_text(content, chunk_size=chunk_size, overlap=overlap)
        for piece_idx, piece in enumerate(pieces):
            records.append(
                ChunkRecord(
                    chunk_id=f"{row['customer_id']}_c{piece_idx}",
                    text=piece,
                    metadata={
                        "customer_id": str(row["customer_id"]),
                        "deposit_subscribed": str(row["deposit_subscribed"]),
                        "job": str(row["job"]),
                        "age": int(row["age"]),
                    },
                )
            )

    print(f"[Indexing] 총 {len(records)}개 청크 임베딩 중 ({embedder.provider})...")
    vectors = embedder.embed_documents([r.text for r in records], batch_size=batch_size)
    store = FAISSVectorStore(dimension=int(vectors.shape[1]))
    store.add(records, vectors)
    store.save(store_dir)
    print(f"[Saved] FAISS 인덱스 저장 완료: {store_dir} (vectors={store.size}, dim={store.dimension})")
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 3 FAISS + LLM RAG Lab")
    parser.add_argument(
        "--query",
        default="예금 상품에 가입할 가능성이 높은 고객 특징은?",
        help="검색 및 답변 생성에 사용할 질의",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=120,
        help="임베딩할 고객 샘플 수 (0이면 전체 41,188건 인덱싱)",
    )
    parser.add_argument("--top-k", type=int, default=5, help="검색할 상위 문서 수")
    parser.add_argument("--rebuild", action="store_true", help="기존 FAISS 인덱스 무시 후 재생성")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.active_api_key_configured():
        raise SystemExit(
            f"선택된 프로바이더({settings.llm_provider})의 API 키가 .env에 설정되어 있지 않습니다."
        )

    customers_path = settings.data_dir / "raw" / "customers_real.csv"
    events_path = settings.data_dir / "raw" / "events_real.csv"

    print("=== [Week 3 Lab] 실제 은행 CSV 기반 FAISS RAG 파이프라인 ===")
    merged_df = load_and_merge_bank_data(customers_path, events_path, sample_size=args.sample_size)
    yes_ratio = (merged_df["deposit_subscribed"] == "yes").mean() * 100
    print(f"로드 데이터: {len(merged_df)}명 (예금 가입 비율: {yes_ratio:.1f}%)")

    embedder = MultiProviderEmbedder(settings)
    llm = MultiProviderLLM(settings)

    store_dir = Path("vector_store") / f"week03_faiss_{settings.embedding_provider}_n{len(merged_df)}"
    store = build_or_load_faiss_store(merged_df, embedder, store_dir, rebuild=args.rebuild)

    print(f"\n=== [검색] Query: {args.query} (k={args.top_k}) ===")
    q_vec = embedder.embed_query(args.query)
    hits = store.search(q_vec, k=args.top_k)

    context_blocks: list[str] = []
    for rank, hit in enumerate(hits, 1):
        cid = hit.chunk.metadata.get("customer_id", hit.chunk.chunk_id)
        sub = hit.chunk.metadata.get("deposit_subscribed", "?")
        print(f"  [{rank}] {cid} (deposit={sub}) | cosine_score={hit.score:.4f}")
        context_blocks.append(f"[근거 {rank} - {cid}]\n{hit.chunk.text}")

    system_prompt = (
        "당신은 은행 금융 데이터 분석 전문가입니다. "
        "반드시 아래 [Context]에 제공된 고객 근거 자료만을 바탕으로 답변하세요. "
        "근거에 없는 수치는 추측하지 말고, 각 특징 뒤에 참고한 고객 ID(예: C01234)를 출처로 표시하세요."
    )
    joined_context = "\n\n".join(context_blocks)
    user_prompt = (
        f"[Context]\n{joined_context}\n\n"
        f"[Question]\n{args.query}\n\n"
        "위 Context에 근거하여 핵심 특징을 구조화해 한국어로 요약하세요."
    )

    print(f"\n=== [생성] Provider={llm.provider} ===")
    resp = llm.generate(user_prompt, system_prompt=system_prompt, temperature=0.2)
    print(resp.text)
    print(
        f"\n[Metrics] model={resp.model} | latency={resp.latency_ms}ms | "
        f"tokens(in={resp.input_tokens}, out={resp.output_tokens}) | cached={resp.cached}"
    )

    # Demonstrate Week 3 Response Caching strategy
    cached_resp = llm.generate(user_prompt, system_prompt=system_prompt, temperature=0.2)
    print(
        f"[Cache Check] repeat call latency={cached_resp.latency_ms}ms | cached={cached_resp.cached}"
    )


if __name__ == "__main__":
    main()
