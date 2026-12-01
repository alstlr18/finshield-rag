"""Unit tests for Week 3 chunking, FAISS vector store, and LLM caching/routing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from finshield.config import Settings
from finshield.llm import LLMResponse, MultiProviderLLM, ResponseCache
from finshield.retrieval import ChunkRecord, FAISSVectorStore, chunk_text


def test_chunk_text_with_overlap() -> None:
    text = "A" * 120
    chunks = chunk_text(text, chunk_size=50, overlap=10)
    assert len(chunks) == 3
    assert len(chunks[0]) == 50
    assert len(chunks[1]) == 50
    assert len(chunks[2]) == 40


def test_chunk_text_invalid_params() -> None:
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=50, overlap=50)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, overlap=0)


def test_faiss_cosine_search_and_persistence(tmp_path: Path) -> None:
    store = FAISSVectorStore(dimension=4)
    records = [
        ChunkRecord(chunk_id="c1", text="예금 가입 고객 - 31세 기술자", metadata={"sub": "yes"}),
        ChunkRecord(chunk_id="c2", text="주택 대출 연체 고객", metadata={"sub": "no"}),
        ChunkRecord(chunk_id="c3", text="신혼부부 디딤돌 대출", metadata={"sub": "no"}),
    ]
    # Note: non-unit vectors to verify L2 normalization works properly
    embeddings = np.array(
        [
            [10.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.add(records, embeddings)
    assert store.size == 3

    query = np.array([[2.0, 0.1, 0.0, 0.0]], dtype=np.float32)
    hits = store.search(query, k=2)
    assert len(hits) == 2
    assert hits[0].chunk.chunk_id == "c1"
    assert hits[0].score > 0.99

    # Persist and reload
    save_dir = tmp_path / "faiss_idx"
    store.save(save_dir)
    loaded = FAISSVectorStore.load(save_dir)
    assert loaded.size == 3
    loaded_hits = loaded.search(query, k=1)
    assert loaded_hits[0].chunk.chunk_id == "c1"
    assert loaded_hits[0].chunk.metadata["sub"] == "yes"


def test_response_cache_and_model_routing() -> None:
    cache = ResponseCache()
    key = ResponseCache.make_key("gemini", "gemini-2.5-flash", "sys", "hello", 0.2)
    assert cache.get(key) is None

    cache.set(
        key,
        LLMResponse(
            text="답변입니다",
            provider="gemini",
            model="gemini-2.5-flash",
            latency_ms=350.0,
            cached=False,
            input_tokens=100,
            output_tokens=40,
        ),
    )
    hit = cache.get(key)
    assert hit is not None
    assert hit.cached is True
    assert hit.latency_ms == 0.0
    assert hit.text == "답변입니다"

    # Model routing check for OpenAI provider (fast vs high complexity)
    openai_llm = MultiProviderLLM(
        Settings(_env_file=None, llm_provider="openai", openai_llm_model="gpt-4o-mini")
    )
    assert openai_llm.select_model("안녕?") == "gpt-4o-mini"
    assert openai_llm.select_model("A보험과 B보험 약관 면책 조항 비교해줘") == "gpt-4o"
