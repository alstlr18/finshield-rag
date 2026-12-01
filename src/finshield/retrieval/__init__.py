"""FinShield retrieval package: FAISS, Chroma, and Hybrid search engines."""

from finshield.retrieval.faiss_store import (
    ChunkRecord,
    FAISSVectorStore,
    SearchResult,
    chunk_text,
)

__all__ = [
    "ChunkRecord",
    "FAISSVectorStore",
    "SearchResult",
    "chunk_text",
]
