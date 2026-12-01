"""FAISS Cosine-Similarity Vector Store with disk persistence and chunking helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import faiss
import numpy as np


@dataclass(frozen=True)
class ChunkRecord:
    """Single indexed text chunk with structured metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    """Retrieved chunk paired with its cosine similarity score."""

    chunk: ChunkRecord
    score: float


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping character chunks safely."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start += step
    return chunks


class FAISSVectorStore:
    """Cosine-similarity FAISS vector index using L2-normalized IndexFlatIP."""

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.records: list[ChunkRecord] = []

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        arr = np.ascontiguousarray(arr.copy())
        faiss.normalize_L2(arr)
        return arr

    @property
    def size(self) -> int:
        return int(self.index.ntotal)

    def add(self, records: list[ChunkRecord], embeddings: np.ndarray) -> None:
        """Add chunk records and their corresponding embedding matrix (N, D)."""
        if len(records) != len(embeddings):
            raise ValueError(
                f"Record count ({len(records)}) != embedding count ({len(embeddings)})"
            )
        if not records:
            return
        normed = self._normalize(embeddings)
        if normed.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dim ({normed.shape[1]}) != index dim ({self.dimension})"
            )
        self.index.add(normed)
        self.records.extend(records)

    def search(self, query_embedding: np.ndarray, k: int = 3) -> list[SearchResult]:
        """Return top-k most similar chunks ranked by cosine similarity."""
        if self.size == 0 or k <= 0:
            return []
        top_k = min(k, self.size)
        q_norm = self._normalize(query_embedding)
        scores, indices = self.index.search(q_norm, top_k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            results.append(SearchResult(chunk=self.records[int(idx)], score=float(score)))
        return results

    def save(self, directory: Path) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        payload = {
            "dimension": self.dimension,
            "records": [asdict(r) for r in self.records],
        }
        (directory / "records.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> FAISSVectorStore:
        """Load a previously persisted FAISS index and chunk metadata."""
        index_path = directory / "index.faiss"
        meta_path = directory / "records.json"
        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"FAISS store files missing in {directory}")

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        store = cls(dimension=int(payload["dimension"]))
        store.index = faiss.read_index(str(index_path))
        store.records = [ChunkRecord(**item) for item in payload["records"]]
        return store
