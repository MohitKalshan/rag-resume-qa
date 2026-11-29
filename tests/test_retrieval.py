"""Tests the retrieval logic with a real FAISS index and a fake embedder (no model download)."""

import faiss
import numpy as np

from app.config import Settings
from app.rag import RAGService
from app.store import Chunk


class FakeEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, texts, **_):
        return np.array([self.vectors[t] for t in texts], dtype=np.float32)


def make_service(min_similarity=0.15):
    index = faiss.IndexFlatIP(3)
    index.add(np.eye(3, dtype=np.float32))  # three orthogonal unit vectors
    chunks = [Chunk(f"chunk{i}", "doc.pdf", i + 1) for i in range(3)]
    q = np.array([0.9, 0.3, 0.0], dtype=np.float32)
    return RAGService(
        Settings(cohere_api_key="test", min_similarity=min_similarity),
        FakeEmbedder({"q": q / np.linalg.norm(q)}),
        index,
        chunks,
    )


def test_filters_each_hit_by_threshold():
    hits = make_service(min_similarity=0.5).retrieve("q", top_k=3)
    assert [h.chunk.text for h in hits] == ["chunk0"]  # chunk1 (~0.32) and chunk2 (0) dropped


def test_top_k_larger_than_index_does_not_crash():
    hits = make_service(min_similarity=-1).retrieve("q", top_k=10)
    assert len(hits) == 3


def test_min_similarity_override_per_call():
    svc = make_service(min_similarity=0.5)
    assert len(svc.retrieve("q", top_k=3, min_similarity=0.2)) == 2  # chunk0 (~0.95) + chunk1 (~0.32)


def test_text_skips_reasoning_thinking_blocks():
    from types import SimpleNamespace as N

    response = N(message=N(content=[N(type="thinking", thinking="hmm"), N(type="text", text="Answer.")]))
    assert RAGService._text(response) == "Answer."
