from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rag.config import ConfigLoader
from rag.retrieval.bm25_store import BM25Store, load_bm25_index
from rag.retrieval.faiss_store import load_faiss_index, search_faiss
from rag.retrieval.models import ScoredChunk
from rag.retrieval.pgvector_store import load_pgvector_index, search_pgvector


class HybridRetriever:
    def __init__(self, config: ConfigLoader | None = None) -> None:
        self.config = config or ConfigLoader()
        self.bm25: BM25Store | None = None
        self.faiss = None
        self.pgvector = None

    def load(self) -> "HybridRetriever":
        indices_dir = self.config.get_path("paths.indices_dir", "data/indices")
        bm25_path = indices_dir / "bm25.pkl"
        faiss_path = indices_dir / "faiss"
        if bm25_path.exists() and self.config.get("retrieval.use_bm25", True):
            self.bm25 = load_bm25_index(self.config)
        if faiss_path.exists() and self.config.get("retrieval.use_faiss", True):
            self.faiss = load_faiss_index(self.config)
        if self.config.get("retrieval.use_pgvector", False):
            self.pgvector = load_pgvector_index(self.config)
        return self

    def retrieve(self, query: str, top_k: int | None = None) -> list[ScoredChunk]:
        top_k = top_k or int(self.config.get("retrieval.top_k", 8))
        fetch_k = int(self.config.get("retrieval.fetch_k", 20))
        tasks = []
        with ThreadPoolExecutor(max_workers=3) as executor:
            if self.bm25 is not None:
                tasks.append(executor.submit(self.bm25.search, query, fetch_k))
            if self.faiss is not None:
                tasks.append(executor.submit(search_faiss, self.faiss, query, fetch_k))
            if self.pgvector is not None:
                tasks.append(executor.submit(search_pgvector, self.pgvector, query, fetch_k))
            result_lists = [task.result() for task in tasks]
        return _rrf(result_lists, top_k=top_k, rrf_k=int(self.config.get("retrieval.rrf_k", 60)))


def _rrf(result_lists: list[list[ScoredChunk]], top_k: int, rrf_k: int) -> list[ScoredChunk]:
    fused_scores: dict[str, float] = defaultdict(float)
    chunks: dict[str, ScoredChunk] = {}
    sources: dict[str, set[str]] = defaultdict(set)
    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            fused_scores[result.chunk_id] += 1.0 / (rrf_k + rank)
            sources[result.chunk_id].add(result.source)
            if result.chunk_id not in chunks or result.score > chunks[result.chunk_id].score:
                chunks[result.chunk_id] = result
    fused: list[ScoredChunk] = []
    for chunk_id, score in sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]:
        chunk = chunks[chunk_id]
        metadata = dict(chunk.metadata)
        metadata["retrieval_sources"] = sorted(sources[chunk_id])
        fused.append(
            ScoredChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                metadata=metadata,
                score=score,
                source="hybrid",
            )
        )
    return fused
