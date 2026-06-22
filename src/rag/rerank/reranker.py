from __future__ import annotations

from functools import lru_cache

from rag.config import ConfigLoader
from rag.retrieval.models import ScoredChunk


class Reranker:
    def __init__(self, config: ConfigLoader | None = None) -> None:
        self.config = config or ConfigLoader()
        self.enabled = bool(self.config.get("reranker.enabled", False))
        self.model_name = self.config.get("reranker.model", "BAAI/bge-reranker-v2-m3")
        self.top_n = int(self.config.get("reranker.top_n", 5))
        self.threshold = float(self.config.get("reranker.score_threshold", 0.0))
        self._model = None

    def rerank(self, query: str, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        if not chunks:
            return []
        if not self.enabled:
            return chunks[: self.top_n]
        model = self._load_model()
        scores = model.predict([(query, chunk.text) for chunk in chunks])
        reranked: list[ScoredChunk] = []
        for chunk, score in zip(chunks, scores):
            score = float(score)
            if score < self.threshold:
                continue
            metadata = dict(chunk.metadata)
            metadata["rerank_score"] = score
            reranked.append(
                ScoredChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=metadata,
                    score=score,
                    source=chunk.source,
                )
            )
        return sorted(reranked, key=lambda item: item.score, reverse=True)[: self.top_n]

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model
