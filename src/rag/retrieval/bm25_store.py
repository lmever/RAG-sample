from __future__ import annotations

import pickle
import re
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from rag.chunking.chunker import Chunk, load_chunks
from rag.config import ConfigLoader
from rag.ingestion.cleaner import is_mostly_cjk
from rag.retrieval.models import ScoredChunk

_WORD = re.compile(r"[\w]+", re.UNICODE)


class BM25Store:
    def __init__(self, chunks: list[Chunk], tokenized_corpus: list[list[str]]) -> None:
        self.chunks = chunks
        self.tokenized_corpus = tokenized_corpus
        self.model = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "BM25Store":
        tokenized = [_tokenize(chunk.text) for chunk in chunks]
        return cls(chunks=chunks, tokenized_corpus=tokenized)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Store":
        with Path(path).open("rb") as file:
            payload = pickle.load(file)
        return cls(payload["chunks"], payload["tokenized_corpus"])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump({"chunks": self.chunks, "tokenized_corpus": self.tokenized_corpus}, file)

    def search(self, query: str, top_k: int = 20) -> list[ScoredChunk]:
        if self.model is None or not self.chunks:
            return []
        query_tokens = _tokenize(query)
        scores = self.model.get_scores(query_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        best = float(scores[ranked[0]]) if ranked else 0.0
        # BM25Okapi yields non-positive scores on tiny corpora (IDF goes to zero or
        # negative when a term appears in most documents). Fall back to raw token
        # overlap so retrieval still returns the most relevant chunk.
        if best <= 0:
            return self._overlap_search(query_tokens, top_k)
        results: list[ScoredChunk] = []
        for index in ranked[:top_k]:
            chunk = self.chunks[index]
            score = float(scores[index])
            if score <= 0:
                continue
            results.append(
                ScoredChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    score=score,
                    source="bm25",
                )
            )
        return results

    def _overlap_search(self, query_tokens: list[str], top_k: int) -> list[ScoredChunk]:
        query_set = set(query_tokens)
        if not query_set:
            return []
        scored: list[tuple[int, float]] = []
        for index, tokens in enumerate(self.tokenized_corpus):
            overlap = sum(1 for token in tokens if token in query_set)
            if overlap > 0:
                scored.append((index, float(overlap)))
        scored.sort(key=lambda item: item[1], reverse=True)
        results: list[ScoredChunk] = []
        for index, score in scored[:top_k]:
            chunk = self.chunks[index]
            results.append(
                ScoredChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    score=score,
                    source="bm25",
                )
            )
        return results


def build_bm25_index(config: ConfigLoader | None = None) -> BM25Store:
    config = config or ConfigLoader()
    chunks = load_chunks(config=config)
    store = BM25Store.build(chunks)
    store.save(config.get_path("paths.indices_dir", "data/indices") / "bm25.pkl")
    return store


def load_bm25_index(config: ConfigLoader | None = None) -> BM25Store:
    config = config or ConfigLoader()
    return BM25Store.load(config.get_path("paths.indices_dir", "data/indices") / "bm25.pkl")


def _tokenize(text: str) -> list[str]:
    if is_mostly_cjk(text):
        return [token.strip() for token in jieba.lcut(text) if token.strip()]
    return [token.lower() for token in _WORD.findall(text)]
