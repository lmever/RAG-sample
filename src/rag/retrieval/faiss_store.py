from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from rag.chunking.chunker import Chunk, load_chunks
from rag.config import ConfigLoader
from rag.embeddings.embedder import get_embedder
from rag.retrieval.models import ScoredChunk


def build_faiss_index(config: ConfigLoader | None = None) -> FAISS:
    config = config or ConfigLoader()
    chunks = load_chunks(config=config)
    documents = [_to_document(chunk) for chunk in chunks]
    store = FAISS.from_documents(documents, get_embedder()) if documents else FAISS.from_texts(["empty"], get_embedder())
    index_dir = config.get_path("paths.indices_dir", "data/indices") / "faiss"
    index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(index_dir))
    return store


def load_faiss_index(config: ConfigLoader | None = None) -> FAISS:
    config = config or ConfigLoader()
    index_dir = config.get_path("paths.indices_dir", "data/indices") / "faiss"
    return FAISS.load_local(
        str(index_dir),
        get_embedder(),
        allow_dangerous_deserialization=True,
    )


def search_faiss(store: FAISS, query: str, top_k: int = 20) -> list[ScoredChunk]:
    results: list[ScoredChunk] = []
    for document, distance in store.similarity_search_with_score(query, k=top_k):
        metadata = dict(document.metadata)
        results.append(
            ScoredChunk(
                chunk_id=metadata.get("chunk_id", ""),
                text=document.page_content,
                metadata=metadata,
                score=1.0 / (1.0 + float(distance)),
                source="faiss",
            )
        )
    return [result for result in results if result.chunk_id]


def _to_document(chunk: Chunk) -> Document:
    metadata = dict(chunk.metadata)
    metadata.setdefault("chunk_id", chunk.chunk_id)
    return Document(page_content=chunk.text, metadata=metadata)
