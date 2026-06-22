from __future__ import annotations

from langchain_core.documents import Document

from rag.chunking.chunker import Chunk, load_chunks
from rag.config import ConfigLoader
from rag.embeddings.embedder import get_embedder
from rag.retrieval.models import ScoredChunk


def _import_pgvector():
    try:
        from langchain_postgres import PGVector
    except ImportError as exc:
        raise RuntimeError(
            "PGVector support requires optional dependencies. "
            "Install with: pip install -e .[pgvector]"
        ) from exc
    return PGVector


def build_pgvector_index(config: ConfigLoader | None = None):
    config = config or ConfigLoader()
    PGVector = _import_pgvector()
    connection = config.get_secret("retrieval.pgvector_dsn_env")
    collection_name = config.get("retrieval.collection_name", "enterprise_rag")
    chunks = load_chunks(config=config)
    documents = [_to_document(chunk) for chunk in chunks]
    return PGVector.from_documents(
        documents=documents,
        embedding=get_embedder(),
        connection=connection,
        collection_name=collection_name,
        pre_delete_collection=True,
    )


def load_pgvector_index(config: ConfigLoader | None = None):
    config = config or ConfigLoader()
    PGVector = _import_pgvector()
    return PGVector(
        embeddings=get_embedder(),
        connection=config.get_secret("retrieval.pgvector_dsn_env"),
        collection_name=config.get("retrieval.collection_name", "enterprise_rag"),
    )


def search_pgvector(store, query: str, top_k: int = 20) -> list[ScoredChunk]:
    output: list[ScoredChunk] = []
    for document, distance in store.similarity_search_with_score(query, k=top_k):
        metadata = dict(document.metadata)
        output.append(
            ScoredChunk(
                chunk_id=metadata.get("chunk_id", ""),
                text=document.page_content,
                metadata=metadata,
                score=1.0 / (1.0 + float(distance)),
                source="pgvector",
            )
        )
    return [item for item in output if item.chunk_id]


def _to_document(chunk: Chunk) -> Document:
    metadata = dict(chunk.metadata)
    metadata.setdefault("chunk_id", chunk.chunk_id)
    return Document(page_content=chunk.text, metadata=metadata)
