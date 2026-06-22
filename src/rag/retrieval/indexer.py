from __future__ import annotations

from pathlib import Path

from loguru import logger

from rag.config import ConfigLoader
from rag.retrieval.bm25_store import build_bm25_index
from rag.retrieval.faiss_store import build_faiss_index
from rag.retrieval.pgvector_store import build_pgvector_index


def build_indices(config: ConfigLoader | None = None) -> None:
    config = config or ConfigLoader()
    chunks_file = config.get_path("paths.chunks_file", "data/chunks/chunks.jsonl")
    if not chunks_file.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_file}. Run rag ingest first.")
    logger.info("Building BM25 index")
    build_bm25_index(config)
    try:
        logger.info("Building FAISS index")
        build_faiss_index(config)
    except Exception as exc:  # embedding endpoint/model may be unavailable
        logger.warning(
            f"Skipping FAISS index (embedding unavailable): {exc}. "
            "Retrieval will fall back to BM25 only."
        )
    if config.get("retrieval.use_pgvector", False):
        logger.info("Building PGVector index")
        build_pgvector_index(config)


def index_status(config: ConfigLoader | None = None) -> dict[str, object]:
    config = config or ConfigLoader()
    indices_dir = config.get_path("paths.indices_dir", "data/indices")
    chunks_file = config.get_path("paths.chunks_file", "data/chunks/chunks.jsonl")
    chunk_count = 0
    if chunks_file.exists():
        with chunks_file.open("r", encoding="utf-8") as file:
            chunk_count = sum(1 for line in file if line.strip())
    return {
        "chunks_file": str(chunks_file),
        "chunk_count": chunk_count,
        "bm25": (indices_dir / "bm25.pkl").exists(),
        "faiss": (indices_dir / "faiss" / "index.faiss").exists(),
        "pgvector_enabled": bool(config.get("retrieval.use_pgvector", False)),
    }
