from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from rag.config import ConfigLoader
from rag.ingestion.cleaner import is_mostly_cjk


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


def build_chunks(
    cleaned_dir: str | Path | None = None,
    chunks_file: str | Path | None = None,
    config: ConfigLoader | None = None,
) -> list[Chunk]:
    config = config or ConfigLoader()
    cleaned_path = Path(cleaned_dir) if cleaned_dir else config.get_path("paths.cleaned_dir", "data/cleaned")
    chunks_path = Path(chunks_file) if chunks_file else config.get_path("paths.chunks_file", "data/chunks/chunks.jsonl")
    if not cleaned_path.is_absolute():
        cleaned_path = config.project_root / cleaned_path
    if not chunks_path.is_absolute():
        chunks_path = config.project_root / chunks_path
    chunks_path.parent.mkdir(parents=True, exist_ok=True)

    chunks: list[Chunk] = []
    for json_path in sorted(cleaned_path.glob("*.json")):
        with json_path.open("r", encoding="utf-8") as file:
            document = json.load(file)
        chunks.extend(_chunk_document(document, config))

    with chunks_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    logger.info(f"Wrote {len(chunks)} chunks to {chunks_path}")
    return chunks


def load_chunks(chunks_file: str | Path | None = None, config: ConfigLoader | None = None) -> list[Chunk]:
    config = config or ConfigLoader()
    chunks_path = Path(chunks_file) if chunks_file else config.get_path("paths.chunks_file", "data/chunks/chunks.jsonl")
    if not chunks_path.is_absolute():
        chunks_path = config.project_root / chunks_path
    if not chunks_path.exists():
        return []
    chunks: list[Chunk] = []
    with chunks_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            item = json.loads(line)
            chunks.append(Chunk(**item))
    return chunks


def _chunk_document(document: dict[str, Any], config: ConfigLoader) -> list[Chunk]:
    size = int(config.get("chunking.chunk_size", 512))
    overlap = int(config.get("chunking.chunk_overlap", 64))
    output: list[Chunk] = []
    index = 0
    for section in document.get("sections", []):
        text = section.get("text", "")
        metadata = section.get("metadata", {})
        splitter = _splitter(text, size, overlap)
        for piece in splitter.split_text(text):
            piece = piece.strip()
            if not piece:
                continue
            chunk_id = f"{document['doc_id']}:{index:06d}"
            chunk_metadata = dict(metadata)
            chunk_metadata.update({"chunk_id": chunk_id, "chunk_index": index})
            output.append(Chunk(chunk_id=chunk_id, text=piece, metadata=chunk_metadata))
            index += 1
    return output


def _splitter(text: str, size: int, overlap: int) -> RecursiveCharacterTextSplitter:
    if is_mostly_cjk(text):
        separators = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    else:
        separators = ["\n\n", "\n", ". ", " ", ""]
    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=separators,
        length_function=len,
    )
