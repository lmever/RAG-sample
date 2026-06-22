from __future__ import annotations

import json
from pathlib import Path

from loguru import logger

from rag.config import ConfigLoader
from rag.ingestion.loaders import LoadedDocument, load_document

SUPPORTED_SUFFIXES = {".pdf", ".docx"}


def ingest_documents(
    raw_dir: str | Path | None = None,
    cleaned_dir: str | Path | None = None,
    reset: bool = False,
    config: ConfigLoader | None = None,
) -> list[Path]:
    config = config or ConfigLoader()
    raw_path = Path(raw_dir) if raw_dir else config.get_path("paths.raw_dir", "data/raw")
    cleaned_path = Path(cleaned_dir) if cleaned_dir else config.get_path("paths.cleaned_dir", "data/cleaned")
    if not raw_path.is_absolute():
        raw_path = config.project_root / raw_path
    if not cleaned_path.is_absolute():
        cleaned_path = config.project_root / cleaned_path
    cleaned_path.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for source_path in sorted(raw_path.rglob("*")):
        if not source_path.is_file() or source_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        output_path = cleaned_path / f"{source_path.stem}.{source_path.suffix.lower().lstrip('.')}.json"
        if output_path.exists() and not reset:
            logger.info(f"Skip already ingested document: {source_path}")
            written.append(output_path)
            continue
        document = load_document(source_path, base_dir=raw_path)
        _write_loaded_document(document, output_path)
        logger.info(f"Ingested {source_path} -> {output_path}")
        written.append(output_path)
    return written


def _write_loaded_document(document: LoadedDocument, output_path: Path) -> None:
    payload = {
        "doc_id": document.doc_id,
        "source": document.source,
        "file_type": document.file_type,
        "sections": [
            {"text": section.text, "metadata": section.metadata}
            for section in document.sections
        ],
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
