from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument

from rag.ingestion.cleaner import clean_text


@dataclass(slots=True)
class RawSection:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LoadedDocument:
    doc_id: str
    source: str
    file_type: str
    sections: list[RawSection]


def load_document(path: str | Path, base_dir: str | Path | None = None) -> LoadedDocument:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path, base_dir)
    if suffix == ".docx":
        return load_docx(path, base_dir)
    raise ValueError(f"Unsupported document type: {path.suffix}. Only PDF and DOCX are supported in v1.")


def load_pdf(path: Path, base_dir: str | Path | None = None) -> LoadedDocument:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("pymupdf is required to load PDF files") from exc

    doc_id = _doc_id(path)
    source = _source(path, base_dir)
    sections: list[RawSection] = []
    with fitz.open(path) as pdf:
        for page_index, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                sections.append(
                    RawSection(
                        text=text,
                        metadata={
                            "source": source,
                            "file_type": "pdf",
                            "page": page_index,
                            "doc_id": doc_id,
                        },
                    )
                )
    return LoadedDocument(doc_id=doc_id, source=source, file_type="pdf", sections=sections)


def load_docx(path: Path, base_dir: str | Path | None = None) -> LoadedDocument:
    doc_id = _doc_id(path)
    source = _source(path, base_dir)
    document = DocxDocument(path)
    parts: list[str] = []
    for paragraph in document.paragraphs:
        text = clean_text(paragraph.text)
        if text:
            parts.append(text)
    for table in document.tables:
        for row in table.rows:
            values = [clean_text(cell.text) for cell in row.cells]
            values = [value for value in values if value]
            if values:
                parts.append(" | ".join(values))
    text = clean_text("\n".join(parts))
    sections = []
    if text:
        sections.append(
            RawSection(
                text=text,
                metadata={
                    "source": source,
                    "file_type": "docx",
                    "page": None,
                    "doc_id": doc_id,
                },
            )
        )
    return LoadedDocument(doc_id=doc_id, source=source, file_type="docx", sections=sections)


def _doc_id(path: Path) -> str:
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    return digest


def _source(path: Path, base_dir: str | Path | None = None) -> str:
    if base_dir is None:
        return path.as_posix()
    try:
        return path.relative_to(Path(base_dir)).as_posix()
    except ValueError:
        return path.as_posix()
