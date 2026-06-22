import json

from rag.chunking.chunker import build_chunks
from rag.config import ConfigLoader


def test_build_chunks_writes_jsonl(tmp_path, monkeypatch):
    cleaned = tmp_path / "cleaned"
    cleaned.mkdir()
    chunks = tmp_path / "chunks.jsonl"
    payload = {
        "doc_id": "doc1",
        "source": "a.docx",
        "file_type": "docx",
        "sections": [{"text": "业务流程" * 200, "metadata": {"source": "a.docx", "doc_id": "doc1"}}],
    }
    (cleaned / "a.docx.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    config = ConfigLoader()
    config.config["chunking"] = {"chunk_size": 100, "chunk_overlap": 10}
    result = build_chunks(cleaned_dir=cleaned, chunks_file=chunks, config=config)
    assert result
    assert chunks.exists()
    assert result[0].metadata["chunk_id"] == result[0].chunk_id
