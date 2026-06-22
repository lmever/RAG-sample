from rag.retrieval.models import ScoredChunk
from rag.agent.graph import _format_context, _sources


def test_format_context_and_sources():
    chunks = [
        ScoredChunk("1", "内容A", {"source": "a.pdf", "page": 1}, 1.0, "hybrid"),
        ScoredChunk("2", "内容B", {"source": "a.pdf", "page": 1}, 0.9, "hybrid"),
    ]
    context = _format_context(chunks, 1000)
    sources = _sources(chunks)
    assert "内容A" in context
    assert len(sources) == 1
