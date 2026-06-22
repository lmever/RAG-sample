from rag.chunking.chunker import Chunk
from rag.retrieval.bm25_store import BM25Store
from rag.retrieval.hybrid_retriever import _rrf
from rag.retrieval.models import ScoredChunk


def test_bm25_retrieves_relevant_chunk():
    chunks = [
        Chunk("1", "年度收入增长来自企业客户", {"chunk_id": "1", "source": "a"}),
        Chunk("2", "员工餐厅菜单更新", {"chunk_id": "2", "source": "b"}),
    ]
    store = BM25Store.build(chunks)
    results = store.search("企业客户收入", top_k=1)
    assert results[0].chunk_id == "1"


def test_rrf_deduplicates_and_fuses():
    a = ScoredChunk("1", "a", {"chunk_id": "1"}, 0.9, "bm25")
    b = ScoredChunk("1", "a", {"chunk_id": "1"}, 0.8, "faiss")
    c = ScoredChunk("2", "b", {"chunk_id": "2"}, 0.7, "faiss")
    fused = _rrf([[a], [b, c]], top_k=2, rrf_k=60)
    assert fused[0].chunk_id == "1"
    assert fused[0].metadata["retrieval_sources"] == ["bm25", "faiss"]
