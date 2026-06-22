from rag.evaluation.metrics import (
    is_refusal,
    recall_at_k,
    reciprocal_rank,
    refusal_correctness,
)
from rag.retrieval.models import ScoredChunk


def _chunk(source: str) -> ScoredChunk:
    return ScoredChunk("c", "text", {"source": source}, 1.0, "hybrid")


def test_recall_and_mrr():
    retrieved = [_chunk("other.docx"), _chunk("travel_policy.docx")]
    assert recall_at_k(["travel_policy.docx"], retrieved, k=2) == 1.0
    assert recall_at_k(["travel_policy.docx"], retrieved, k=1) == 0.0
    assert reciprocal_rank(["travel_policy.docx"], retrieved) == 0.5


def test_refusal_logic():
    assert is_refusal("根据当前知识库资料无法确认")
    assert not is_refusal("一线城市上限为600元")
    # answerable question answered -> correct
    assert refusal_correctness(True, "答案是600元") == 1.0
    # out-of-scope question refused -> correct
    assert refusal_correctness(False, "资料不足，无法确认") == 1.0
    # out-of-scope question answered anyway -> wrong (hallucination)
    assert refusal_correctness(False, "在上海举办") == 0.0
