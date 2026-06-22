from __future__ import annotations

import re

from rag.retrieval.models import ScoredChunk

_REFUSAL_MARKERS = (
    "无法确认",
    "无法回答",
    "资料不足",
    "没有相关",
    "未找到",
    "不包含",
    "无法提供",
    "cannot",
    "not enough",
    "no information",
)


def recall_at_k(expected_sources: list[str], retrieved: list[ScoredChunk], k: int) -> float:
    """命中即 1.0：top-k 召回的来源中是否包含任一期望来源。"""
    if not expected_sources:
        return 1.0
    top_sources = {
        (chunk.metadata.get("source") or "") for chunk in retrieved[:k]
    }
    hit = any(_source_match(exp, top_sources) for exp in expected_sources)
    return 1.0 if hit else 0.0


def reciprocal_rank(expected_sources: list[str], retrieved: list[ScoredChunk]) -> float:
    if not expected_sources:
        return 1.0
    for rank, chunk in enumerate(retrieved, start=1):
        source = chunk.metadata.get("source") or ""
        if any(_source_match(exp, {source}) for exp in expected_sources):
            return 1.0 / rank
    return 0.0


def is_refusal(answer: str) -> bool:
    text = (answer or "").lower()
    return any(marker.lower() in text for marker in _REFUSAL_MARKERS)


def refusal_correctness(answerable: bool, answer: str) -> float:
    """对 out-of-scope 问题应拒答；对可答问题不应拒答。"""
    refused = is_refusal(answer)
    if answerable:
        return 0.0 if refused else 1.0
    return 1.0 if refused else 0.0


def _source_match(expected: str, candidates: set[str]) -> bool:
    expected = expected.strip()
    for candidate in candidates:
        if not candidate:
            continue
        if expected == candidate or expected in candidate or candidate.endswith(expected):
            return True
    return False
