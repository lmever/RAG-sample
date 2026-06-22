from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages

from rag.retrieval.models import ScoredChunk


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    query: str
    rewritten_query: str
    subqueries: list[str]
    context: list[ScoredChunk]
    answer: str
    sources: list[dict]
    session_id: str
