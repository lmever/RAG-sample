from __future__ import annotations

import os
from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., description="User question")
    session_id: str = Field("default", description="Conversation session id")


class SourceItem(BaseModel):
    source: Optional[str] = None
    page: Optional[int] = None
    chunk_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)
    query: str
    session_id: str


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchHit(BaseModel):
    chunk_id: str
    score: float
    source: Optional[str] = None
    page: Optional[int] = None
    text: str


class SearchResponse(BaseModel):
    hits: list[SearchHit] = Field(default_factory=list)


class IngestRequest(BaseModel):
    reset: bool = False


class IngestResponse(BaseModel):
    documents: int
    chunks: int


class IndexBuildResponse(BaseModel):
    status: str = "ok"


class IndexStatusResponse(BaseModel):
    chunks_file: str
    chunk_count: int
    bm25: bool
    faiss: bool
    pgvector_enabled: bool
