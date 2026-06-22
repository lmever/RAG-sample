from __future__ import annotations

import os

from rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    IndexBuildResponse,
    IndexStatusResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
)
from rag.config import ConfigLoader


def create_app():
    try:
        from fastapi import Depends, FastAPI, Header, HTTPException
    except ImportError as exc:
        raise RuntimeError(
            "API server requires optional dependencies. Install with: pip install -e .[api]"
        ) from exc

    config = ConfigLoader()
    app = FastAPI(title="Enterprise RAG API", version="0.1.0")

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = os.getenv("RAG_API_KEY")
        if not expected:
            return  # auth disabled when RAG_API_KEY is unset
        if x_api_key != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
    def chat(request: ChatRequest) -> ChatResponse:
        from rag.agent.graph import ask

        result = ask(request.message, session_id=request.session_id)
        return ChatResponse(
            answer=result["answer"],
            sources=result.get("sources", []),
            query=result.get("query", request.message),
            session_id=request.session_id,
        )

    @app.post("/v1/search", response_model=SearchResponse, dependencies=[Depends(require_api_key)])
    def search(request: SearchRequest) -> SearchResponse:
        from rag.retrieval.hybrid_retriever import HybridRetriever

        retriever = HybridRetriever(config).load()
        hits = retriever.retrieve(request.query, top_k=request.top_k)
        return SearchResponse(
            hits=[
                {
                    "chunk_id": hit.chunk_id,
                    "score": hit.score,
                    "source": hit.metadata.get("source"),
                    "page": hit.metadata.get("page"),
                    "text": hit.text,
                }
                for hit in hits
            ]
        )

    @app.post("/v1/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
    def ingest(request: IngestRequest) -> IngestResponse:
        from rag.chunking.chunker import build_chunks
        from rag.ingestion.pipeline import ingest_documents

        documents = ingest_documents(reset=request.reset, config=config)
        chunks = build_chunks(config=config)
        return IngestResponse(documents=len(documents), chunks=len(chunks))

    @app.post("/v1/index/build", response_model=IndexBuildResponse, dependencies=[Depends(require_api_key)])
    def index_build() -> IndexBuildResponse:
        from rag.retrieval.indexer import build_indices

        build_indices(config)
        return IndexBuildResponse(status="ok")

    @app.get("/v1/index/status", response_model=IndexStatusResponse, dependencies=[Depends(require_api_key)])
    def index_status_endpoint() -> IndexStatusResponse:
        from rag.retrieval.indexer import index_status

        return IndexStatusResponse(**index_status(config))

    return app


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "API server requires optional dependencies. Install with: pip install -e .[api]"
        ) from exc
    uvicorn.run(create_app(), host=host, port=port)
