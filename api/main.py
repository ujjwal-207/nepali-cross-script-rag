"""FastAPI application for the NEPSE Cross-Script Financial RAG system.

Endpoints:
  - GET  /health       : Readiness, loaded models/modes, corpus size, uptime.
  - GET  /examples     : Curated 3-script regulatory queries + refusal example.
  - POST /query        : Grounded RAG with full Glass-Box retrieval provenance.
  - POST /query/stream : Server-Sent Events (SSE) streaming with stage provenance.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anyio
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from api.engine import CURATED_EXAMPLES, RAGServiceEngine
from api.schemas import (
    ExamplesResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)

logger = logging.getLogger(__name__)


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """Serialize a named Server-Sent Event frame."""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _parse_cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(engine: RAGServiceEngine | None = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Passing ``engine`` explicitly bypasses environment loading in ``lifespan``
    for deterministic offline tests.
    """

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if engine is not None:
            application.state.engine = engine
        else:
            load_dotenv()
            application.state.engine = await anyio.to_thread.run_sync(
                RAGServiceEngine.from_env
            )
        yield

    application = FastAPI(
        title="NEPSE Cross-Script Financial RAG API",
        description=(
            "Glass-Box Cross-Script Hybrid RAG backend for Nepali financial "
            "regulations (NRB, SEBON, NEPSE, CDSC) across Devanagari, "
            "Romanized Nepali, and English."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    origins = _parse_cors_origins()
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled API exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error while processing RAG request."},
        )

    def _get_engine(request: Request) -> RAGServiceEngine:
        eng = getattr(request.app.state, "engine", None)
        if eng is None:
            raise HTTPException(
                status_code=503, detail="RAG engine is still initializing."
            )
        return eng

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        eng = _get_engine(request)
        return eng.health()

    @application.get("/examples", response_model=ExamplesResponse, tags=["rag"])
    async def examples() -> ExamplesResponse:
        return ExamplesResponse(examples=list(CURATED_EXAMPLES))

    @application.post("/query", response_model=QueryResponse, tags=["rag"])
    async def query(payload: QueryRequest, request: Request) -> QueryResponse:
        eng = _get_engine(request)
        return await anyio.to_thread.run_sync(eng.query, payload)

    @application.post("/query/stream", tags=["rag"])
    async def query_stream(payload: QueryRequest, request: Request) -> StreamingResponse:
        eng = _get_engine(request)

        async def _event_generator() -> AsyncIterator[str]:
            # Bridge synchronous retrieval + requests SSE iterator into async chunks
            # without blocking the FastAPI event loop.
            iterator = eng.stream_query(payload)
            sentinel = object()

            def _next_event() -> Any:
                return next(iterator, sentinel)

            try:
                while True:
                    item = await anyio.to_thread.run_sync(_next_event)
                    if item is sentinel:
                        break
                    event_name, event_data = item
                    yield _format_sse(event_name, event_data)
            except ValueError as exc:
                yield _format_sse("error", {"detail": str(exc)})
            except Exception as exc:
                logger.exception("Error during SSE streaming: %s", exc)
                yield _format_sse(
                    "error",
                    {"detail": "Internal error during streaming response."},
                )

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return application


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "9000")),
        reload=os.environ.get("RELOAD", "false").lower() == "true",
    )
