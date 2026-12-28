"""FastAPI entry point for FinBase Customer Support Assistant."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.routes.chat import router as chat_router
from app.schemas.chat_schema import ErrorResponse, HealthResponse
from app.services.embeddings import get_embedding_service
from app.services.vector_store import VectorStore
from app.utils.observability import configure_logging, request_context_middleware, request_id_var

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger("finbase.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = VectorStore()
    stats = store.index_documents()
    app.state.vector_store = store
    logger.info("Startup complete: %d indexed chunks, %s", store.count(), stats)
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Grounded RAG customer support assistant over six FinBase financial policy PDFs.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)
app.middleware("http")(request_context_middleware)
app.include_router(chat_router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s", request.url.path)
    payload = ErrorResponse(
        error="internal_server_error",
        detail="An unexpected error occurred.",
        request_id=request_id_var.get(),
    )
    return JSONResponse(status_code=500, content=payload.model_dump())


@app.get("/", response_model=dict[str, str])
def home() -> dict[str, str]:
    return {"message": "FinBase Customer Support Assistant API is running", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    store = VectorStore()
    embedder = get_embedding_service()
    return HealthResponse(
        status="ok" if store.count() > 0 else "degraded",
        indexed_chunks=store.count(),
        documents_indexed=store.indexed_sources(),
        embedding_model=embedder.model_name,
        llm_provider=settings.llm_provider,
        llm_configured=bool(settings.llm_api_key),
    )


@app.post("/api/reindex")
def reindex() -> dict[str, object]:
    """Force a clean rebuild of the vector index from the six PDFs."""
    store = VectorStore()
    result = store.index_documents(force=True)
    from app.routes.chat import _retriever

    _retriever.invalidate_cache()
    return {"status": "reindexed", "chunks": store.count(), **result}


# Serve the built React frontend when deployed as a single service (e.g. Docker / Render).
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(FRONTEND_DIST.resolve())):
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
