"""FastAPI service.

uvicorn app.api:app --reload          # offline defaults, sample docs loaded at startup
EMBEDDER=openai ANSWERER=openai VECTOR_STORE=pgvector DATABASE_URL=... uvicorn app.api:app
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.answer import ExtractiveAnswerer, OpenAIAnswerer
from app.embeddings import HashEmbedder, OpenAIEmbedder
from app.rag import RagService
from app.store import InMemoryStore, PgVectorStore

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "docs" / "sample"


def build_service() -> RagService:
    embedder = OpenAIEmbedder() if os.getenv("EMBEDDER") == "openai" else HashEmbedder()
    answerer = OpenAIAnswerer() if os.getenv("ANSWERER") == "openai" else ExtractiveAnswerer()
    if os.getenv("VECTOR_STORE") == "pgvector":
        store = PgVectorStore(os.environ["DATABASE_URL"], dim=embedder.dim)
    else:
        store = InMemoryStore()
    return RagService(embedder, store, answerer, min_score=float(os.getenv("MIN_SCORE", "0.12")))


class IngestRequest(BaseModel):
    doc: str = Field(min_length=1, max_length=200)
    markdown: str = Field(min_length=1, max_length=500_000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = build_service()
    if os.getenv("LOAD_SAMPLE_DOCS", "1") == "1" and app.state.rag.store.count() == 0:
        app.state.rag.ingest_folder(SAMPLE_DOCS)
    yield


app = FastAPI(title="RAG docs assistant", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": app.state.rag.store.count()}


@app.post("/ingest")
def ingest(req: IngestRequest):
    n = app.state.rag.ingest_text(req.doc, req.markdown)
    if n == 0:
        raise HTTPException(422, "document has no text to index")
    return {"doc": req.doc, "chunks": n}


@app.post("/ask")
def ask(req: AskRequest):
    result = app.state.rag.ask(req.question, req.top_k)
    return {"answer": result.answer, "grounded": result.grounded, "sources": result.sources}
