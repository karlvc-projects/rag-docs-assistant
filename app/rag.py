"""Ingest documents and answer questions from them, refusing when retrieval is weak."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.answer import Answerer
from app.chunking import chunk_markdown
from app.embeddings import Embedder
from app.store import Hit, VectorStore

NO_ANSWER = "I couldn't find this in the documentation."


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[dict]
    grounded: bool  # False when we refused because nothing relevant was retrieved


class RagService:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        answerer: Answerer,
        top_k: int = 4,
        min_score: float = 0.12,
    ):
        self.embedder, self.store, self.answerer = embedder, store, answerer
        self.top_k, self.min_score = top_k, min_score

    def ingest_text(self, doc: str, markdown: str) -> int:
        chunks = chunk_markdown(doc, markdown)
        if chunks:
            self.store.upsert(chunks, self.embedder.embed([c.embed_text for c in chunks]))
        return len(chunks)

    def ingest_folder(self, folder: str | Path) -> int:
        return sum(self.ingest_text(p.stem, p.read_text()) for p in sorted(Path(folder).glob("*.md")))

    def retrieve(self, question: str, k: int | None = None) -> list[Hit]:
        [vec] = self.embedder.embed([question])
        return self.store.search(vec, k or self.top_k)

    def ask(self, question: str, k: int | None = None) -> Answer:
        hits = self.retrieve(question, k)
        relevant = [h for h in hits if h.score >= self.min_score]
        if not relevant:
            return Answer(question, NO_ANSWER, [], grounded=False)
        sources = [
            {"ref": i, "doc": h.chunk.doc, "section": h.chunk.heading, "score": round(h.score, 3)}
            for i, h in enumerate(relevant, 1)
        ]
        return Answer(question, self.answerer.answer(question, relevant), sources, grounded=True)
