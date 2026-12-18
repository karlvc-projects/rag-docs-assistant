"""Vector stores: in-memory (tests/demo) and Postgres + pgvector (deployment)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from app.chunking import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, higher is closer


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    def search(self, vector: list[float], k: int) -> list[Hit]: ...

    def count(self) -> int: ...


class InMemoryStore:
    """Vectors are pre-normalised, so the dot product is the cosine similarity."""

    def __init__(self):
        self._rows: dict[str, tuple[Chunk, list[float]]] = {}

    def upsert(self, chunks, vectors):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        for chunk, vec in zip(chunks, vectors, strict=True):
            self._rows[chunk.id] = (chunk, vec)

    def search(self, vector, k):
        scored = [
            Hit(chunk, sum(a * b for a, b in zip(vector, vec, strict=True)))
            for chunk, vec in self._rows.values()
        ]
        return sorted(scored, key=lambda h: h.score, reverse=True)[:k]

    def count(self):
        return len(self._rows)


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.7f}" for v in vec) + "]"


class PgVectorStore:
    """Postgres + pgvector. Cosine distance (<=>) with an HNSW index."""

    def __init__(self, dsn: str, dim: int, table: str = "rag_chunks"):
        import psycopg  # imported lazily so tests and demos don't need Postgres

        if not table.isidentifier():
            raise ValueError("table must be a plain identifier")
        self.table, self.dim = table, dim
        self.conn = psycopg.connect(dsn, autocommit=True)
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""CREATE TABLE IF NOT EXISTS {table} (
                        id TEXT PRIMARY KEY,
                        doc TEXT NOT NULL,
                        heading TEXT NOT NULL,
                        text TEXT NOT NULL,
                        embedding vector({dim}) NOT NULL
                    )"""
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} USING hnsw (embedding vector_cosine_ops)"
            )

    def upsert(self, chunks, vectors):
        with self.conn.cursor() as cur:
            cur.executemany(
                f"""INSERT INTO {self.table} (id, doc, heading, text, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    ON CONFLICT (id) DO UPDATE SET doc = EXCLUDED.doc, heading = EXCLUDED.heading,
                        text = EXCLUDED.text, embedding = EXCLUDED.embedding""",
                [
                    (c.id, c.doc, c.heading, c.text, _vector_literal(v))
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )

    def search(self, vector, k):
        with self.conn.cursor() as cur:
            cur.execute(
                f"""SELECT id, doc, heading, text, 1 - (embedding <=> %s::vector) AS score
                    FROM {self.table} ORDER BY embedding <=> %s::vector LIMIT %s""",
                (_vector_literal(vector), _vector_literal(vector), k),
            )
            return [Hit(Chunk(r[0], r[1], r[2], r[3]), float(r[4])) for r in cur.fetchall()]

    def count(self):
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self.table}")
            return cur.fetchone()[0]
