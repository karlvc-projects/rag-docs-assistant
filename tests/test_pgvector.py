"""Runs against a real Postgres + pgvector when DATABASE_URL is set (CI starts one)."""

import os
import uuid

import pytest

pytest.importorskip("psycopg")
DSN = os.environ.get("DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="DATABASE_URL not set")

from app.chunking import chunk_markdown  # noqa: E402
from app.embeddings import HashEmbedder  # noqa: E402
from app.store import PgVectorStore  # noqa: E402


def test_upsert_and_search_roundtrip():
    emb = HashEmbedder(256)
    store = PgVectorStore(DSN, dim=256, table=f"t_{uuid.uuid4().hex[:8]}")
    md = "# D\n## Retention\nRaw files are kept 30 days.\n## Budgets\nAlerts at 50%."
    chunks = chunk_markdown("doc", md)
    store.upsert(chunks, emb.embed([c.embed_text for c in chunks]))
    store.upsert(chunks, emb.embed([c.embed_text for c in chunks]))  # idempotent
    assert store.count() == 2

    [query] = emb.embed(["how long are raw files kept"])
    hits = store.search(query, 2)
    assert hits[0].chunk.heading == "D > Retention"
    assert hits[0].score > hits[1].score
