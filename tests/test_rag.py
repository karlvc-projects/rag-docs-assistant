from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from app.answer import ExtractiveAnswerer
from app.api import SAMPLE_DOCS, app
from app.chunking import chunk_markdown
from app.embeddings import HashEmbedder
from app.rag import NO_ANSWER, RagService
from app.store import InMemoryStore, _vector_literal
from eval.run_eval import QUESTIONS, evaluate


@pytest.fixture(scope="module")
def service():
    svc = RagService(HashEmbedder(), InMemoryStore(), ExtractiveAnswerer())
    svc.ingest_folder(SAMPLE_DOCS)
    return svc


def test_chunks_keep_heading_path():
    md = "# Guide\n\n## Setup\nInstall it.\n\n## Usage\n### CLI\nRun it."
    chunks = chunk_markdown("guide", md)
    assert [c.heading for c in chunks] == ["Guide > Setup", "Guide > Usage > CLI"]
    assert chunks[0].embed_text.startswith("Guide > Setup\n")


def test_long_sections_are_windowed_with_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_markdown("d", f"# T\n{text}", max_chars=300, overlap=50)
    assert len(chunks) > 1 and all(len(c.text) <= 360 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_embeddings_are_deterministic_and_normalised():
    a, b = HashEmbedder(64).embed(["late feed procedure", "late feed procedure"])
    assert a == b and abs(sum(x * x for x in a) - 1) < 1e-9


def test_grounded_answer_cites_its_source(service):
    result = service.ask("How long are raw landing files kept?")
    assert result.grounded
    assert "30 days" in result.answer and "[1]" in result.answer
    assert result.sources[0]["section"] == "Data retention policy > Raw landing data"


@pytest.mark.parametrize("question", ["What is the weather in Paris tomorrow?", "recipe for pancakes"])
def test_refuses_when_docs_dont_cover_it(service, question):
    result = service.ask(question)
    assert not result.grounded and result.answer == NO_ANSWER and result.sources == []


def test_retrieval_quality_does_not_regress(service):
    result = evaluate(service, yaml.safe_load(Path(QUESTIONS).read_text()))
    assert result["hit@3"] >= 0.9 and result["mrr"] >= 0.8, result


def test_api_end_to_end():
    with TestClient(app) as client:
        assert client.get("/health").json()["chunks"] > 10
        r = client.post("/ask", json={"question": "Who approves unmasked personal data access?"})
        body = r.json()
        assert r.status_code == 200 and body["grounded"]
        assert "privacy team" in body["answer"]

        r = client.post(
            "/ingest",
            json={"doc": "faq", "markdown": "# FAQ\n## Wifi\nThe guest wifi password rotates monthly."},
        )
        assert r.json() == {"doc": "faq", "chunks": 1}
        assert (
            client.post("/ask", json={"question": "guest wifi password"}).json()["sources"][0]["doc"] == "faq"
        )

        assert client.post("/ask", json={"question": "x"}).status_code == 422


def test_pgvector_literal_format():
    assert _vector_literal([0.5, -0.25]) == "[0.5000000,-0.2500000]"
