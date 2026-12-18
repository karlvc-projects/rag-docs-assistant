# RAG docs assistant

Ask questions over your internal docs and get answers **with citations**, or an honest
*"I couldn't find this"* when the docs don't cover it. Comes with a retrieval eval, so a
change that makes answers worse fails CI.

> Portfolio demo by Vishul Chauhan. The knowledge base in `docs/sample/` is made up
> (a fictional data team's runbooks and policies).

```mermaid
flowchart LR
    D[Markdown docs] --> C[Chunk by heading<br/>keeps section path]
    C --> E[Embed]
    E --> V[(pgvector<br/>HNSW · cosine)]
    Q[Question] --> E2[Embed] --> V
    V --> G{Score ≥ threshold?}
    G -- no --> N["I couldn't find this"]
    G -- yes --> A[Answer from context only<br/>with numbered citations]
```

## Example

```http
POST /ask  {"question": "How long are raw landing files kept?"}
```
```json
{
  "answer": "Raw files in the landing bucket are kept for 30 days, then deleted by a lifecycle rule. [1]",
  "grounded": true,
  "sources": [{"ref": 1, "doc": "data-retention-policy", "section": "Data retention policy > Raw landing data", "score": 0.407}]
}
```

Unrelated questions ("recipe for pancakes") return `grounded: false` and no sources,
so nothing is made up.

## Retrieval eval

```text
$ python -m eval.run_eval
hit@1 94%   hit@3 100%   MRR 0.96   (n=16)
```

16 labelled questions, each naming the section that answers it. CI fails if hit@3 drops
below 90%.

## Run

```bash
pip install -e ".[dev]"
uvicorn app.api:app --reload        # offline mode: sample docs loaded, no API keys needed
pytest -q

docker compose up                   # API + Postgres/pgvector
```

| Setting | Offline default | Production |
|---|---|---|
| `EMBEDDER` | hashed bag-of-words | `openai` (text-embedding-3-small) |
| `ANSWERER` | extractive (quotes the docs) | `openai` (cites `[n]`, temperature 0) |
| `VECTOR_STORE` | in-memory | `pgvector` + `DATABASE_URL` |
| `MIN_SCORE` | `0.12` | tune per embedder with the eval |

## Design choices

- **Chunks follow headings**, and each chunk is embedded with its section path, so
  "late feed" finds *On-call runbook > Late feed procedure*.
- **A refusal threshold** comes before generation: weak retrieval never reaches the LLM.
- **Pluggable parts** (embedder, store, answerer) behind small protocols, so it runs offline
  in tests and swaps to OpenAI + pgvector without code changes.

**Stack:** Python · FastAPI · Postgres + pgvector · OpenAI API · pytest · Docker · GitHub Actions
