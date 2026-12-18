"""Retrieval evaluation: does the right section come back, and how high?

    python -m eval.run_eval            # offline HashEmbedder
    EMBEDDER=openai python -m eval.run_eval

Reports hit@1, hit@3 and MRR (mean reciprocal rank) over eval/questions.yaml.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from app.api import SAMPLE_DOCS, build_service

QUESTIONS = Path(__file__).with_name("questions.yaml")


def evaluate(service, questions: list[dict], k: int = 5) -> dict:
    ranks = []
    rows = []
    for item in questions:
        hits = service.retrieve(item["q"], k)
        headings = [h.chunk.heading for h in hits]
        rank = headings.index(item["expect"]) + 1 if item["expect"] in headings else None
        ranks.append(rank)
        rows.append((rank, item["q"], headings[0] if headings else "-"))
    n = len(questions)
    return {
        "n": n,
        "hit@1": sum(1 for r in ranks if r == 1) / n,
        "hit@3": sum(1 for r in ranks if r and r <= 3) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "rows": rows,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--min-hit3", type=float, default=0.0, help="fail if hit@3 is below this")
    args = p.parse_args(argv)

    service = build_service()
    service.ingest_folder(SAMPLE_DOCS)
    result = evaluate(service, yaml.safe_load(QUESTIONS.read_text()))

    for rank, question, top in result["rows"]:
        mark = "ok " if rank == 1 else (f"#{rank} " if rank else "MISS")
        print(f"{mark:4} {question}  ->  {top}")
    hit1, hit3, mrr, n = result["hit@1"], result["hit@3"], result["mrr"], result["n"]
    print(f"\nhit@1 {hit1:.0%}   hit@3 {hit3:.0%}   MRR {mrr:.2f}   (n={n})")
    return 0 if result["hit@3"] >= args.min_hit3 else 1


if __name__ == "__main__":
    sys.exit(main())
