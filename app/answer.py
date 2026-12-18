"""Answer generators. Both only use the retrieved context and cite it as [1], [2], ..."""

from __future__ import annotations

import os
import re
from typing import Protocol

import httpx

from app.store import Hit

SYSTEM_PROMPT = (
    "You answer questions about internal documentation. Use ONLY the numbered context. "
    "Cite every claim with its source number like [1]. If the context does not contain the "
    "answer, say you don't know. Be brief."
)


class Answerer(Protocol):
    def answer(self, question: str, hits: list[Hit]) -> str: ...


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.chunk.heading})\n{h.chunk.text}" for i, h in enumerate(hits, 1))


class ExtractiveAnswerer:
    """Offline answerer: returns the sentences from the context that best match the question.

    No LLM, so it can't paraphrase, but it never says anything the docs don't.
    """

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def answer(self, question: str, hits: list[Hit]) -> str:
        q = set(re.findall(r"[a-z0-9]+", question.lower()))
        candidates = []
        for i, hit in enumerate(hits, 1):
            for sentence in re.split(r"(?<=[.!?])\s+", hit.chunk.text):
                overlap = len(q & set(re.findall(r"[a-z0-9]+", sentence.lower())))
                candidates.append((overlap, -i, sentence.strip(), i))
        best = sorted(candidates, reverse=True)[: self.max_sentences]
        return " ".join(f"{s} [{i}]" for _, _, s, i in best if s)


class OpenAIAnswerer:
    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None):
        self.model = model
        self.api_key = api_key or os.environ["OPENAI_API_KEY"]

    def answer(self, question: str, hits: list[Hit]) -> str:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Context:\n{format_context(hits)}\n\nQuestion: {question}"},
                ],
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
