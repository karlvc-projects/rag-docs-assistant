"""Embedders. `HashEmbedder` runs offline (tests, CI, demos); `OpenAIEmbedder` is for real use."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol

import httpx

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be by can do does for from how i in is it of on or that the this to "
    "what when where which who why with you your we our".split()
)


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


class HashEmbedder:
    """Deterministic hashed bag-of-words + bigrams. No model, no network.

    Good enough to exercise the whole pipeline and the retrieval eval; swap in a real
    embedding model for production quality.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        tokens = [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]
        return tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for feat in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
                vec[h % self.dim] += -1.0 if (h >> 63) & 1 else 1.0
            out.append(_normalise(vec))
        return out


class OpenAIEmbedder:
    """OpenAI embeddings over plain HTTPS (no SDK needed)."""

    def __init__(self, model: str = "text-embedding-3-small", dim: int = 1536, api_key: str | None = None):
        self.model, self.dim = model, dim
        self.api_key = api_key or os.environ["OPENAI_API_KEY"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts, "dimensions": self.dim},
            timeout=60,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]
