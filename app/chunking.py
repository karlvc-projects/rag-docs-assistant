"""Split Markdown into retrievable chunks that keep their heading context.

Chunks follow the document's structure (one section at a time) and only fall back to a
size-based split inside long sections, so a chunk rarely mixes two unrelated topics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    heading: str  # "Doc title > Section"
    text: str

    @property
    def embed_text(self) -> str:
        # Prefixing the heading lets "late feed" match a section titled "Late feed procedure"
        return f"{self.heading}\n{self.text}"


def _sections(markdown: str) -> list[tuple[list[str], str]]:
    path: list[str] = []
    out: list[tuple[list[str], str]] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            out.append((list(path), body))
        buf.clear()

    for line in markdown.splitlines():
        m = _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()
    return out


def _windows(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    windows, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            windows.append(current.strip())
            current = current[-overlap:] if overlap else ""
        current += " " + sentence
    if current.strip():
        windows.append(current.strip())
    return windows


def chunk_markdown(doc: str, markdown: str, max_chars: int = 800, overlap: int = 120) -> list[Chunk]:
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")
    chunks = []
    for path, body in _sections(markdown):
        heading = " > ".join(path) or doc
        for piece in _windows(body, max_chars, overlap):
            chunks.append(Chunk(f"{doc}#{len(chunks)}", doc, heading, piece))
    return chunks
