"""Chunking.

Long sections are split on sentence boundaries with overlap, but the section
metadata travels with every chunk, so a retrieved chunk can always be cited back
to the section it came from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from policyrag.corpus import Section

SENTENCE_SPLIT = re.compile(r"(?<=[.;:])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    section: int
    title: str
    chapter: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.doc} s.{self.section} — {self.title}"


def chunk_section(section: Section, max_chars: int = 900, overlap: int = 120) -> list[Chunk]:
    """Split a section into overlapping chunks, never mid-sentence."""
    if max_chars <= overlap:
        raise ValueError("max_chars must exceed overlap")

    sentences = [s.strip() for s in SENTENCE_SPLIT.split(section.text) if s.strip()]
    chunks: list[Chunk] = []
    current: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal current, size
        if not current:
            return
        body = " ".join(current).strip()
        chunks.append(
            Chunk(
                id=f"{section.doc}-s{section.number}-c{len(chunks)}",
                doc=section.doc,
                section=section.number,
                title=section.title,
                chapter=section.chapter,
                text=body,
            )
        )
        # carry the tail forward so a claim split across the boundary survives
        tail: list[str] = []
        tail_size = 0
        for sentence in reversed(current):
            if tail_size + len(sentence) > overlap:
                break
            tail.insert(0, sentence)
            tail_size += len(sentence) + 1
        current = tail
        size = tail_size

    for sentence in sentences:
        if size + len(sentence) > max_chars and current:
            flush()
        current.append(sentence)
        size += len(sentence) + 1

    if current and (not chunks or " ".join(current).strip() != chunks[-1].text):
        body = " ".join(current).strip()
        if body:
            chunks.append(
                Chunk(
                    id=f"{section.doc}-s{section.number}-c{len(chunks)}",
                    doc=section.doc,
                    section=section.number,
                    title=section.title,
                    chapter=section.chapter,
                    text=body,
                )
            )
    return chunks


def chunk_corpus(sections: list[Section], max_chars: int = 900, overlap: int = 120) -> list[Chunk]:
    out: list[Chunk] = []
    for section in sections:
        out.extend(chunk_section(section, max_chars=max_chars, overlap=overlap))
    return out
