"""Retrieval and extractive answering.

BM25 is the baseline on purpose: it is fast, has no training data, and is
genuinely competitive on legal text where the question often shares vocabulary
with the answer. A dense retriever can be added behind the same interface, and
the evaluation harness will say whether it earned its cost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from policyrag.chunk import Chunk

STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "for", "on", "and", "or", "is", "are",
    "be", "by", "with", "as", "at", "from", "that", "this", "it", "its", "may",
    "must", "shall", "which", "who", "what", "when", "where", "how", "does",
    "do", "did", "if", "any", "all", "under", "into", "than", "then", "there",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenise(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Index:
    """BM25 index over chunks, with the chunk metadata kept alongside."""

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("cannot index an empty corpus")
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenise(c.text) for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if k <= 0:
            raise ValueError("k must be positive")
        tokens = tokenise(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            Hit(chunk=self.chunks[i], score=float(scores[i]), rank=rank)
            for rank, i in enumerate(order, start=1)
        ]


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[str]
    hits: list[Hit]
    abstained: bool
    reason: str


def answer_question(
    index: Index, question: str, k: int = 5, min_score: float = 9.0, max_sentences: int = 3
) -> Answer:
    """Return the best-supported sentences, with section-level citations.

    This is an extractive baseline: it never writes a sentence that is not in the
    corpus, which makes hallucination structurally impossible and gives the
    evaluation something honest to measure.

    ``min_score`` is a BM25 cut-off calibrated on the golden set: the tenth
    percentile of answerable questions scores about 9.0. It is a crude
    abstention rule and the evaluation says so — the score distributions of
    answerable and out-of-scope questions overlap, which is the argument for a
    learned classifier rather than a threshold.
    """
    hits = index.search(question, k=k)
    if not hits or hits[0].score < min_score:
        return Answer(
            text="",
            citations=[],
            hits=hits,
            abstained=True,
            reason=f"best BM25 score {hits[0].score:.2f} below threshold {min_score}"
            if hits
            else "no tokens in query",
        )

    query_terms = set(tokenise(question))
    scored: list[tuple[float, str, Chunk]] = []
    for hit in hits:
        for sentence in re.split(r"(?<=[.;])\s+", hit.chunk.text):
            terms = set(tokenise(sentence))
            if not terms:
                continue
            overlap = len(query_terms & terms) / (len(query_terms) or 1)
            if overlap > 0:
                scored.append((overlap, sentence.strip(), hit.chunk))

    scored.sort(key=lambda row: row[0], reverse=True)
    if not scored:
        return Answer("", [], hits, True, "no sentence shared vocabulary with the question")

    chosen: list[tuple[float, str, Chunk]] = []
    seen: set[str] = set()
    for row in scored:
        key = row[2].citation
        if key in seen:
            continue
        seen.add(key)
        chosen.append(row)
        if len(chosen) >= max_sentences:
            break

    citations = [row[2].citation for row in chosen]
    text = " ".join(row[1] for row in chosen)
    return Answer(text=text, citations=citations, hits=hits, abstained=False, reason="")
