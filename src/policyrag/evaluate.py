"""Evaluation harness.

Three questions, measured separately, because they fail independently:

1. **Retrieval** — did the right section make it into the context at all?
2. **Attribution** — is the citation the section that actually contains the answer?
3. **Abstention** — does it refuse questions the corpus cannot answer, rather than
   answering from the nearest paragraph?

An extractive system cannot hallucinate a sentence, so "faithfulness" is trivially
1.0 here; the honest metrics are the three above, and they are the ones a reviewer
would ask about.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from policyrag.retrieve import Answer, Index, answer_question


@dataclass(frozen=True)
class GoldenItem:
    question: str
    doc: str
    section: int | None
    kind: str  # "answerable" or "out_of_scope"
    note: str = ""


@dataclass(frozen=True)
class ItemResult:
    item: GoldenItem
    answer: Answer
    correct_at_1: bool
    correct_at_k: bool
    reciprocal_rank: float


def load_golden(path: str | Path) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = json.loads(line)
        items.append(
            GoldenItem(
                question=row["question"],
                doc=row.get("doc", ""),
                section=row.get("section"),
                kind=row.get("kind", "answerable"),
                note=row.get("note", ""),
            )
        )
    if not items:
        raise ValueError(f"no golden items in {path}")
    return items


def _is_correct(item: GoldenItem, answer: Answer) -> tuple[bool, bool, float]:
    if item.kind != "answerable" or item.section is None:
        return False, False, 0.0
    expected = (item.doc, item.section)
    ranks = [(h.chunk.doc, h.chunk.section) for h in answer.hits]
    at_1 = bool(ranks) and ranks[0] == expected
    at_k = expected in ranks
    rr = 1.0 / (ranks.index(expected) + 1) if at_k else 0.0
    return at_1, at_k, rr


def evaluate(index: Index, items: list[GoldenItem], k: int = 5) -> dict[str, float]:
    results: list[ItemResult] = []
    for item in items:
        answer = answer_question(index, item.question, k=k)
        at_1, at_k, rr = _is_correct(item, answer)
        results.append(ItemResult(item, answer, at_1, at_k, rr))

    answerable = [r for r in results if r.item.kind == "answerable"]
    out_of_scope = [r for r in results if r.item.kind != "answerable"]

    citation_correct = 0
    for r in answerable:
        if r.answer.citations and r.answer.citations[0].startswith(
            f"{r.item.doc} s.{r.item.section} "
        ):
            citation_correct += 1

    return {
        "items": float(len(results)),
        "answerable": float(len(answerable)),
        "hit_at_1": sum(r.correct_at_1 for r in answerable) / max(len(answerable), 1),
        "recall_at_k": sum(r.correct_at_k for r in answerable) / max(len(answerable), 1),
        "mrr": sum(r.reciprocal_rank for r in answerable) / max(len(answerable), 1),
        "citation_accuracy": citation_correct / max(len(answerable), 1),
        "abstention_rate": sum(r.answer.abstained for r in out_of_scope)
        / max(len(out_of_scope), 1),
        "false_abstention_rate": sum(r.answer.abstained for r in answerable)
        / max(len(answerable), 1),
    }


def format_report(metrics: dict[str, float]) -> str:
    order = [
        ("items", "questions"),
        ("answerable", "answerable"),
        ("hit_at_1", "hit@1 (right section ranked first)"),
        ("recall_at_k", "recall@k (right section in context)"),
        ("mrr", "MRR"),
        ("citation_accuracy", "citation points at the answering section"),
        ("abstention_rate", "abstains on out-of-scope questions"),
        ("false_abstention_rate", "abstains on answerable questions"),
    ]
    lines = []
    for key, label in order:
        value = metrics.get(key, 0.0)
        shown = f"{value:.3f}" if key not in ("items", "answerable") else f"{value:.0f}"
        lines.append(f"  {label:<48} {shown}")
    return "\n".join(lines)
