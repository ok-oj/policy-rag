from __future__ import annotations

import pytest

from policyrag.chunk import Chunk
from policyrag.evaluate import evaluate, load_golden
from policyrag.retrieve import Index, answer_question, tokenise


def _chunk(cid: str, section: int, text: str, doc: str = "POPIA") -> Chunk:
    return Chunk(id=cid, doc=doc, section=section, title=f"Title {section}",
                 chapter="Chapter 1", text=text)


CORPUS = [
    _chunk("a", 19, "A responsible party must secure the integrity and confidentiality of "
                    "personal information through appropriate safeguards."),
    _chunk("b", 22, "Where there are reasonable grounds to believe that personal information "
                    "has been accessed or acquired by an unauthorised person, the responsible "
                    "party must notify the Regulator and the data subject as soon as reasonably "
                    "possible after the discovery of the compromise."),
    _chunk("c", 5, "A data subject has the right to request confirmation of whether a responsible "
                    "party holds personal information about them."),
]


def test_stopwords_are_dropped() -> None:
    tokens = tokenise("What is the personal information of the data subject?")
    assert "the" not in tokens and "what" not in tokens
    assert "personal" in tokens and "information" in tokens


def test_retrieval_finds_the_right_section() -> None:
    index = Index(CORPUS)
    hits = index.search("notify the regulator of a security compromise", k=3)
    assert hits[0].chunk.section == 22


def test_answer_cites_the_section() -> None:
    index = Index(CORPUS)
    answer = answer_question(index, "who must be notified of a security compromise?", min_score=0.0)
    assert not answer.abstained
    assert answer.citations[0].startswith("POPIA s.22")


def test_answer_abstains_below_threshold() -> None:
    index = Index(CORPUS)
    answer = answer_question(index, "what is the capital adequacy ratio for banks?", min_score=99.0)
    assert answer.abstained
    assert answer.text == ""


def test_empty_query_abstains() -> None:
    index = Index(CORPUS)
    answer = answer_question(index, "the of and", min_score=0.0)
    assert answer.abstained


def test_index_rejects_empty_corpus() -> None:
    with pytest.raises(ValueError):
        Index([])


def test_evaluation_metrics(tmp_path: object) -> None:
    golden = str(tmp_path) + "/g.jsonl"  # type: ignore[operator]
    with open(golden, "w", encoding="utf-8") as handle:
        handle.write('{"question": "who must be notified of a compromise?", "doc": "POPIA", '
                     '"section": 22, "kind": "answerable"}\n')
        handle.write('{"question": "what is the capital adequacy ratio?", "doc": "", '
                     '"section": null, "kind": "out_of_scope"}\n')

    index = Index(CORPUS)
    items = load_golden(golden)
    metrics = evaluate(index, items, k=3)
    assert metrics["hit_at_1"] == 1.0
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 1.0
    assert items[1].kind == "out_of_scope"


def test_golden_file_rejects_empty(tmp_path: object) -> None:
    path = str(tmp_path) + "/empty.jsonl"  # type: ignore[operator]
    open(path, "w", encoding="utf-8").close()
    with pytest.raises(ValueError):
        load_golden(path)
