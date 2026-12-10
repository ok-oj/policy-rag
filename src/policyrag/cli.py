"""Command line interface.

    policyrag ingest --raw data/raw
    policyrag ask "how quickly must a breach be reported?"
    policyrag eval --golden eval/golden.jsonl
"""

from __future__ import annotations

import argparse
import sys

from policyrag.chunk import chunk_corpus
from policyrag.corpus import load_corpus
from policyrag.evaluate import evaluate, format_report, load_golden
from policyrag.retrieve import Index, answer_question


def build_index(raw_dir: str) -> Index:
    sections = load_corpus(raw_dir)
    chunks = chunk_corpus(sections)
    return Index(chunks)


def _cmd_ingest(args: argparse.Namespace) -> int:
    index = build_index(args.raw)
    docs = sorted({c.doc for c in index.chunks})
    sections = len({(c.doc, c.section) for c in index.chunks})
    print(f"documents: {', '.join(docs)}")
    print(f"sections:  {sections}")
    print(f"chunks:    {len(index.chunks)}")
    lengths = [len(c.text) for c in index.chunks]
    print(f"chunk length: mean {sum(lengths) / len(lengths):.0f}, max {max(lengths)}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    index = build_index(args.raw)
    answer = answer_question(index, args.question, k=args.k)
    if answer.abstained:
        print(f"ABSTAINED: {answer.reason}")
        return 0
    print(answer.text)
    print()
    for citation in answer.citations:
        print(f"  → {citation}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    index = build_index(args.raw)
    items = load_golden(args.golden)
    metrics = evaluate(index, items, k=args.k)
    print(format_report(metrics))
    if args.show_failures:
        print("\nfailures:")
        for item in items:
            answer = answer_question(index, item.question, k=args.k)
            ranks = [(h.chunk.doc, h.chunk.section) for h in answer.hits]
            expected = (item.doc, item.section)
            if item.kind == "answerable" and expected not in ranks:
                print(f"  MISS {item.question}")
                print(f"       expected {expected[0]} s.{expected[1]}, got {ranks[:3]}")
            if item.kind != "answerable" and not answer.abstained:
                print(f"  NO-ABSTAIN {item.question} → {answer.citations[:1]}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="policyrag", description=__doc__)
    parser.add_argument("--raw", default="data/raw", help="directory of source PDFs")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="report corpus statistics")
    ingest.add_argument("--raw", default=argparse.SUPPRESS)
    ingest.set_defaults(func=_cmd_ingest)

    ask = sub.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=5)
    ask.add_argument("--raw", default=argparse.SUPPRESS)
    ask.set_defaults(func=_cmd_ask)

    ev = sub.add_parser("eval", help="score the system against the golden set")
    ev.add_argument("--golden", default="eval/golden.jsonl")
    ev.add_argument("-k", type=int, default=5)
    ev.add_argument("--show-failures", action="store_true")
    ev.add_argument("--raw", default=argparse.SUPPRESS)
    ev.set_defaults(func=_cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
