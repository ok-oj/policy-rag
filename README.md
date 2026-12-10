# policy-rag

Retrieval over South African financial regulation, with citations a reviewer can
check: POPIA (Act 4 of 2013) and the National Credit Act (Act 34 of 2005).

The premise is not "an AI that answers legal questions". It is that a retrieval
system is only worth using if you can say **which section** the answer came from,
and prove how often it is right. So the repository is built evaluation-first: the
golden set, the metrics and the failure cases came before the demo.

[![ci](https://github.com/ok-oj/policy-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ok-oj/policy-rag/actions/workflows/ci.yml)

## Baseline, measured (v0.1)

BM25 over section-aware chunks, extractive answers, no language model.

| metric | value | what it means |
| --- | --- | --- |
| questions | 20 | 15 answerable, 5 out of scope |
| hit@1 | **0.200** | the right section was ranked first one time in five |
| recall@5 | **0.667** | the right section was in the context two times in three |
| MRR | 0.369 | when it is found, usually not at the top |
| citation accuracy | 0.333 | a third of answers cite the section that actually contains the answer |
| abstains on out-of-scope | 0.600 | it refuses three of five unanswerable questions |
| false abstention | 0.067 | it refuses one answerable question in fifteen |

**This is a deliberately honest starting point, not a product.** A 67% recall@5
lexical baseline is roughly what the literature would predict, and publishing it
is the point: the next commit has to beat a number, not an impression.

### Why it fails, specifically

1. **Vocabulary mismatch.** The Act says "accessed or acquired by an unauthorised
   person"; a user asks "how quickly must a breach be reported". BM25 needs the
   words to overlap.
2. **Section granularity cuts both ways.** A section is the right citation unit,
   but a 2,600-character section around the answer dilutes the score.
3. **A threshold is not an abstention policy.** The best-hit BM25 scores of
   answerable questions run 4.3–19.4; out-of-scope questions run 6.7–12.4. The
   distributions overlap, so no single cut-off separates them. That overlap is the
   argument for a learned classifier, and it is measured, not asserted.

## What is inside

| module | job |
| --- | --- |
| `corpus.py` | PDF → sections, using sequential numbering rather than typography (POPIA prints headings on their own line; the NCA prints the body on the heading line and carries margin line numbers) |
| `chunk.py` | sentence-aware chunking with overlap, section metadata preserved |
| `retrieve.py` | BM25 index, extractive answers with citations, abstention rule |
| `evaluate.py` | hit@1, recall@k, MRR, citation accuracy, abstention rates |
| `cli.py` | `ingest`, `ask`, `eval` |

Corpus: **281 sections, 730 chunks** (POPIA 115 sections, NCA 166).

## Quick start

```bash
uv sync --extra dev
uv run policyrag ingest --raw data/raw
uv run policyrag ask "when must a security compromise be reported?"
uv run policyrag eval --golden eval/golden.jsonl --show-failures
```

```
when must a security compromise be reported?
→ POPIA s.22 — Notification of security compromises
```

## What I would build next, in order

1. **Hybrid retrieval** — BM25 plus a dense encoder (bge-small or similar), fused
   with reciprocal rank fusion. Target: recall@5 above 0.85.
2. **Reranking** — a cross-encoder over the top 50 candidates. This is where most
   of the hit@1 gain lives.
3. **Query rewriting** — map lay terms onto statutory language ("breach" →
   "compromise", "fired" → "dismissed") with a small model and cache the mapping.
4. **Learned abstention** — replace the BM25 threshold with a classifier over
   features (top score, margin between top two, query length, coverage). The
   overlap measured above is the motivating evidence.
5. **Generation with citation checking** — an LLM writes the answer, and the
   harness verifies every claim against the cited section; anything unsupported
   fails the build.

Each step runs against the same golden set, so the README number changes only
when the system earns it.

## Tests

14 tests: section splitting on both PDF layouts, chunk size and overlap,
stopword handling, retrieval ranking, citation formatting, abstention, metric
arithmetic, and rejection of empty inputs. `mypy --strict` and `ruff` run in CI.

## Data

The two Acts are public documents, committed under `data/raw/` so the corpus
rebuilds offline. Extraction is `pdfplumber`, no OCR.

## What this does not show

- **Not legal advice.** It retrieves and quotes; it does not interpret.
- **Two Acts only.** No regulations, no case law, no FSCA conduct standards.
- **The golden set is small** (20 questions) and was written by one person. A real
  evaluation needs inter-annotator agreement and a few hundred items.
- **Extractive answers are clumsy.** They read like patchwork because they are —
  that is the cost of making hallucination structurally impossible in v0.1.
