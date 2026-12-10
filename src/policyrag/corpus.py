"""Corpus construction: PDFs become sections with stable identifiers.

The unit of retrieval is a *section* of an Act, not a fixed-size window, because
the citation a lawyer cares about is "POPIA s.22", not "chunk 143". Splitting on
section headings also means an answer can be checked in seconds, which is the
whole premise of the project.

The PDFs disagree about layout: POPIA prints a heading on its own line
("22 Notification of security compromises"), while the NCA prints the body on the
heading line ("80. (1) A credit agreement is reckless if...") and carries margin
line numbers that look like headings. So the splitter works in two passes: find
where the contents page ends (the numbering restarts at 1), then walk the body
expecting 1, 2, 3... in order. Sequential numbering is a far stronger signal than
typography.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

LINE_RE = re.compile(r"^\s*(\d{1,3})\s*\.?\s+(.*)$")
PART_RE = re.compile(r"^\s*(?:CHAPTER|Chapter|PART|Part)\s+([0-9IVXLC]+)\b(.*)$")
PAGE_NOISE = re.compile(r"^\s*(?:Page\s+\d+|\d{1,3})\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Section:
    doc: str
    number: int
    title: str
    chapter: str
    text: str

    @property
    def ref(self) -> str:
        return f"{self.doc} s.{self.number}"

    @property
    def citation(self) -> str:
        if self.title:
            return f"{self.doc} s.{self.number} — {self.title}"
        return f"{self.doc} s.{self.number}"


def read_pdf(path: str | Path) -> str:
    """Extract text page by page, dropping bare page numbers."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with pdfplumber.open(path) as pdf:
        text = "\n".join((p.extract_text() or "") for p in pdf.pages)
    return PAGE_NOISE.sub("", text)


def _offsets(lines: list[str]) -> list[int]:
    out: list[int] = []
    acc = 0
    for line in lines:
        out.append(acc)
        acc += len(line)
    return out


def _find_body_start(lines: list[str]) -> int:
    """The contents page runs 1..N; the body restarts at 1. That restart is the seam."""
    highest = 0
    for i, line in enumerate(lines):
        match = LINE_RE.match(line)
        if not match:
            continue
        number = int(match.group(1))
        if number <= highest and highest >= 15:
            return i
        highest = max(highest, number)
    return 0


def _title_for(lines: list[str], index: int, body_start: int, rest: str) -> str:
    if rest and rest[0].isupper() and not rest.startswith("(") and len(rest) <= 90:
        return rest.rstrip(".")
    # the NCA prints the part heading on the line above the numbered body
    for back in range(index - 1, max(body_start, index - 4) - 1, -1):
        candidate = lines[back].strip()
        if (candidate and candidate[0].isupper() and len(candidate) < 60
                and not candidate.endswith(".")):
            return candidate.rstrip(".")
    return ""


def split_sections(text: str, doc: str) -> list[Section]:
    lines = text.splitlines(keepends=True)
    offsets = _offsets(lines)
    body_start = _find_body_start(lines)

    starts: list[tuple[int, int, str]] = []
    expected: int | None = None
    for i in range(body_start, len(lines)):
        match = LINE_RE.match(lines[i])
        if not match:
            continue
        number = int(match.group(1))
        if expected is None:
            expected = number
        if number != expected:
            continue
        rest = match.group(2).strip()
        starts.append((offsets[i], number, _title_for(lines, i, body_start, rest)))
        expected += 1

    if not starts:
        raise ValueError(f"no sequential sections found in {doc}")

    parts = [
        (m.start(), f"{m.group(1).title()} {m.group(2).strip()}".strip())
        for m in PART_RE.finditer(text)
    ]

    def part_at(position: int) -> str:
        current = ""
        for start, name in parts:
            if start <= position:
                current = name
            else:
                break
        return current

    sections: list[Section] = []
    for i, (start, number, title) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        body = re.sub(r"\s+", " ", text[start:end]).strip()
        if len(body) < 40:
            continue
        sections.append(
            Section(doc=doc, number=number, title=title, chapter=part_at(start), text=body)
        )
    return sections


def load_corpus(raw_dir: str | Path) -> list[Section]:
    """Read every PDF in a directory. Filename stem becomes the document id."""
    raw = Path(raw_dir)
    out: list[Section] = []
    for pdf_path in sorted(raw.glob("*.pdf")):
        out.extend(split_sections(read_pdf(pdf_path), pdf_path.stem.upper()))
    if not out:
        raise ValueError(f"no PDFs found in {raw}")
    return out
