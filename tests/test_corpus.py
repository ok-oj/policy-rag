from __future__ import annotations

from policyrag.chunk import chunk_section
from policyrag.corpus import Section, split_sections

POPIA_LIKE = """CHAPTER 3
2 Purpose of Act
The purpose of this Act is to give effect to the constitutional right to privacy.
3 Application and interpretation of Act
This Act applies to the processing of personal information entered in a record.
4 Lawful processing of personal information
Personal information may only be processed lawfully and in a reasonable manner.
"""

NCA_LIKE = """80. (1) A credit agreement is reckless if, at the time that the agreement was made,
the credit provider failed to conduct an assessment.
81. (1) A credit provider must not enter into a reckless credit agreement.
"""


def test_popia_style_headings_split() -> None:
    sections = split_sections(POPIA_LIKE, "POPIA")
    numbers = [s.number for s in sections]
    assert numbers == [2, 3, 4]
    assert sections[0].title == "Purpose of Act"
    assert "constitutional right to privacy" in sections[0].text


def test_nca_style_headings_split_with_part_title() -> None:
    sections = split_sections("Reckless credit\n" + NCA_LIKE, "NCA")
    assert [s.number for s in sections] == [80, 81]
    assert "reckless" in sections[0].text.lower()


def test_section_citation_format() -> None:
    section = Section("POPIA", 22, "Notification of security compromises", "Chapter 3", "body")
    assert section.citation == "POPIA s.22 — Notification of security compromises"
    assert section.ref == "POPIA s.22"


def test_long_sections_are_chunked_with_overlap() -> None:
    body = " ".join(f"Sentence number {i} about personal information." for i in range(60))
    section = Section("POPIA", 19, "Security safeguards", "Chapter 3", body)
    chunks = chunk_section(section, max_chars=300, overlap=60)
    assert len(chunks) > 3
    assert all(len(c.text) <= 420 for c in chunks)
    assert all(c.section == 19 and c.doc == "POPIA" for c in chunks)


def test_short_section_is_one_chunk() -> None:
    section = Section("POPIA", 5, "Rights", "Chapter 2", "A short section body.")
    chunks = chunk_section(section)
    assert len(chunks) == 1
    assert chunks[0].citation == "POPIA s.5 — Rights"


def test_invalid_overlap_rejected() -> None:
    import pytest

    section = Section("POPIA", 5, "Rights", "Chapter 2", "text")
    with pytest.raises(ValueError):
        chunk_section(section, max_chars=100, overlap=100)
