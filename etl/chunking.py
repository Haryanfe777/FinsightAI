"""Section-aware chunking utilities for SEC filings (10-K/10-Q).

Covers common headings across 10-K (Item 7 MD&A) and 10-Q (Item 2 MD&A),
handles straight and curly apostrophes, and includes several additional items.
"""

import re
from typing import Any, Dict, List

SEC_SECTION_PATTERNS = [
    # Risk Factors (10-K Item 1A, 10-Q Item 1A)
    (re.compile(r"\bItem\s+1A[\.\:]*\s+Risk\s+Factors\b", re.IGNORECASE), "Risk Factors"),
    # MD&A (10-K Item 7; 10-Q Item 2). Handle straight/curly apostrophes
    (
        re.compile(
            r"\bItem\s+7[\.\:]*\s+Management[’']s\s+Discussion\s+and\s+Analysis\b", re.IGNORECASE
        ),
        "MD&A",
    ),
    (
        re.compile(
            r"\bItem\s+2[\.\:]*\s+Management[’']s\s+Discussion\s+and\s+Analysis\b", re.IGNORECASE
        ),
        "MD&A",
    ),
    # Market Risk (10-K Item 7A; 10-Q Item 3)
    (
        re.compile(
            r"\bItem\s+7A[\.\:]*\s+Quantitative\s+and\s+Qualitative\s+Disclosures\s+About\s+Market\s+Risk\b",
            re.IGNORECASE,
        ),
        "Market Risk",
    ),
    (
        re.compile(
            r"\bItem\s+3[\.\:]*\s+Quantitative\s+and\s+Qualitative\s+Disclosures\s+About\s+Market\s+Risk\b",
            re.IGNORECASE,
        ),
        "Market Risk",
    ),
    # Controls and Procedures (10-Q Item 4)
    (
        re.compile(r"\bItem\s+4[\.\:]*\s+Controls\s+and\s+Procedures\b", re.IGNORECASE),
        "Controls and Procedures",
    ),
    # Business
    (re.compile(r"\bItem\s+1[\.\:]*\s+Business\b", re.IGNORECASE), "Business"),
]


def _split_sections(text: str) -> List[Dict[str, Any]]:
    """Split SEC filing text into coarse sections using common headings."""
    positions = []
    for regex, name in SEC_SECTION_PATTERNS:
        for m in regex.finditer(text):
            positions.append((m.start(), name))
    positions.sort(key=lambda x: x[0])

    if not positions:
        return [{"title": "Full Document", "content": text}]

    sections: List[Dict[str, Any]] = []
    for i, (start, name) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        sections.append({"title": name, "content": text[start:end]})
    return sections


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> List[str]:
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(end - overlap, 0)
    return chunks


def chunk_sec_filing(
    text: str,
    metadata: Dict[str, Any],
    chunk_size: int = 1200,
    overlap: int = 150,
) -> List[Dict[str, Any]]:
    """Return chunked sections with metadata for vectorization."""
    doc_sections = _split_sections(text)
    out: List[Dict[str, Any]] = []
    for section in doc_sections:
        parts = chunk_text(section["content"], chunk_size=chunk_size, overlap=overlap)
        for i, part in enumerate(parts):
            md = {**metadata, "section": section["title"], "chunk_id": i}
            out.append({"text": part, "metadata": md})
    return out
