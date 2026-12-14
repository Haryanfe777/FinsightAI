"""HTML preprocessing helpers for SEC filings: clean text and normalize headers."""

import logging
import re

from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


def clean_html_to_text(html: str) -> str:
    """Convert HTML/SEC filing to clean text."""
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator="\n")
    text = re.sub(r"\n+", "\n", text)
    text = re.sub(r"\s+", " ", text)
    cleaned = text.strip()
    logger.debug(f"Cleaned text length: {len(cleaned)}")
    return cleaned


def normalize_text_sections(text: str) -> str:
    """Mark SEC items with section headers for consistent chunking."""
    text = re.sub(r"Item\s+(\d+[A-Z]?)\.", r"## Item \1", text, flags=re.IGNORECASE)
    return text
