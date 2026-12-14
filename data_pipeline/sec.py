"""SEC pipeline: query the latest filings and extract their key sections via sec-api."""

import logging
from typing import Any, Dict, Iterable, List, Tuple

logger = logging.getLogger(__name__)

# sec-api's ExtractorApi returns one section per call (it has no whole-document method).
# Each section gets a heading that etl.chunking recognises, so chunks keep their section label.
SECTIONS: Dict[str, List[Tuple[str, str]]] = {
    "10-K": [
        ("1", "Item 1. Business"),
        ("1A", "Item 1A. Risk Factors"),
        ("7", "Item 7. Management's Discussion and Analysis"),
        ("7A", "Item 7A. Quantitative and Qualitative Disclosures About Market Risk"),
        ("8", "Item 8. Financial Statements and Supplementary Data"),
    ],
    "10-Q": [
        ("part1item1", "Item 1. Financial Statements"),
        ("part1item2", "Item 2. Management's Discussion and Analysis"),
        ("part1item3", "Item 3. Quantitative and Qualitative Disclosures About Market Risk"),
        ("part2item1a", "Item 1A. Risk Factors"),
    ],
}


def _ensure_iterable(x: Any) -> Iterable:
    if x is None:
        return []
    if isinstance(x, (list, tuple, set)):
        return x
    return [x]


def _extract_sections(extractor: Any, url: str, form_type: str) -> str:
    """Concatenate the key sections of a filing; sections that fail are skipped."""
    parts: List[str] = []
    for item, heading in SECTIONS.get(form_type, SECTIONS["10-K"]):
        try:
            text = extractor.get_section(url, item, "text")
        except Exception as e:  # missing section, unsupported item, API error
            logger.warning("SEC section %s unavailable for %s: %s", item, url, e)
            continue
        if text and text.strip():
            parts.append(f"{heading}\n{text.strip()}")
    return "\n\n".join(parts)


def fetch_latest_filings_text(
    ticker: str,
    api_key: str,
    form_types: Iterable[str] = ("10-Q", "10-K"),
    limit: int = 2,
) -> List[Dict[str, Any]]:
    """Fetch the latest filings' key sections via sec-api.

    Returns a list of dicts: {text, ticker, filing_type, filed_at, accession_no, source_url, title}.
    """
    from sec_api import ExtractorApi, QueryApi  # type: ignore

    query_api = QueryApi(api_key=api_key)
    extractor = ExtractorApi(api_key=api_key)

    # Quote form types: unquoted, formType:10-K is tokenised and also matches 8-K filings.
    forms_query = " OR ".join([f'formType:"{ft}"' for ft in _ensure_iterable(form_types)])
    query = {
        "query": {"query_string": {"query": f"ticker:{ticker} AND ({forms_query})"}},
        "from": 0,
        "size": limit,
        "sort": [{"filedAt": {"order": "desc"}}],
    }
    res = query_api.get_filings(query)
    out: List[Dict[str, Any]] = []
    for filing in res.get("filings", []):
        url = filing.get("linkToFilingDetails") or filing.get("linkToFilingDocument")
        form_type = filing.get("formType")
        text = _extract_sections(extractor, url, form_type) if url else ""
        if not text:
            logger.warning("No extractable text for %s %s", ticker, form_type)
            continue
        out.append(
            {
                "text": text,
                "ticker": ticker.upper(),
                "filing_type": form_type,
                "filed_at": filing.get("filedAt"),
                "accession_no": filing.get("accessionNo"),
                "source_url": url,
                "title": filing.get("documentFormatFiles", [{}])[0].get("description") or form_type,
            }
        )
    return out
