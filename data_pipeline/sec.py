"""SEC pipeline: query latest filings and extract full text or Risk Factors."""

from typing import Any, Dict, Iterable, List


def _ensure_iterable(x: Any) -> Iterable:
    if x is None:
        return []
    if isinstance(x, (list, tuple, set)):
        return x
    return [x]


def fetch_latest_filings_text(
    ticker: str,
    api_key: str,
    form_types: Iterable[str] = ("10-Q", "10-K"),
    limit: int = 2,
) -> List[Dict[str, Any]]:
    """Fetch latest SEC filings text via sec-api:

    Returns: list of dicts:
      {text, ticker, filing_type, filed_at, accession_no, source_url, title}
    """
    from sec_api import ExtractorApi, QueryApi  # type: ignore

    query_api = QueryApi(api_key=api_key)
    extractor = ExtractorApi(api_key=api_key)

    forms_query = " OR ".join([f"formType:{ft}" for ft in _ensure_iterable(form_types)])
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
        # Extract full document text (fallback: Risk Factors only if available)
        text = None
        try:
            text = extractor.get_document_text(url)
        except Exception:
            try:
                text = extractor.get_section(url, "1A", "text")
            except Exception:
                text = None

        if not text:
            continue

        out.append(
            {
                "text": text,
                "ticker": ticker.upper(),
                "filing_type": filing.get("formType"),
                "filed_at": filing.get("filedAt"),
                "accession_no": filing.get("accessionNo"),
                "source_url": url,
                "title": filing.get("documentFormatFiles", [{}])[0].get("description")
                or filing.get("formType"),
            }
        )

    return out
