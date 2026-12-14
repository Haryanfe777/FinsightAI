"""NewsAPI client wrapper for company news headlines."""

from datetime import datetime, timedelta
from typing import Any, Dict, List


def fetch_company_news(
    api_key: str, query: str, days: int = 7, page_size: int = 20
) -> List[Dict[str, Any]]:
    """Return recent company-related headlines as a list of dicts."""
    try:
        from newsapi import NewsApiClient  # type: ignore
    except Exception:
        return []

    client = NewsApiClient(api_key=api_key)
    from_date = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    to_date = datetime.utcnow().strftime("%Y-%m-%d")
    try:
        res = client.get_everything(
            q=query,
            from_param=from_date,
            to=to_date,
            language="en",
            sort_by="relevancy",
            page_size=page_size,
        )
    except Exception:
        return []

    articles = res.get("articles", []) if isinstance(res, dict) else []
    out: List[Dict[str, Any]] = []
    for a in articles:
        out.append(
            {
                "title": a.get("title"),
                "description": a.get("description"),
                "url": a.get("url"),
                "published_at": a.get("publishedAt"),
                "source": (a.get("source") or {}).get("name"),
            }
        )
    return out
