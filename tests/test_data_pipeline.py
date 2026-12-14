"""Tests for the SEC, NewsAPI and Yahoo Finance fetchers, with every provider client mocked."""

from unittest.mock import MagicMock, patch

import pandas as pd

from data_pipeline.news import fetch_company_news
from data_pipeline.sec import _ensure_iterable, fetch_latest_filings_text
from data_pipeline.yahoo import fetch_market_snapshot


class TestSecFetcher:
    def _filing(self, form="10-K", url="https://sec.gov/f1"):
        return {
            "linkToFilingDetails": url,
            "formType": form,
            "filedAt": "2024-01-15",
            "accessionNo": "0001",
            "documentFormatFiles": [{"description": "Annual report"}],
        }

    def test_ensure_iterable(self):
        assert list(_ensure_iterable(None)) == []
        assert list(_ensure_iterable("10-K")) == ["10-K"]
        assert list(_ensure_iterable(("10-K", "10-Q"))) == ["10-K", "10-Q"]

    def test_returns_full_text_and_builds_query(self):
        with patch("sec_api.QueryApi") as q_cls, patch("sec_api.ExtractorApi") as x_cls:
            q_cls.return_value.get_filings.return_value = {"filings": [self._filing()]}
            x_cls.return_value.get_document_text.return_value = "Item 1A. Risk Factors ..."
            out = fetch_latest_filings_text("aapl", "key", form_types=("10-K",), limit=1)

        query = q_cls.return_value.get_filings.call_args[0][0]
        assert "ticker:aapl AND (formType:10-K)" in query["query"]["query_string"]["query"]
        assert query["size"] == 1
        assert out == [
            {
                "text": "Item 1A. Risk Factors ...",
                "ticker": "AAPL",
                "filing_type": "10-K",
                "filed_at": "2024-01-15",
                "accession_no": "0001",
                "source_url": "https://sec.gov/f1",
                "title": "Annual report",
            }
        ]

    def test_falls_back_to_risk_factors_then_skips(self):
        with patch("sec_api.QueryApi") as q_cls, patch("sec_api.ExtractorApi") as x_cls:
            q_cls.return_value.get_filings.return_value = {
                "filings": [self._filing(url="u1"), self._filing(url="u2")]
            }
            extractor = x_cls.return_value
            extractor.get_document_text.side_effect = RuntimeError("not available")
            # First filing: section fallback works. Second: both fail, so it is skipped.
            extractor.get_section.side_effect = ["Risk factors only", RuntimeError("nope")]
            out = fetch_latest_filings_text("MSFT", "key")

        assert [o["text"] for o in out] == ["Risk factors only"]
        extractor.get_section.assert_any_call("u1", "1A", "text")


class TestNewsFetcher:
    def test_maps_articles(self):
        article = {
            "title": "Record quarter",
            "description": "Beat expectations",
            "url": "https://news/1",
            "publishedAt": "2024-01-15T10:00:00Z",
            "source": {"name": "Wire"},
        }
        with patch("newsapi.NewsApiClient") as client_cls:
            client_cls.return_value.get_everything.return_value = {"articles": [article]}
            out = fetch_company_news("key", "AAPL", days=3, page_size=5)

        kwargs = client_cls.return_value.get_everything.call_args.kwargs
        assert kwargs["q"] == "AAPL" and kwargs["page_size"] == 5
        assert out == [
            {
                "title": "Record quarter",
                "description": "Beat expectations",
                "url": "https://news/1",
                "published_at": "2024-01-15T10:00:00Z",
                "source": "Wire",
            }
        ]

    def test_api_error_returns_empty_list(self):
        with patch("newsapi.NewsApiClient") as client_cls:
            client_cls.return_value.get_everything.side_effect = RuntimeError("401")
            assert fetch_company_news("bad-key", "AAPL") == []

    def test_unexpected_payload_returns_empty_list(self):
        with patch("newsapi.NewsApiClient") as client_cls:
            client_cls.return_value.get_everything.return_value = None
            assert fetch_company_news("key", "AAPL") == []


class TestYahooFetcher:
    def test_snapshot_fields(self):
        hist = pd.DataFrame(
            {"Close": [100.0, 102.5]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"])
        )
        ticker = MagicMock()
        ticker.history.return_value = hist
        ticker.info = {"marketCap": 3e12, "trailingPE": 30.1, "currency": "USD"}
        with patch("data_pipeline.yahoo.yf.Ticker", return_value=ticker):
            snap = fetch_market_snapshot("aapl")

        assert snap["ticker"] == "AAPL"
        assert snap["latest_close"] == 102.5
        assert snap["marketCap"] == 3e12 and snap["trailingPE"] == 30.1
        assert len(snap["history"]) == 2

    def test_empty_history_and_failing_info(self):
        ticker = MagicMock()
        ticker.history.return_value = pd.DataFrame({"Close": []})
        type(ticker).info = property(lambda self: (_ for _ in ()).throw(RuntimeError("blocked")))
        with patch("data_pipeline.yahoo.yf.Ticker", return_value=ticker):
            snap = fetch_market_snapshot("XYZ")

        assert snap["latest_close"] is None
        assert snap["marketCap"] is None
