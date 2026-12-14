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

    def test_quotes_form_types_and_concatenates_sections(self):
        with patch("sec_api.QueryApi") as q_cls, patch("sec_api.ExtractorApi") as x_cls:
            q_cls.return_value.get_filings.return_value = {"filings": [self._filing()]}
            x_cls.return_value.get_section.side_effect = lambda url, item, fmt: f"text of {item}"
            out = fetch_latest_filings_text("aapl", "key", form_types=("10-K",), limit=1)

        query = q_cls.return_value.get_filings.call_args[0][0]
        # Unquoted, formType:10-K also matches 8-K filings.
        assert 'ticker:aapl AND (formType:"10-K")' in query["query"]["query_string"]["query"]
        assert query["size"] == 1
        items = [c.args[1] for c in x_cls.return_value.get_section.call_args_list]
        assert items == ["1", "1A", "7", "7A", "8"]
        text = out[0]["text"]
        assert "Item 1A. Risk Factors\ntext of 1A" in text
        assert "Item 8. Financial Statements and Supplementary Data\ntext of 8" in text
        assert out[0]["ticker"] == "AAPL" and out[0]["title"] == "Annual report"

    def test_10q_uses_10q_sections(self):
        with patch("sec_api.QueryApi") as q_cls, patch("sec_api.ExtractorApi") as x_cls:
            q_cls.return_value.get_filings.return_value = {"filings": [self._filing(form="10-Q")]}
            x_cls.return_value.get_section.return_value = "body"
            fetch_latest_filings_text("MSFT", "key", form_types=("10-Q",))

        items = [c.args[1] for c in x_cls.return_value.get_section.call_args_list]
        assert items == ["part1item1", "part1item2", "part1item3", "part2item1a"]

    def test_missing_sections_skipped_and_empty_filings_dropped(self):
        def section(url, item, fmt):
            if url == "u2" or item != "1A":
                raise RuntimeError("404 section not found")
            return "Risk factors only"

        with patch("sec_api.QueryApi") as q_cls, patch("sec_api.ExtractorApi") as x_cls:
            q_cls.return_value.get_filings.return_value = {
                "filings": [self._filing(url="u1"), self._filing(url="u2")]
            }
            x_cls.return_value.get_section.side_effect = section
            out = fetch_latest_filings_text("MSFT", "key")

        assert len(out) == 1
        assert out[0]["text"] == "Item 1A. Risk Factors\nRisk factors only"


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
