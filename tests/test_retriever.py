"""Tests for retriever module."""

import pytest

from etl.ingest import ingest_market_snapshot, ingest_news_articles, ingest_sec_filings
from rag_engine.retriever import Retriever


class TestRetriever:
    """Test suite for retrieval functionality."""

    @pytest.fixture
    def populated_index(
        self, test_settings, sample_filing, sample_news_article, sample_market_snapshot
    ):
        """Create a populated index for testing."""
        ticker = "TEST"

        # Ingest sample data
        ingest_sec_filings(test_settings, [sample_filing], ticker)
        ingest_news_articles(test_settings, [sample_news_article], ticker)
        ingest_market_snapshot(test_settings, sample_market_snapshot, ticker)

        return ticker

    def test_retriever_initialization(self, test_settings):
        """Test retriever initialization."""
        retriever = Retriever(test_settings, vector_subdir="TEST")

        assert retriever.settings == test_settings
        assert retriever.embeddings is not None
        assert retriever.vectorstore is not None

    def test_retrieve_returns_results(self, test_settings, populated_index):
        """Test retrieval returns results."""
        retriever = Retriever(test_settings, vector_subdir=populated_index)

        results = retriever.retrieve("What are the risks?", top_k=3)

        assert len(results) > 0
        assert all(isinstance(r, dict) for r in results)
        assert all("text" in r for r in results)
        assert all("metadata" in r for r in results)
        assert all("score" in r for r in results)

    def test_retrieve_scores_normalized(self, test_settings, populated_index):
        """Test retrieved scores are in [0, 1] range."""
        retriever = Retriever(test_settings, vector_subdir=populated_index)

        results = retriever.retrieve("revenue growth", top_k=5)

        for item in results:
            score = item.get("score", item.get("rerank_score", 0))
            assert 0.0 <= score <= 1.0, f"Score {score} out of range"

    def test_retrieve_source_diversity(self, test_settings, populated_index):
        """Test retrieval includes diverse source types."""
        retriever = Retriever(test_settings, vector_subdir=populated_index)

        results = retriever.retrieve("company performance", top_k=6)

        source_types = set()
        for item in results:
            source_type = item["metadata"].get("source_type")
            if source_type:
                source_types.add(source_type)

        # Should retrieve from multiple sources
        assert len(source_types) >= 2, "Should retrieve from at least 2 source types"

    def test_retrieve_with_prefer_news(self, test_settings, populated_index):
        """Test news preference parameter."""
        retriever = Retriever(test_settings, vector_subdir=populated_index)

        results = retriever.retrieve("latest news", top_k=5, prefer_news=True)

        # Should include at least one news item
        has_news = any(item["metadata"].get("source_type") == "news" for item in results)
        assert has_news, "Should include news when prefer_news=True"

    def test_retrieve_with_prefer_market(self, test_settings, populated_index):
        """Test market data preference parameter."""
        retriever = Retriever(test_settings, vector_subdir=populated_index)

        results = retriever.retrieve("stock price", top_k=5, prefer_market=True)

        # Should include market data
        has_market = any(item["metadata"].get("source_type") == "market" for item in results)
        assert has_market, "Should include market data when prefer_market=True"

    def test_retrieve_top_k_limiting(self, test_settings, populated_index):
        """Test top_k parameter limits results."""
        retriever = Retriever(test_settings, vector_subdir=populated_index)

        results = retriever.retrieve("analysis", top_k=2)

        assert len(results) <= 2

    def test_retrieve_metadata_complete(self, test_settings, populated_index):
        """Test retrieved items have complete metadata."""
        retriever = Retriever(test_settings, vector_subdir=populated_index)

        results = retriever.retrieve("company", top_k=3)

        for item in results:
            assert "metadata" in item
            metadata = item["metadata"]
            assert "source_type" in metadata
            # Either has section (filing) or title (news/market)
            assert "section" in metadata or "title" in metadata
