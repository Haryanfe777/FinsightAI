"""Pytest configuration and shared fixtures."""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings


@pytest.fixture
def test_settings():
    """Create test settings with temporary directories."""
    with tempfile.TemporaryDirectory() as tmpdir:
        settings = Settings()
        settings.data_dir = os.path.join(tmpdir, "data")
        settings.raw_dir = os.path.join(tmpdir, "data", "raw")
        settings.processed_dir = os.path.join(tmpdir, "data", "processed")
        # The application reads vector_store_dir; tests historically used
        # vectors_dir. Point both at the same temporary folder so no test
        # ever writes an index into the repository.
        settings.vector_store_dir = os.path.join(tmpdir, "vectors")
        settings.vectors_dir = settings.vector_store_dir
        settings.cache_dir = os.path.join(tmpdir, "cache")

        for path in (
            settings.data_dir,
            settings.raw_dir,
            settings.processed_dir,
            settings.vector_store_dir,
            settings.cache_dir,
        ):
            os.makedirs(path, exist_ok=True)

        yield settings


@pytest.fixture
def sample_filing():
    """Sample SEC filing for testing."""
    return {
        "ticker": "TEST",
        "filing_type": "10-K",
        "filed_at": "2024-01-15T10:00:00-05:00",
        "accession_no": "0000000000-24-000001",
        "source_url": "https://sec.gov/test",
        "text": """
        Item 1A. Risk Factors

        The company faces various risks including market volatility,
        competitive pressures, and regulatory changes. Revenue growth
        may slow due to macroeconomic conditions.

        Item 7. Management's Discussion and Analysis

        Revenue for the fiscal year was $100 million, representing
        15% year-over-year growth. Operating margins improved to 25%.
        """,
    }


@pytest.fixture
def sample_news_article():
    """Sample news article for testing."""
    return {
        "title": "Company Announces Record Quarter",
        "description": "Strong earnings beat analyst expectations",
        "content": "The company reported revenue of $100M, exceeding forecasts.",
        "url": "https://news.example.com/article",
        "published_at": "2024-01-15T14:30:00Z",
        "source": {"name": "Financial News"},
    }


@pytest.fixture
def sample_market_snapshot():
    """Sample market snapshot for testing."""
    return {
        "ticker": "TEST",
        "info": {
            "currentPrice": 150.50,
            "marketCap": 1000000000,
            "trailingPE": 28.5,
            "forwardPE": 25.0,
            "dividendYield": 0.02,
            "beta": 1.2,
        },
        "history": {"Close": {"2024-01-01": 145.0, "2024-01-15": 150.5}},
    }


@pytest.fixture
def sample_embeddings():
    """Sample normalized embeddings for testing."""
    # Create 3 normalized vectors (L2 norm = 1.0)
    vectors = np.random.randn(3, 384).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


@pytest.fixture
def sample_query_result():
    """Sample QA result for testing."""
    return {
        "answer": "The company faces market volatility and competitive pressures [1].",
        "context": [
            {
                "text": "The company faces various risks including market volatility...",
                "metadata": {
                    "ticker": "TEST",
                    "filing_type": "10-K",
                    "section": "Risk Factors",
                    "source_type": "filing",
                    "source_url": "https://sec.gov/test",
                },
                "score": 0.87,
            }
        ],
        "grounding_score": 0.87,
        "model_route": "NARRATIVE",
        "quantitative_metrics": {},
    }


@pytest.fixture
def mock_llm_response():
    """Mock LLM response."""
    return "Based on the provided context, the company demonstrates strong fundamentals [1]."


# Edge case fixtures for robustness testing


@pytest.fixture
def empty_filing():
    """Empty SEC filing for edge case testing."""
    return {
        "ticker": "EMPTY",
        "filing_type": "10-K",
        "filed_at": "2024-01-15T10:00:00-05:00",
        "accession_no": "0000000000-24-000002",
        "source_url": "https://sec.gov/empty",
        "text": "",
    }


@pytest.fixture
def malformed_filing():
    """Malformed SEC filing with corrupted data."""
    return {
        "ticker": "MALFORMED",
        "filing_type": "10-K",
        "filed_at": "2024-01-15T10:00:00-05:00",
        "accession_no": "0000000000-24-000003",
        "source_url": "https://sec.gov/malformed",
        "text": "\x00\x01\x02" * 100,  # Non-UTF8 characters
    }


@pytest.fixture
def very_large_filing():
    """Large SEC filing for performance testing."""
    large_text = "Item 1A. Risk Factors\n" * 1000
    large_text += "The company faces various risks. " * 500
    return {
        "ticker": "LARGE",
        "filing_type": "10-K",
        "filed_at": "2024-01-15T10:00:00-05:00",
        "accession_no": "0000000000-24-000004",
        "source_url": "https://sec.gov/large",
        "text": large_text,
    }


@pytest.fixture
def empty_news_articles():
    """Empty news articles list for edge case testing."""
    return []


@pytest.fixture
def malformed_news_article():
    """Malformed news article with missing fields."""
    return {
        "title": None,
        "description": None,
        "content": None,
        "url": None,
        "published_at": None,
        "source": {},
    }


@pytest.fixture
def special_characters_filing():
    """Filing with special characters and unicode."""
    return {
        "ticker": "SPECIAL",
        "filing_type": "10-K",
        "filed_at": "2024-01-15T10:00:00-05:00",
        "accession_no": "0000000000-24-000005",
        "source_url": "https://sec.gov/special",
        "text": """
        Item 1A. Risk Factors

        Currency risks: €, ¥, £, ₹ exchange rates
        Mathematical symbols: ±, ∞, √, ≈, ≤, ≥
        Special quotes: "smart quotes", 'apostrophes'

        Financial data: $1,234,567.89 USD
        Percentages: 15.5% growth, 99.99% uptime
        """,
    }


@pytest.fixture
def batch_embeddings():
    """Batch of normalized embeddings for performance testing."""
    batch_size = 100
    vectors = np.random.randn(batch_size, 384).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


@pytest.fixture
def market_data_edge_cases():
    """Market snapshot edge cases."""
    return {
        "zero_price": {
            "ticker": "ZERO",
            "info": {
                "currentPrice": 0.0,
                "marketCap": 0,
                "trailingPE": 0.0,
                "dividendYield": 0.0,
            },
        },
        "missing_fields": {"ticker": "MISSING", "info": {}},
        "extreme_values": {
            "ticker": "EXTREME",
            "info": {
                "currentPrice": 1000000.50,
                "marketCap": 999999999999999,
                "trailingPE": 999.99,
                "dividendYield": 0.95,
                "beta": -5.0,
            },
        },
    }


@pytest.fixture
def invalid_ticker():
    """Invalid ticker symbols for validation testing."""
    return ["", "A" * 20, "123", "INVALID@", None, " "]


@pytest.fixture
def performance_test_settings(test_settings):
    """Settings optimized for performance testing."""
    settings = test_settings
    settings.batch_size = 256
    settings.max_retries = 3
    settings.timeout = 30
    return settings
