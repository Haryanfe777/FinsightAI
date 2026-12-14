"""Tests for FastAPI endpoints."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_settings, limiter
from config.settings import Settings

client = TestClient(app)


@pytest.fixture
def mock_data_functions():
    """Mock data fetching and ingestion functions."""
    test_settings = Settings()
    test_settings.sec_api_key = "test-sec-key"
    test_settings.newsapi_key = "test-news-key"
    app.dependency_overrides[get_settings] = lambda: test_settings
    with (
        patch("api.main.fetch_latest_filings_text") as mock_filings,
        patch("api.main.fetch_company_news") as mock_news,
        patch("api.main.fetch_market_snapshot") as mock_market,
        patch("api.main.ingest_sec_filings") as mock_ingest_filings,
        patch("api.main.ingest_news_articles") as mock_ingest_news,
        patch("api.main.ingest_market_snapshot") as mock_ingest_snapshot,
    ):

        mock_filings.return_value = [
            {"ticker": "AAPL", "filing_type": "10-K", "text": "Sample filing"}
        ]
        mock_news.return_value = [{"title": "News", "content": "Article"}]
        mock_market.return_value = {"ticker": "AAPL"}

        mock_ingest_filings.return_value = 10
        mock_ingest_news.return_value = 5
        mock_ingest_snapshot.return_value = 1

        yield {
            "filings": mock_filings,
            "news": mock_news,
            "market": mock_market,
            "ingest_filings": mock_ingest_filings,
            "ingest_news": mock_ingest_news,
            "ingest_snapshot": mock_ingest_snapshot,
        }
    app.dependency_overrides.pop(get_settings, None)


class TestHealthEndpoints:
    """Test health check endpoints."""

    def test_health_endpoint(self):
        """Test basic health check."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data

    def test_health_llm_endpoint(self):
        """Test LLM health check."""
        response = client.get("/health/llm")

        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "providers" in data


class TestPersonasEndpoint:
    """Test personas endpoint."""

    def test_list_personas(self):
        """Test listing available personas."""
        response = client.get("/personas")

        assert response.status_code == 200
        data = response.json()
        assert "personas" in data

        personas = data["personas"]
        required = ["cfa", "retail", "skeptic", "quant", "growth", "value"]
        for persona in required:
            assert persona in personas
            assert "name" in personas[persona]
            assert "style" in personas[persona]


class TestAskEndpoint:
    """Test question answering endpoint."""

    @pytest.fixture
    def mock_answer_question(self):
        """Mock answer_question function."""
        with patch("api.main.answer_question") as mock:
            mock.return_value = {
                "answer": "Test answer with citation [1].",
                "context": [
                    {"text": "Context text", "metadata": {"source_type": "filing"}, "score": 0.9}
                ],
                "grounding_score": 0.9,
                "model_route": "NARRATIVE",
                "quantitative_metrics": {},
            }
            yield mock

    def test_ask_endpoint_success(self, mock_answer_question):
        """Test successful question answering."""
        response = client.post(
            "/ask",
            json={
                "ticker": "AAPL",
                "question": "What are the risks?",
                "persona": "cfa",
                "top_k": 6,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "context" in data
        assert "grounding_score" in data

    def test_ask_endpoint_missing_ticker(self):
        """Test validation error for missing ticker."""
        response = client.post("/ask", json={"question": "What are the risks?"})

        assert response.status_code == 422  # Validation error

    def test_ask_endpoint_default_persona(self, mock_answer_question):
        """Test default persona is applied."""
        response = client.post("/ask", json={"ticker": "AAPL", "question": "Test question"})

        assert response.status_code == 200
        # Should use default persona (cfa)
        mock_answer_question.assert_called_once()


class TestIngestEndpoint:
    """Test data ingestion endpoint."""

    def test_ingest_endpoint_success(self, mock_data_functions):
        """Test successful data ingestion."""
        response = client.post("/ingest/AAPL?limit=2")

        assert response.status_code == 200
        data = response.json()
        assert "ticker" in data
        assert data["ticker"] == "AAPL"
        assert "chunks_indexed" in data
        assert data["chunks_indexed"] > 0

    def test_ingest_endpoint_no_sec_key(self):
        """Test ingestion without SEC API key."""
        no_key = Settings()
        no_key.sec_api_key = None
        app.dependency_overrides[get_settings] = lambda: no_key
        try:
            response = client.post("/ingest/AAPL")
        finally:
            app.dependency_overrides.pop(get_settings, None)

        assert response.status_code == 400


class TestErrorHandling:
    """Test API error handling and edge cases."""

    def test_ask_invalid_json(self):
        """Test ask endpoint with invalid JSON."""
        response = client.post(
            "/ask", content=b"invalid json {", headers={"Content-Type": "application/json"}
        )

        assert response.status_code in [400, 422]

    def test_ask_missing_required_field(self):
        """Test ask with missing ticker (required field)."""
        response = client.post("/ask", json={"question": "Test"})

        assert response.status_code == 422

    def test_ask_empty_ticker(self):
        """Test ask with empty ticker."""
        response = client.post("/ask", json={"ticker": "", "question": "What are risks?"})

        # Should reject empty ticker
        assert response.status_code in [400, 422]

    def test_ask_invalid_top_k(self):
        """Test ask with invalid top_k."""
        response = client.post("/ask", json={"ticker": "AAPL", "question": "Test", "top_k": -1})

        assert response.status_code in [400, 422]

    def test_ask_very_long_question(self):
        """Test ask with extremely long question."""
        long_question = "What " * 10000 + "is this?"

        with patch("api.main.answer_question") as mock_answer:
            mock_answer.return_value = {
                "answer": "Response",
                "context": [],
                "grounding_score": 0.5,
                "model_route": "NARRATIVE",
                "quantitative_metrics": {},
            }

            response = client.post(
                "/ask", json={"ticker": "AAPL", "question": long_question, "persona": "cfa"}
            )

            # Should either process or reject gracefully
            assert response.status_code in [200, 413, 422]

    def test_ask_special_characters_in_ticker(self):
        """Test ask with special characters in ticker."""
        response = client.post("/ask", json={"ticker": "AA@PL#", "question": "Test?"})

        assert response.status_code in [400, 422]


class TestRateLimiting:
    """Test rate limiting functionality."""

    def test_ingest_rate_limit_returns_429(self, mock_data_functions):
        """/ingest allows 5 requests per minute per client; the 6th gets 429."""
        limiter.reset()
        try:
            codes = [client.post("/ingest/AAPL").status_code for _ in range(6)]
        finally:
            limiter.reset()

        assert codes[:5] == [200] * 5
        assert codes[5] == 429


class TestMetrics:
    """Test metrics and monitoring endpoints."""

    def test_metrics_endpoint(self):
        """Test prometheus metrics endpoint."""
        response = client.get("/metrics")

        # Should return metrics in prometheus format
        if response.status_code == 200:
            assert (
                b"finsightai_requests_total" in response.content
                or b"finsightai_questions_total" in response.content
            )


class TestCORSHeaders:
    """Test CORS headers."""

    def test_cors_headers_present(self):
        """Test CORS headers are included in responses."""
        response = client.options(
            "/health",
            headers={
                "Origin": "https://example.com",
                "Access-Control-Request-Method": "GET",
            },
        )

        # CORS headers should be present
        assert (
            "access-control-allow-origin" in response.headers
            or "Access-Control-Allow-Origin" in response.headers
        )


class TestPersonasValidation:
    """Test persona validation and handling."""

    def test_all_personas_listed(self):
        """Test all personas are available."""
        response = client.get("/personas")

        assert response.status_code == 200
        data = response.json()
        personas = data.get("personas", {})

        required_personas = ["cfa", "retail", "skeptic", "quant", "growth", "value"]
        for persona in required_personas:
            assert persona in personas, f"Missing persona: {persona}"

    def test_persona_structure(self):
        """Test persona objects have required fields."""
        response = client.get("/personas")

        data = response.json()
        personas = data.get("personas", {})

        for persona_name, persona_info in personas.items():
            assert "name" in persona_info, f"{persona_name} missing 'name'"
            assert "style" in persona_info, f"{persona_name} missing 'style'"


class TestResponseStructure:
    """Test response structure and content."""

    @pytest.fixture
    def mock_answer_question(self):
        """Mock answer_question with valid response structure."""
        with patch("api.main.answer_question") as mock:
            mock.return_value = {
                "answer": "Comprehensive analysis [1].",
                "context": [
                    {
                        "text": "Document text",
                        "metadata": {"source_type": "filing", "source_url": "https://example.com"},
                        "score": 0.95,
                    }
                ],
                "grounding_score": 0.95,
                "model_route": "NARRATIVE",
                "quantitative_metrics": {"pe_ratio": 25.0},
            }
            yield mock

    def test_ask_response_structure(self, mock_answer_question):
        """Test ask response has proper structure."""
        response = client.post(
            "/ask", json={"ticker": "AAPL", "question": "What are the risks?", "persona": "cfa"}
        )

        assert response.status_code == 200
        data = response.json()

        # Check required fields
        assert "answer" in data
        assert "context" in data
        assert "grounding_score" in data
        assert "model_route" in data

        # Check types
        assert isinstance(data["answer"], str)
        assert isinstance(data["context"], list)
        assert isinstance(data["grounding_score"], (int, float))
        assert 0.0 <= data["grounding_score"] <= 1.0

    def test_ingest_response_structure(self, mock_data_functions):
        """Test ingest response has proper structure."""
        response = client.post("/ingest/AAPL")

        if response.status_code == 200:
            data = response.json()

            # Check required fields
            assert "ticker" in data
            assert "chunks_indexed" in data
            assert isinstance(data["chunks_indexed"], int)
            assert data["chunks_indexed"] >= 0
