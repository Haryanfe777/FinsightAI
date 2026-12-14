"""Tests for QA module."""

from unittest.mock import MagicMock, patch

import pytest

from rag_engine.qa import PERSONA_PROMPTS, answer_question, build_prompt, grounding_score


class TestGroundingScore:
    """Test grounding score calculation."""

    def test_grounding_score_empty(self):
        """Test grounding score with empty chunks."""
        result = grounding_score([])
        assert result == 0.0

    def test_grounding_score_range(self):
        """Test grounding score is in [0, 1]."""
        chunks = [{"score": 0.9}, {"score": 0.8}, {"score": 0.7}]

        result = grounding_score(chunks)

        assert 0.0 <= result <= 1.0
        assert result == pytest.approx(0.8, abs=0.01)

    def test_grounding_score_prefers_rerank(self):
        """Rerank scores are cross-encoder logits and are mapped through a sigmoid."""
        import math

        chunks = [{"score": 0.5, "rerank_score": 2.0}, {"score": 0.6, "rerank_score": -1.0}]
        expected = (1 / (1 + math.exp(-2.0)) + 1 / (1 + math.exp(1.0))) / 2

        assert grounding_score(chunks) == pytest.approx(expected, abs=1e-6)

    def test_grounding_score_negative_logits_not_clamped_to_zero(self):
        """Typical negative logits must give a score above 0, not a clamped 0.0."""
        chunks = [{"rerank_score": -3.0}, {"rerank_score": -1.5}]
        assert 0.0 < grounding_score(chunks) < 0.5

    def test_grounding_score_clamping(self):
        """Test grounding score is clamped to [0, 1]."""
        chunks = [{"score": 1.5}, {"score": -0.2}]  # Out of bounds  # Out of bounds

        result = grounding_score(chunks)

        assert 0.0 <= result <= 1.0


class TestBuildPrompt:
    """Test prompt building."""

    def test_build_prompt_structure(self):
        """Test prompt has correct structure."""
        question = "What are the risks?"
        items = [
            {
                "text": "Risk factors include market volatility",
                "metadata": {
                    "source_type": "filing",
                    "section": "Risk Factors",
                    "source_url": "https://test.com",
                },
            },
            {
                "text": "News article about earnings",
                "metadata": {
                    "source_type": "news",
                    "title": "Earnings Report",
                    "source_url": "https://news.com",
                },
            },
        ]

        prompt = build_prompt(question, items)

        assert "Question: What are the risks?" in prompt
        assert "SEC FILINGS:" in prompt
        assert "NEWS & PRESS RELEASES:" in prompt
        assert "Risk factors include market volatility" in prompt
        assert "INSTRUCTIONS:" in prompt

    def test_build_prompt_citations(self):
        """Test prompt includes citation numbers."""
        question = "Test question"
        items = [
            {"text": "Text 1", "metadata": {"source_type": "filing"}},
            {"text": "Text 2", "metadata": {"source_type": "news"}},
        ]

        prompt = build_prompt(question, items)

        assert "[1]" in prompt
        assert "[2]" in prompt


class TestPersonaPrompts:
    """Test persona prompt definitions."""

    def test_all_personas_defined(self):
        """Test all required personas are defined."""
        required_personas = ["cfa", "retail", "skeptic", "quant", "growth", "value"]

        for persona in required_personas:
            assert persona in PERSONA_PROMPTS
            assert len(PERSONA_PROMPTS[persona]) > 50  # Substantial prompt

    def test_persona_prompts_have_style(self):
        """Test persona prompts define style."""
        for _persona, prompt in PERSONA_PROMPTS.items():
            assert "STYLE:" in prompt or "style" in prompt.lower()


class TestAnswerQuestion:
    """Test end-to-end QA pipeline."""

    @pytest.fixture
    def mock_retriever(self, sample_query_result):
        """Mock retriever that returns sample results."""
        with patch("rag_engine.qa.Retriever") as mock:
            instance = mock.return_value
            instance.retrieve.return_value = sample_query_result["context"]
            yield instance

    @pytest.fixture
    def mock_llm(self, mock_llm_response):
        """Mock LLM that returns sample response."""
        with patch("rag_engine.qa.LLMClient") as mock:
            instance = mock.return_value
            instance.generate.return_value = mock_llm_response
            yield instance

    def test_answer_question_returns_dict(self, test_settings, mock_retriever, mock_llm):
        """Test answer_question returns proper structure."""
        result = answer_question(
            test_settings,
            vector_subdir="TEST",
            question="What are the risks?",
            persona="cfa",
            top_k=6,
        )

        assert isinstance(result, dict)
        assert "answer" in result
        assert "context" in result
        assert "grounding_score" in result
        assert "model_route" in result

    def test_answer_question_grounding_score_valid(self, test_settings, mock_retriever, mock_llm):
        """Test grounding score is in valid range."""
        result = answer_question(
            test_settings, vector_subdir="TEST", question="Test question", persona="retail"
        )

        assert 0.0 <= result["grounding_score"] <= 1.0

    def test_answer_question_no_results(self, test_settings):
        """Test handling when no results are retrieved."""
        with patch("rag_engine.qa.Retriever") as mock:
            instance = mock.return_value
            instance.retrieve.return_value = []

            result = answer_question(test_settings, vector_subdir="EMPTY", question="Test question")

            assert result["grounding_score"] == 0.0
            assert "could not find" in result["answer"].lower()

    def test_answer_question_persona_applied(self, test_settings, mock_retriever, mock_llm):
        """Test persona is applied to system prompt."""
        personas = ["cfa", "retail", "skeptic", "quant", "growth", "value"]

        for persona in personas:
            result = answer_question(
                test_settings, vector_subdir="TEST", question="Should I buy?", persona=persona
            )

            assert isinstance(result, dict)
            assert "answer" in result


class TestRouting:
    """Routing must match whole words, not substrings."""

    @pytest.mark.parametrize(
        "question",
        [
            "What were operating expenses?",  # "pe" inside "operating"/"expenses"
            "Summarise the consumer segment",  # "sum" inside "consumer"
            "Describe continuing operations",  # "ratio" inside "operations"
            "Is the business profitable?",  # "table" inside "profitable"
        ],
    )
    def test_substrings_do_not_trigger_numeric(self, question):
        from rag_engine.llm import route_strategy

        assert route_strategy(question) != "NUMERIC"

    @pytest.mark.parametrize(
        "question",
        [
            "What is the gross margin?",
            "How did margins change?",
            "Calculate the P/E",
            "Revenue increases YoY",
        ],
    )
    def test_numeric_questions_route_numeric(self, question):
        from rag_engine.llm import route_strategy

        assert route_strategy(question) == "NUMERIC"


class TestProviderFallback:
    """A numeric question must still be answered when only Gemini is configured."""

    def test_numeric_question_falls_back_to_gemini(self):
        from config.settings import Settings

        gemini = MagicMock()
        gemini.generate.return_value = "Gross margin was 40% [1]."

        def make_client(provider):
            if provider == "gemini":
                return gemini
            raise RuntimeError("DEEPSEEK_API_KEY not set")

        item = {
            "text": "Gross margin was 40%.",
            "score": 0.9,
            "metadata": {"source_type": "filing", "section": "MD&A", "title": "10-K"},
        }
        with (
            patch("rag_engine.qa.Retriever") as retriever_cls,
            patch("rag_engine.qa.LLMClient", side_effect=make_client),
        ):
            retriever_cls.return_value.retrieve.return_value = [item]
            result = answer_question(
                Settings(), vector_subdir="TEST", question="What is the gross margin?"
            )

        assert gemini.generate.called
        assert result["answer"].startswith("Gross margin was 40%")
        assert result["model_route"] == "NARRATIVE"

    def test_failed_call_falls_back_to_other_provider(self):
        """A configured provider that fails at call time (e.g. quota) must not yield an empty answer."""
        from config.settings import Settings

        gemini, deepseek = MagicMock(), MagicMock()
        gemini.provider, deepseek.provider = "gemini", "deepseek"
        gemini.generate.return_value = ""  # e.g. 429 quota exhausted, logged and swallowed
        deepseek.generate.return_value = "Risks include supply concentration [1]."

        item = {
            "text": "Risk factors: supply concentration.",
            "score": 0.9,
            "metadata": {"source_type": "filing", "section": "Risk Factors", "title": "10-K"},
        }
        long_question = "Describe the main risk factors in the latest filing " + "in detail " * 10
        with (
            patch("rag_engine.qa.Retriever") as retriever_cls,
            patch(
                "rag_engine.qa.LLMClient",
                side_effect=lambda p: gemini if p == "gemini" else deepseek,
            ),
        ):
            retriever_cls.return_value.retrieve.return_value = [item]
            result = answer_question(Settings(), vector_subdir="TEST", question=long_question)

        assert result["answer"].startswith("Risks include supply concentration")
        assert result["model_route"] == "NUMERIC"

    def test_all_providers_failing_gives_clear_message(self):
        from config.settings import Settings

        dead = MagicMock()
        dead.provider = "gemini"
        dead.generate.return_value = ""
        item = {"text": "x", "score": 0.9, "metadata": {"source_type": "filing", "section": "MD&A"}}
        with (
            patch("rag_engine.qa.Retriever") as retriever_cls,
            patch("rag_engine.qa.LLMClient", return_value=dead),
        ):
            retriever_cls.return_value.retrieve.return_value = [item]
            result = answer_question(
                Settings(), vector_subdir="TEST", question="What are the risks?"
            )

        assert "No answer was generated" in result["answer"]
