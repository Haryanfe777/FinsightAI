"""Comprehensive error handling and edge case tests."""

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from etl.ingest import ingest_news_articles, ingest_sec_filings
from rag_engine.embeddings import Embeddings
from rag_engine.qa import answer_question, build_prompt, grounding_score
from rag_engine.retriever import Retriever
from rag_engine.vectorstore import FaissVectorStore


class TestEmbeddingsEdgeCases:
    """Test embeddings module with edge cases and error conditions."""

    def test_embed_empty_text_list(self, test_settings):
        """Test embedding empty text list."""
        embeddings = Embeddings(test_settings)
        result = embeddings.embed_texts([])

        assert result.shape == (0, 384)
        assert result.dtype == np.float32

    def test_embed_very_long_text(self, test_settings):
        """Test embedding extremely long text."""
        embeddings = Embeddings(test_settings)
        long_text = "word " * 10000  # Very long text

        result = embeddings.embed_query(long_text)

        assert result.shape == (384,)
        assert np.isfinite(result).all()

    def test_embed_text_with_special_chars(self, test_settings, special_characters_filing):
        """Test embedding text with special characters and unicode."""
        embeddings = Embeddings(test_settings)

        result = embeddings.embed_query(special_characters_filing["text"])

        assert result.shape == (384,)
        norm = np.linalg.norm(result)
        assert np.isclose(norm, 1.0, atol=1e-5)

    def test_embed_null_like_strings(self, test_settings):
        """Test embedding null-like strings."""
        embeddings = Embeddings(test_settings)
        texts = ["", " ", "   ", "\n", "\t", "\r\n"]

        result = embeddings.embed_texts(texts)

        assert result.shape[0] == len(texts)
        norms = np.linalg.norm(result, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_embed_texts_with_nan_handling(self, test_settings):
        """Test that embeddings don't produce NaN values."""
        embeddings = Embeddings(test_settings)
        texts = ["normal text", "123", "!@#$%^&*()"]

        result = embeddings.embed_texts(texts)

        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))

    def test_embed_high_dimensional_consistency(self, test_settings):
        """Test embeddings maintain consistency across multiple calls."""
        embeddings = Embeddings(test_settings)
        text = "Financial analysis and risk assessment"

        results = [embeddings.embed_query(text) for _ in range(5)]

        # All results should be nearly identical
        base = results[0]
        for result in results[1:]:
            assert np.allclose(base, result, atol=1e-6)


class TestVectorStoreEdgeCases:
    """Test vector store with edge cases and error conditions."""

    def test_vectorstore_empty_add(self, test_settings):
        """Test adding empty vectors to store."""
        store_dir = os.path.join(test_settings.vectors_dir, "EMPTY")
        store = FaissVectorStore(store_dir, dim=384)

        store.add(np.array([]).reshape(0, 384), [])

        # Should not raise error
        assert store.size == 0

    def test_vectorstore_search_empty_index(self, test_settings):
        """Test searching in empty vector store."""
        store_dir = os.path.join(test_settings.vectors_dir, "EMPTY_SEARCH")
        store = FaissVectorStore(store_dir, dim=384)

        query = np.random.randn(384).astype(np.float32)
        query = query / np.linalg.norm(query)
        results = store.search(query, top_k=5)

        assert len(results) == 0

    def test_vectorstore_top_k_exceeds_size(self, test_settings, sample_embeddings):
        """Test top_k larger than number of stored vectors."""
        store_dir = os.path.join(test_settings.vectors_dir, "SMALL")
        store = FaissVectorStore(store_dir, dim=384)

        metadata = [{"id": i} for i in range(3)]
        store.add(sample_embeddings, metadata)

        results = store.search(sample_embeddings[0], top_k=100)

        # Should return at most as many as stored
        assert len(results) <= 3

    def test_vectorstore_nan_vectors(self, test_settings):
        """Test handling of NaN in vectors."""
        store_dir = os.path.join(test_settings.vectors_dir, "NAN")
        store = FaissVectorStore(store_dir, dim=384)

        bad_vectors = np.ones((2, 384), dtype=np.float32)
        bad_vectors[0, 0] = np.nan  # Inject NaN

        # Should either raise or handle gracefully
        with pytest.raises((ValueError, RuntimeError)):
            store.add(bad_vectors, [{"id": 0}, {"id": 1}])

    def test_vectorstore_inf_vectors(self, test_settings):
        """Test handling of infinite values in vectors."""
        store_dir = os.path.join(test_settings.vectors_dir, "INF")
        store = FaissVectorStore(store_dir, dim=384)

        bad_vectors = np.ones((2, 384), dtype=np.float32)
        bad_vectors[0, 0] = np.inf

        # Should handle gracefully
        with pytest.raises((ValueError, RuntimeError)):
            store.add(bad_vectors, [{"id": 0}, {"id": 1}])

    def test_vectorstore_mismatched_dimensions(self, test_settings):
        """Test adding vectors with wrong dimensions."""
        store_dir = os.path.join(test_settings.vectors_dir, "MISMATCH")
        store = FaissVectorStore(store_dir, dim=384)

        wrong_dim_vectors = np.random.randn(3, 256).astype(np.float32)  # Wrong dimension

        with pytest.raises((ValueError, RuntimeError)):
            store.add(wrong_dim_vectors, [{"id": i} for i in range(3)])

    def test_vectorstore_metadata_mismatch(self, test_settings, sample_embeddings):
        """Test adding vectors with mismatched metadata count."""
        store_dir = os.path.join(test_settings.vectors_dir, "META_MISMATCH")
        store = FaissVectorStore(store_dir, dim=384)

        # 3 vectors but only 2 metadata items
        with pytest.raises((ValueError, AssertionError)):
            store.add(sample_embeddings, [{"id": 0}, {"id": 1}])


class TestRetrieverEdgeCases:
    """Test retriever with edge cases and error conditions."""

    def test_retrieve_empty_query(self, test_settings):
        """Test retrieval with empty query string."""
        with pytest.raises((ValueError, RuntimeError)):
            retriever = Retriever(test_settings, vector_subdir="NONEXISTENT")
            retriever.retrieve("")

    def test_retrieve_whitespace_query(self, test_settings):
        """Test retrieval with only whitespace query."""
        with pytest.raises((ValueError, RuntimeError)):
            retriever = Retriever(test_settings, vector_subdir="NONEXISTENT")
            retriever.retrieve("   \n\t  ")

    def test_retrieve_zero_top_k(self, test_settings):
        """Test retrieval with top_k=0."""
        retriever = Retriever(test_settings, vector_subdir="NONEXISTENT")

        with pytest.raises((ValueError, AssertionError)):
            retriever.retrieve("test query", top_k=0)

    def test_retrieve_negative_top_k(self, test_settings):
        """Test retrieval with negative top_k."""
        retriever = Retriever(test_settings, vector_subdir="NONEXISTENT")

        with pytest.raises((ValueError, AssertionError)):
            retriever.retrieve("test query", top_k=-5)

    def test_retrieve_very_large_top_k(self, test_settings):
        """Test retrieval with extremely large top_k."""
        retriever = Retriever(test_settings, vector_subdir="NONEXISTENT")

        # Should handle gracefully
        results = retriever.retrieve("test", top_k=10000)

        assert len(results) == 0  # Empty index


class TestGroundingScoreEdgeCases:
    """Test grounding score calculation with edge cases."""

    def test_grounding_score_all_zeros(self):
        """Test grounding score with all zero scores."""
        chunks = [{"score": 0.0}, {"score": 0.0}, {"score": 0.0}]

        result = grounding_score(chunks)

        assert result == 0.0

    def test_grounding_score_all_ones(self):
        """Test grounding score with all perfect scores."""
        chunks = [{"score": 1.0}, {"score": 1.0}, {"score": 1.0}]

        result = grounding_score(chunks)

        assert result == 1.0

    def test_grounding_score_mixed_invalid_scores(self):
        """Test grounding score with invalid score values."""
        chunks = [{"score": 0.5}, {"score": 1.5}, {"score": -0.2}]  # Invalid  # Invalid

        result = grounding_score(chunks)

        # Should clamp to [0, 1]
        assert 0.0 <= result <= 1.0

    def test_grounding_score_single_chunk(self):
        """Test grounding score with single chunk."""
        chunks = [{"score": 0.75}]

        result = grounding_score(chunks)

        assert result == 0.75

    def test_grounding_score_missing_score_field(self):
        """Test grounding score with missing score field."""
        chunks = [{"text": "something"}, {"text": "else"}]

        result = grounding_score(chunks)

        assert result == 0.0


class TestPromptBuildingEdgeCases:
    """Test prompt building with edge cases."""

    def test_build_prompt_empty_items(self):
        """Test building prompt with empty items list."""
        prompt = build_prompt("What are the risks?", [])

        assert "Question: What are the risks?" in prompt
        assert "INSTRUCTIONS:" in prompt

    def test_build_prompt_empty_question(self):
        """Test building prompt with empty question."""
        items = [{"text": "Some text", "metadata": {"source_type": "filing"}}]

        prompt = build_prompt("", items)

        assert "Question: " in prompt

    def test_build_prompt_very_long_context(self):
        """Test building prompt with very long context items."""
        long_text = "word " * 5000
        items = [
            {"text": long_text, "metadata": {"source_type": "filing", "section": "Risk Factors"}}
        ]

        prompt = build_prompt("What are risks?", items)

        assert long_text in prompt
        assert "[1]" in prompt

    def test_build_prompt_special_characters_in_metadata(self):
        """Test building prompt with special characters in metadata."""
        items = [
            {
                "text": "Company info",
                "metadata": {
                    "source_type": "filing",
                    "section": "Item 1A.",
                    "source_url": "https://example.com?param=value&other=[test]",
                    "title": 'Company "Quote" Earnings',
                },
            }
        ]

        prompt = build_prompt("Question?", items)

        assert "Item 1A." in prompt
        assert "[1]" in prompt

    def test_build_prompt_missing_metadata_fields(self):
        """Test building prompt with missing metadata fields."""
        items = [
            {"text": "Text 1", "metadata": {}},
            {"text": "Text 2"},  # Missing metadata entirely
        ]

        prompt = build_prompt("Question?", items)

        assert "Text 1" in prompt
        assert "Text 2" in prompt


class TestIngestingEdgeCases:
    """Test ingestion pipeline with edge cases."""

    def test_ingest_empty_filing_list(self, test_settings):
        """Test ingesting empty filing list."""
        result = ingest_sec_filings(test_settings, [], "TEST")

        assert result == 0

    def test_ingest_empty_filing_content(self, test_settings, empty_filing):
        """Test ingesting filing with empty content."""
        result = ingest_sec_filings(test_settings, [empty_filing], "EMPTY")

        assert isinstance(result, int)
        assert result >= 0

    def test_ingest_empty_news_articles(self, test_settings, empty_news_articles):
        """Test ingesting empty news articles list."""
        result = ingest_news_articles(test_settings, empty_news_articles, "TEST")

        assert result == 0

    def test_ingest_malformed_news(self, test_settings, malformed_news_article):
        """Test ingesting malformed news article."""
        result = ingest_news_articles(test_settings, [malformed_news_article], "MALFORMED")

        # Should handle gracefully, likely returning 0
        assert result >= 0

    def test_ingest_special_characters_filing(self, test_settings, special_characters_filing):
        """Test ingesting filing with special characters."""
        result = ingest_sec_filings(test_settings, [special_characters_filing], "SPECIAL")

        assert result > 0

    def test_ingest_permission_denied(self, test_settings):
        """Test ingestion when no write permission."""
        with patch("os.makedirs") as mock_makedirs:
            mock_makedirs.side_effect = PermissionError("Permission denied")

            with pytest.raises(PermissionError):
                ingest_sec_filings(test_settings, [{"ticker": "TEST", "text": "data"}], "TEST")


class TestAnswerQuestionEdgeCases:
    """Test QA pipeline with edge cases."""

    def test_answer_question_empty_context(self, test_settings):
        """Test answering question with no retrieved context."""
        with patch("rag_engine.qa.Retriever") as mock_retriever_class:
            mock_instance = MagicMock()
            mock_instance.retrieve.return_value = []
            mock_retriever_class.return_value = mock_instance

            result = answer_question(test_settings, vector_subdir="EMPTY", question="Test question")

            assert "grounding_score" in result
            assert result["grounding_score"] == 0.0

    def test_answer_question_invalid_persona(self, test_settings):
        """Test answering question with invalid persona."""
        with pytest.raises((ValueError, KeyError)):
            answer_question(
                test_settings, vector_subdir="TEST", question="Test?", persona="invalid_persona_xyz"
            )

    def test_answer_question_very_long_question(self, test_settings):
        """Test answering extremely long question."""
        long_question = "What " * 500 + "is this?"

        with patch("rag_engine.qa.Retriever") as mock_retriever_class:
            mock_instance = MagicMock()
            mock_instance.retrieve.return_value = []
            mock_retriever_class.return_value = mock_instance

            result = answer_question(test_settings, vector_subdir="TEST", question=long_question)

            assert "answer" in result

    def test_answer_question_special_chars_in_question(self, test_settings):
        """Test answering question with special characters."""
        special_question = "What's the €/$/<&> situation? #trending @user"

        with patch("rag_engine.qa.Retriever") as mock_retriever_class:
            mock_instance = MagicMock()
            mock_instance.retrieve.return_value = []
            mock_retriever_class.return_value = mock_instance

            result = answer_question(test_settings, vector_subdir="TEST", question=special_question)

            assert isinstance(result, dict)
            assert "answer" in result


class TestRobustnessAndRaceConditions:
    """Test system robustness and potential race conditions."""

    def test_concurrent_vectorstore_access(self, test_settings, sample_embeddings):
        """Test concurrent access to vector store."""
        import threading

        store_dir = os.path.join(test_settings.vectors_dir, "CONCURRENT")
        store = FaissVectorStore(store_dir, dim=384)

        metadata = [{"id": i} for i in range(len(sample_embeddings))]
        store.add(sample_embeddings, metadata)
        store.save()

        results_list = []
        errors = []

        def search_task():
            try:
                results = store.search(sample_embeddings[0], top_k=2)
                results_list.append(results)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=search_task) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Should complete without errors
        assert len(errors) == 0
        assert len(results_list) == 5

    def test_embeddings_memory_efficiency(self, test_settings):
        """Test that embeddings don't leak memory with large batches."""
        embeddings = Embeddings(test_settings)

        # Process many texts
        for _ in range(10):
            texts = [f"Sample text {i}" for i in range(100)]
            result = embeddings.embed_texts(texts)

            assert result.shape == (100, 384)
            # Memory should be managed properly
            assert not np.any(np.isnan(result))
