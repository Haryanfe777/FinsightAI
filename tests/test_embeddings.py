"""Tests for embeddings module."""

import numpy as np

from rag_engine.embeddings import Embeddings


class TestEmbeddings:
    """Test suite for embeddings functionality."""

    def test_embeddings_initialization(self, test_settings):
        """Test embeddings model initialization."""
        embeddings = Embeddings(test_settings)
        assert embeddings.model is not None
        assert embeddings.settings == test_settings

    def test_embed_texts_shape(self, test_settings):
        """Test embeddings have correct shape."""
        embeddings = Embeddings(test_settings)
        texts = ["Test sentence one", "Test sentence two", "Test sentence three"]

        result = embeddings.embed_texts(texts)

        assert result.shape[0] == len(texts)
        assert result.shape[1] == 384  # MiniLM embedding dimension
        assert result.dtype == np.float32

    def test_embed_texts_normalized(self, test_settings):
        """Test embeddings are L2-normalized."""
        embeddings = Embeddings(test_settings)
        texts = ["Financial analysis", "Stock market trends"]

        result = embeddings.embed_texts(texts)

        # Check L2 norms are close to 1.0
        norms = np.linalg.norm(result, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_embed_query_single(self, test_settings):
        """Test single query embedding."""
        embeddings = Embeddings(test_settings)
        query = "What are the risks?"

        result = embeddings.embed_query(query)

        assert result.shape == (384,)
        assert result.dtype == np.float32

        # Check normalized
        norm = np.linalg.norm(result)
        assert np.isclose(norm, 1.0, atol=1e-5)

    def test_embed_texts_empty_list(self, test_settings):
        """Test handling of empty text list."""
        embeddings = Embeddings(test_settings)

        result = embeddings.embed_texts([])

        assert result.shape == (0, 384)

    def test_embed_texts_special_characters(self, test_settings):
        """Test embeddings with special characters."""
        embeddings = Embeddings(test_settings)
        texts = ["Price/Earnings ratio is 28.5x", "Revenue grew 15% YoY", "$100M in free cash flow"]

        result = embeddings.embed_texts(texts)

        assert result.shape[0] == 3
        norms = np.linalg.norm(result, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_embeddings_consistency(self, test_settings):
        """Test same text produces same embedding."""
        embeddings = Embeddings(test_settings)
        text = "Apple Inc financial report"

        result1 = embeddings.embed_query(text)
        result2 = embeddings.embed_query(text)

        assert np.allclose(result1, result2, atol=1e-6)
