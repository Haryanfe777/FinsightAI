"""Tests for vector store module."""

import os

import numpy as np

from rag_engine.vectorstore import FaissVectorStore


class TestFaissVectorStore:
    """Test suite for FAISS vector store."""

    def test_vectorstore_initialization(self, test_settings):
        """Test vector store initialization."""
        store_dir = os.path.join(test_settings.vectors_dir, "TEST")
        store = FaissVectorStore(store_dir, dim=384)

        assert store.dim == 384
        assert store.directory == store_dir
        assert os.path.exists(store_dir)

    def test_add_and_search(self, test_settings, sample_embeddings):
        """Test adding embeddings and searching."""
        store_dir = os.path.join(test_settings.vectors_dir, "TEST")
        store = FaissVectorStore(store_dir, dim=384)

        metadata = [
            {"text": "First document", "id": 0},
            {"text": "Second document", "id": 1},
            {"text": "Third document", "id": 2},
        ]

        store.add(sample_embeddings, metadata)

        # Search with first embedding
        results = store.search(sample_embeddings[0], top_k=2)

        assert len(results) == 2
        assert all(isinstance(r, tuple) for r in results)
        assert all(len(r) == 2 for r in results)  # (metadata, score)

    def test_search_scores_normalized(self, test_settings, sample_embeddings):
        """Test search scores are in [0, 1] range."""
        store_dir = os.path.join(test_settings.vectors_dir, "TEST")
        store = FaissVectorStore(store_dir, dim=384)

        metadata = [{"text": f"Doc {i}", "id": i} for i in range(3)]
        store.add(sample_embeddings, metadata)

        results = store.search(sample_embeddings[0], top_k=3)

        for _meta, score in results:
            assert 0.0 <= score <= 1.0, f"Score {score} out of [0, 1] range"

    def test_search_best_match_is_self(self, test_settings, sample_embeddings):
        """Test searching with same vector returns highest score."""
        store_dir = os.path.join(test_settings.vectors_dir, "TEST")
        store = FaissVectorStore(store_dir, dim=384)

        metadata = [{"text": f"Doc {i}"} for i in range(3)]
        store.add(sample_embeddings, metadata)

        # Search with exact same vector
        results = store.search(sample_embeddings[0], top_k=3)

        # First result should have highest score (close to 1.0)
        best_match_score = results[0][1]
        assert best_match_score > 0.95  # Should be very close to 1.0

    def test_persistence(self, test_settings, sample_embeddings):
        """Test vector store persists to disk."""
        store_dir = os.path.join(test_settings.vectors_dir, "TEST")

        # Create and populate store
        store1 = FaissVectorStore(store_dir, dim=384)
        metadata = [{"text": f"Doc {i}"} for i in range(3)]
        store1.add(sample_embeddings, metadata)
        store1.save()

        # Load from disk
        store2 = FaissVectorStore(store_dir, dim=384)

        # Should be able to search
        results = store2.search(sample_embeddings[0], top_k=2)
        assert len(results) == 2

    def test_metadata_persistence(self, test_settings, sample_embeddings):
        """Test metadata is persisted correctly."""
        store_dir = os.path.join(test_settings.vectors_dir, "TEST")

        metadata = [
            {"text": "Doc 1", "source": "filing", "ticker": "AAPL"},
            {"text": "Doc 2", "source": "news", "ticker": "AAPL"},
            {"text": "Doc 3", "source": "market", "ticker": "AAPL"},
        ]

        store1 = FaissVectorStore(store_dir, dim=384)
        store1.add(sample_embeddings, metadata)

        # Reload and verify metadata
        store2 = FaissVectorStore(store_dir, dim=384)
        results = store2.search(sample_embeddings[0], top_k=3)

        retrieved_metadata = [r[0] for r in results]
        assert len(retrieved_metadata) == 3
        assert all("source" in m for m in retrieved_metadata)

    def test_empty_search(self, test_settings):
        """Test searching empty index returns empty results."""
        store_dir = os.path.join(test_settings.vectors_dir, "EMPTY")
        store = FaissVectorStore(store_dir, dim=384)

        query = np.random.randn(384).astype(np.float32)
        query = query / np.linalg.norm(query)

        results = store.search(query, top_k=5)

        assert len(results) == 0

    def test_top_k_limiting(self, test_settings, sample_embeddings):
        """Test top_k parameter limits results."""
        store_dir = os.path.join(test_settings.vectors_dir, "TEST")
        store = FaissVectorStore(store_dir, dim=384)

        # Add 10 vectors
        big_embeddings = np.random.randn(10, 384).astype(np.float32)
        big_embeddings = big_embeddings / np.linalg.norm(big_embeddings, axis=1, keepdims=True)
        metadata = [{"id": i} for i in range(10)]
        store.add(big_embeddings, metadata)

        results = store.search(big_embeddings[0], top_k=3)

        assert len(results) == 3
