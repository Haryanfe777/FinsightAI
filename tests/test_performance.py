"""Performance benchmarks for critical paths."""

import os
import time
from unittest.mock import patch

import numpy as np
import pytest

from etl.ingest import ingest_news_articles, ingest_sec_filings
from rag_engine.embeddings import Embeddings
from rag_engine.retriever import Retriever
from rag_engine.vectorstore import FaissVectorStore


class TestEmbeddingsPerformance:
    """Performance benchmarks for embeddings generation."""

    def test_embed_batch_speed(self, test_settings):
        """Test embedding generation speed for batch processing."""
        embeddings = Embeddings(test_settings)
        texts = [f"Sample financial document {i}. " * 50 for i in range(100)]

        start = time.time()
        result = embeddings.embed_texts(texts)
        elapsed = time.time() - start

        assert result.shape == (100, 384)
        # Should complete in reasonable time (adjust based on your hardware)
        assert elapsed < 60, f"Batch embedding took {elapsed}s, should be < 60s"

        # Calculate throughput
        throughput = len(texts) / elapsed
        print(f"\nEmbedding throughput: {throughput:.2f} texts/sec")

    def test_embed_large_text_performance(self, test_settings):
        """Test performance with very large individual documents."""
        embeddings = Embeddings(test_settings)
        large_text = "Financial data point. " * 10000  # ~200KB text

        start = time.time()
        result = embeddings.embed_query(large_text)
        elapsed = time.time() - start

        assert result.shape == (384,)
        assert elapsed < 30, f"Large text embedding took {elapsed}s, should be < 30s"
        print(f"\nLarge text embedding time: {elapsed:.3f}s")

    def test_embed_multiple_batches_consistency(self, test_settings):
        """Test embedding performance remains consistent across multiple batches."""
        embeddings = Embeddings(test_settings)
        batch_size = 50
        num_batches = 5

        embeddings.embed_texts(["warm-up"] * batch_size)  # first call pays one-off setup costs

        times = []
        for batch_num in range(num_batches):
            texts = [f"Text {batch_num}_{i}" for i in range(batch_size)]

            start = time.time()
            result = embeddings.embed_texts(texts)
            elapsed = time.time() - start

            times.append(elapsed)
            assert result.shape == (batch_size, 384)

        # No degradation: the last batch should not be much slower than a typical batch.
        # Compared with the median rather than max/min, which flakes on shared CI machines.
        median_time = float(np.median(times))
        ratio = times[-1] / median_time if median_time > 0 else 1.0
        assert ratio < 3.0, f"Performance degradation: last batch {ratio:.2f}x the median"
        print(f"\nBatch consistency - median: {median_time:.3f}s, last: {times[-1]:.3f}s")


class TestVectorStorePerformance:
    """Performance benchmarks for vector store operations."""

    def test_vectorstore_large_index_search(self, test_settings):
        """Test search performance with large index."""
        store_dir = os.path.join(test_settings.vectors_dir, "LARGE_PERF")
        store = FaissVectorStore(store_dir, dim=384)

        # Create large index
        num_vectors = 10000
        vectors = np.random.randn(num_vectors, 384).astype(np.float32)
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

        metadata = [{"id": i, "text": f"Document {i}"} for i in range(num_vectors)]

        start = time.time()
        store.add(vectors, metadata)
        store.save()
        add_time = time.time() - start

        print(f"\nAdding {num_vectors} vectors: {add_time:.3f}s")

        # Now test search performance
        query = vectors[0]
        search_times = []

        for _ in range(100):
            start = time.time()
            store.search(query, top_k=10)
            search_times.append(time.time() - start)

        avg_search_time = np.mean(search_times)
        print(f"Avg search time (top_k=10): {avg_search_time*1000:.2f}ms")

        # Search should be fast even with large index
        assert avg_search_time < 1.0, f"Search took {avg_search_time}s, should be < 1s"

    def test_vectorstore_add_performance(self, test_settings):
        """Test performance of adding vectors in batches."""
        store_dir = os.path.join(test_settings.vectors_dir, "ADD_PERF")
        store = FaissVectorStore(store_dir, dim=384)

        batch_size = 1000
        num_batches = 10
        batch_times = []

        for batch_num in range(num_batches):
            vectors = np.random.randn(batch_size, 384).astype(np.float32)
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

            metadata = [{"id": batch_num * batch_size + i} for i in range(batch_size)]

            start = time.time()
            store.add(vectors, metadata)
            batch_times.append(time.time() - start)

        avg_batch_time = np.mean(batch_times)
        print(f"\nAvg batch add time ({batch_size} vectors): {avg_batch_time:.3f}s")

        # Should maintain performance across batches
        assert np.std(batch_times) / avg_batch_time < 0.5, "High variance in batch times"


class TestRetrieverPerformance:
    """Performance benchmarks for retriever."""

    def test_retriever_latency(self, test_settings, batch_embeddings):
        """Test end-to-end retrieval latency."""
        # Setup: create and populate index
        store_dir = os.path.join(test_settings.vectors_dir, "RETRIEVER_PERF")
        store = FaissVectorStore(store_dir, dim=384)

        metadata = [
            {"id": i, "text": f"Doc {i}", "source_type": "filing"}
            for i in range(len(batch_embeddings))
        ]
        store.add(batch_embeddings, metadata)
        store.save()

        retriever = Retriever(test_settings, vector_subdir="RETRIEVER_PERF")

        # Test retrieval performance
        queries = ["What are the risks?", "How did revenue grow?", "What's the market cap?"]
        latencies = []

        for query in queries:
            start = time.time()
            retriever.retrieve(query, top_k=10)
            latencies.append(time.time() - start)

        avg_latency = np.mean(latencies)
        print(f"\nAvg retrieval latency: {avg_latency*1000:.2f}ms")

        # Retrieval should be fast
        assert avg_latency < 5.0, f"Retrieval took {avg_latency}s, should be < 5s"

    def test_retriever_scaling_with_index_size(self, test_settings):
        """Test how retrieval latency scales with index size."""
        sizes = [1000, 5000]
        latencies = {}

        for size in sizes:
            store_dir = os.path.join(test_settings.vectors_dir, f"SCALE_{size}")
            store = FaissVectorStore(store_dir, dim=384)

            vectors = np.random.randn(size, 384).astype(np.float32)
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

            metadata = [{"id": i} for i in range(size)]
            store.add(vectors, metadata)
            store.save()

            retriever = Retriever(test_settings, vector_subdir=f"SCALE_{size}")

            start = time.time()
            retriever.retrieve("test query", top_k=10)
            latencies[size] = time.time() - start

        print("\nRetrieval latency scaling:")
        for size, lat in latencies.items():
            print(f"  {size} vectors: {lat*1000:.2f}ms")


class TestIngestionPerformance:
    """Performance benchmarks for data ingestion."""

    def test_ingest_filing_throughput(self, test_settings, very_large_filing):
        """Test ingestion throughput for SEC filings."""
        filings = [very_large_filing] * 5

        start = time.time()
        result = ingest_sec_filings(test_settings, filings, "PERF_FILING")
        elapsed = time.time() - start

        chunks_per_sec = result / elapsed
        print(f"\nFiling ingestion rate: {chunks_per_sec:.2f} chunks/sec, total: {result}")

        # Should process at reasonable rate
        assert chunks_per_sec > 1, f"Ingestion too slow: {chunks_per_sec} chunks/sec"

    def test_ingest_news_throughput(self, test_settings):
        """Test ingestion throughput for news articles."""
        articles = [
            {
                "title": f"Article {i}",
                "description": f"Description for article {i}. " * 10,
                "url": f"https://news.com/article{i}",
                "published_at": "2024-01-15T14:30:00Z",
            }
            for i in range(100)
        ]

        start = time.time()
        result = ingest_news_articles(test_settings, articles, "PERF_NEWS")
        elapsed = time.time() - start

        chunks_per_sec = result / elapsed if elapsed > 0 else 0
        print(f"\nNews ingestion rate: {chunks_per_sec:.2f} chunks/sec, total: {result}")


class TestMemoryUsage:
    """Memory usage and efficiency tests."""

    def test_embedding_memory_usage(self, test_settings):
        """Test memory efficiency of embedding generation."""

        embeddings = Embeddings(test_settings)

        # Generate embeddings and track memory
        texts = [f"Financial document {i}. " * 100 for i in range(1000)]

        # This should not cause excessive memory allocation
        result = embeddings.embed_texts(texts)

        # Check result is reasonable
        assert result.shape == (1000, 384)
        assert result.nbytes / (1024 * 1024) < 1.5, "Embeddings using too much memory"
        print(f"\nEmbeddings memory: {result.nbytes / (1024 * 1024):.2f} MB")

    def test_vectorstore_memory_with_large_metadata(self, test_settings):
        """Test memory efficiency with large metadata."""
        store_dir = os.path.join(test_settings.vectors_dir, "LARGE_META")
        store = FaissVectorStore(store_dir, dim=384)

        vectors = np.random.randn(1000, 384).astype(np.float32)
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

        # Create metadata with lots of fields
        metadata = [
            {
                "id": i,
                "text": f"Document {i}: " + "word " * 100,
                "source_type": "filing",
                "section": f"Section {i % 10}",
                "filing_type": "10-K",
                "source_url": f"https://example.com/doc{i}",
                "ticker": "AAPL",
                "filed_at": "2024-01-15",
            }
            for i in range(1000)
        ]

        store.add(vectors, metadata)
        # Should complete without memory issues
        assert store.size == 1000


class TestAPIResponsePerformance:
    """Test API response performance characteristics."""

    @pytest.mark.asyncio
    async def test_ask_endpoint_response_time(self):
        """Test ask endpoint response time."""
        from fastapi.testclient import TestClient

        from api.main import app

        client = TestClient(app)

        with patch("api.main.answer_question") as mock_answer:
            mock_answer.return_value = {
                "answer": "Test answer",
                "context": [],
                "grounding_score": 0.8,
                "model_route": "NARRATIVE",
                "quantitative_metrics": {},
            }

            start = time.time()
            response = client.post(
                "/ask", json={"ticker": "AAPL", "question": "What are the risks?", "persona": "cfa"}
            )
            elapsed = time.time() - start

            assert response.status_code == 200
            print(f"\nAPI response time: {elapsed*1000:.2f}ms")


class TestConcurrentOperations:
    """Test performance with concurrent operations."""

    def test_concurrent_embedding_requests(self, test_settings):
        """Test performance with concurrent embedding requests."""
        import queue
        import threading

        embeddings = Embeddings(test_settings)
        result_queue = queue.Queue()

        def embed_task(text_id):
            texts = [f"Text {text_id}_{i}" for i in range(10)]
            try:
                result = embeddings.embed_texts(texts)
                result_queue.put((text_id, result.shape, None))
            except Exception as e:
                result_queue.put((text_id, None, e))

        threads = [threading.Thread(target=embed_task, args=(i,)) for i in range(10)]

        start = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed = time.time() - start

        # Collect results
        successes = 0
        while not result_queue.empty():
            text_id, shape, error = result_queue.get()
            if error is None:
                assert shape == (10, 384)
                successes += 1

        assert successes == 10
        print(f"\n10 concurrent embedding batches completed in {elapsed:.3f}s")


pytest.mark.slow  # Mark these tests as slow


class TestSlowOperations:
    """Tests for slow operations that should be run separately."""

    def test_full_etl_pipeline(self, test_settings, sample_filing, sample_news_article):
        """Test full ETL pipeline performance."""
        from etl.ingest import ingest_news_articles, ingest_sec_filings

        start = time.time()

        # Ingest multiple filings
        result1 = ingest_sec_filings(test_settings, [sample_filing] * 3, "FULL_ETL")
        result2 = ingest_news_articles(test_settings, [sample_news_article] * 5, "FULL_ETL")

        elapsed = time.time() - start

        total_chunks = result1 + result2
        print(f"\nFull ETL pipeline: {total_chunks} chunks in {elapsed:.3f}s")
