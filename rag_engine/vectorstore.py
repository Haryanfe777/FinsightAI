"""
vectorstore.py — FAISS-backed vector store with normalized embeddings.
Uses cosine similarity (via Inner Product on L2-normalized vectors) for semantic search.
Scores are guaranteed to be in range [0.0, 1.0] where 1.0 = perfect match.
"""

import json
import os
from typing import Any, Dict, List, Tuple

import faiss  # type: ignore
import numpy as np


class FaissVectorStore:
    """
    FAISS vector store using IndexFlatIP with L2-normalized embeddings.
    This ensures cosine similarity scores in range [-1, 1], which we map to [0, 1].
    """

    def __init__(self, directory: str, dim: int):
        self.directory = directory
        os.makedirs(directory, exist_ok=True)
        self.index_path = os.path.join(directory, "index.faiss")
        self.meta_path = os.path.join(directory, "metadata.jsonl")
        self.dim = dim

        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
        else:
            # IndexFlatIP computes inner product (dot product)
            # With normalized vectors, IP = cosine similarity
            self.index = faiss.IndexFlatIP(dim)

        self._metadata: List[Dict[str, Any]] = []
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                for line in f:
                    self._metadata.append(json.loads(line))

    def add(self, embeddings: np.ndarray, metadatas: List[Dict[str, Any]]) -> None:
        """
        Add embeddings and their metadata to the index.
        Embeddings are L2-normalized to ensure cosine similarity via inner product.
        """
        embeddings = np.asarray(embeddings)
        if embeddings.size == 0 and len(metadatas) == 0:
            return
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2-D (n, dim), got shape {embeddings.shape}")
        if embeddings.shape[1] != self.dim:
            raise ValueError(
                f"embedding dimension {embeddings.shape[1]} does not match index dimension {self.dim}"
            )
        if embeddings.shape[0] != len(metadatas):
            raise ValueError(
                f"{embeddings.shape[0]} embeddings but {len(metadatas)} metadata entries"
            )
        if not np.all(np.isfinite(embeddings)):
            raise ValueError("embeddings contain NaN or infinite values")
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        # L2-normalize embeddings for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1e-10, norms)
        embeddings = embeddings / norms

        self.index.add(embeddings)
        with open(self.meta_path, "a", encoding="utf-8") as f:
            for m in metadatas:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
                self._metadata.append(m)
        faiss.write_index(self.index, self.index_path)

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search for top_k most similar vectors using cosine similarity.

        Returns:
            List of (metadata, score) tuples where score is in [0.0, 1.0]
            - 1.0 = perfect semantic match
            - 0.5 = orthogonal (no similarity)
            - 0.0 = opposite direction (rare in practice)
        """
        if self.index.ntotal == 0 or top_k <= 0:
            return []
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)
        if query_vec.dtype != np.float32:
            query_vec = query_vec.astype(np.float32)

        # L2-normalize query vector
        norms = np.linalg.norm(query_vec, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)
        query_vec = query_vec / norms

        # FAISS IndexFlatIP returns inner product scores (cosine similarity for normalized vectors)
        # Cosine similarity range: [-1, 1]
        scores, idxs = self.index.search(query_vec, top_k)

        results: List[Tuple[Dict[str, Any], float]] = []
        for i in range(len(idxs[0])):
            index = int(idxs[0][i])
            if index < 0 or index >= len(self._metadata):
                continue

            # Map cosine similarity from [-1, 1] to [0, 1]
            # Formula: normalized_score = (cosine + 1) / 2
            cosine_sim = float(scores[0][i])
            normalized_score = (cosine_sim + 1.0) / 2.0

            # Clamp to [0, 1] to handle any floating point errors
            normalized_score = max(0.0, min(1.0, normalized_score))

            results.append((self._metadata[index], normalized_score))

        return results

    @property
    def size(self) -> int:
        """Number of vectors currently stored in the index."""
        return int(self.index.ntotal)

    def save(self) -> None:
        # Persist current index state to disk. Metadata is appended on add().
        faiss.write_index(self.index, self.index_path)
