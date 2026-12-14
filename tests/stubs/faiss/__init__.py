"""Lightweight pure-Python fallback for faiss used in tests and local runs.

This implements a minimal subset of the FAISS API used by the project:
- IndexFlatIP with add/search
- read_index / write_index helpers that persist vectors with numpy

This stub is intentionally small and not a replacement for real FAISS.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np


class IndexFlatIP:
    def __init__(self, dim: int):
        self.dim = dim
        self.vectors = np.empty((0, dim), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"Incorrect vector dimension: expected {self.dim}, got {vectors.shape[1]}"
            )
        self.vectors = np.vstack([self.vectors, vectors])

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        if queries.shape[1] != self.dim:
            raise ValueError(
                f"Incorrect query dimension: expected {self.dim}, got {queries.shape[1]}"
            )

        if self.vectors.shape[0] == 0:
            # empty index: return -1 for indices and very low scores
            idxs = -np.ones((queries.shape[0], k), dtype=np.int64)
            scores = -np.ones((queries.shape[0], k), dtype=np.float32)
            return scores, idxs

        # Cosine similarity / inner product search (IndexFlatIP uses inner product)
        # Compute scores = queries @ vectors.T
        scores = queries.dot(self.vectors.T)
        # For each query, pick top-k
        if k >= scores.shape[1]:
            idxs = np.argsort(-scores, axis=1)
            top_idxs = idxs
        else:
            top_idxs = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            # sort top-k results
            row_indices = np.arange(scores.shape[0])[:, None]
            top_scores = scores[row_indices, top_idxs]
            order = np.argsort(-top_scores, axis=1)
            top_idxs = top_idxs[row_indices, order]

        top_scores = np.take_along_axis(scores, top_idxs, axis=1)
        return top_scores.astype(np.float32), top_idxs.astype(np.int64)

    @property
    def ntotal(self) -> int:
        return int(self.vectors.shape[0])


def write_index(index: IndexFlatIP, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, vectors=index.vectors, dim=index.dim)


def read_index(path: str) -> IndexFlatIP:
    data = np.load(path, allow_pickle=True)
    dim = int(data["dim"])
    idx = IndexFlatIP(dim)
    vecs = data.get("vectors")
    if vecs is not None:
        idx.vectors = np.asarray(vecs, dtype=np.float32)
    return idx


# expose names expected by code
__all__ = ["IndexFlatIP", "write_index", "read_index"]
