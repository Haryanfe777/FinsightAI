"""
embeddings.py — Manages text embeddings for FinSight AI.
Uses SentenceTransformers to convert text into L2-normalized vector representations.
All embeddings have unit length (L2 norm = 1.0) for cosine similarity search.
"""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

from config.settings import Settings


class Embeddings:
    """
    Handles embedding texts and queries using a SentenceTransformer model.
    All embeddings are L2-normalized for cosine similarity via inner product.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = SentenceTransformer(settings.embedding_model_name)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embeds a list of texts into a NumPy array of L2-normalized vectors.

        Returns:
            np.ndarray of shape (len(texts), embedding_dim) with dtype=float32
            Each vector has unit length (||v|| = 1.0)
        """
        if len(texts) == 0:
            dim = self.model.get_sentence_embedding_dimension()
            return np.empty((0, dim), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,  # L2-normalize for cosine similarity
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """
        Embeds a single query text into a normalized NumPy array vector.

        Returns:
            np.ndarray of shape (embedding_dim,) with dtype=float32
        """
        return self.embed_texts([text])[0]
