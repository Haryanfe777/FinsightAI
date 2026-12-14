"""Semantic retriever with optional cross-encoder reranking."""

from typing import Any, Dict, List

from config.settings import Settings
from rag_engine.embeddings import Embeddings
from rag_engine.vectorstore import FaissVectorStore


class Retriever:
    """Retrieves top relevant chunks and optionally reranks using a cross-encoder."""

    def __init__(self, settings: Settings, vector_subdir: str):
        self.settings = settings
        self.embedder = Embeddings(settings)
        self.vs = FaissVectorStore(
            directory=f"{settings.vector_store_dir}/{vector_subdir}",
            dim=self.embedder.model.get_sentence_embedding_dimension(),
        )
        self._cross_encoder = None
        if settings.reranker_enabled:
            try:
                from sentence_transformers import CrossEncoder  # type: ignore

                self._cross_encoder = CrossEncoder(settings.cross_encoder_model_name)
            except Exception:
                self._cross_encoder = None

    @property
    def embeddings(self) -> Embeddings:
        """Embedding model used for queries (alias of ``embedder``)."""
        return self.embedder

    @property
    def vectorstore(self) -> FaissVectorStore:
        """Underlying FAISS store (alias of ``vs``)."""
        return self.vs

    def retrieve(
        self, query: str, top_k: int = 6, prefer_news: bool = False, prefer_market: bool = False
    ) -> List[Dict[str, Any]]:
        """Return top_k items with fields: text, metadata, score[, rerank_score].

        Applies an optional diversity heuristic to avoid returning only one section.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if self.vs.size == 0:
            return []
        qvec = self.embedder.embed_query(query)
        candidate_multiplier = 8 if (prefer_news or prefer_market) else 3
        results = self.vs.search(
            qvec,
            top_k=(
                top_k * candidate_multiplier
                if self._cross_encoder
                else top_k * max(2, candidate_multiplier // 2)
            ),
        )

        all_items: List[Dict[str, Any]] = [
            {"text": md.get("text", ""), "metadata": md, "score": float(score)}
            for md, score in results
        ]

        items = list(all_items)
        if self._cross_encoder and items:
            pairs = [[query, it["text"]] for it in items]
            scores = self._cross_encoder.predict(pairs)
            for i, s in enumerate(scores):
                items[i]["rerank_score"] = float(s)
            items.sort(key=lambda x: x.get("rerank_score", x.get("score", 0.0)), reverse=True)
            # Ensure at least one news/market if present
            picked: List[Dict[str, Any]] = []

            def pick_best_of_type(t: str) -> None:
                for it in items:
                    if (it.get("metadata") or {}).get("source_type") == t and it not in picked:
                        picked.append(it)
                        break

            if any((it.get("metadata") or {}).get("source_type") == "news" for it in items):
                pick_best_of_type("news")
            if any((it.get("metadata") or {}).get("source_type") == "market" for it in items):
                pick_best_of_type("market")
            # Diversity: pick unique sections next, then fill remainder, ensuring preferred sources included
            seen_sections = set()
            seen_types = set()
            for it in items:
                sec = (it.get("metadata") or {}).get("section")
                stype = (it.get("metadata") or {}).get("source_type")
                if it in picked:
                    continue
                if sec and sec not in seen_sections:
                    picked.append(it)
                    seen_sections.add(sec)
                    if stype:
                        seen_types.add(stype)
                if len(picked) >= top_k:
                    break

            # Ensure preferred sources included if available in candidates
            def add_first_of_type(wanted_type: str) -> None:
                if any(
                    (it.get("metadata") or {}).get("source_type") == wanted_type for it in picked
                ):
                    return
                for it in items:
                    if (it.get("metadata") or {}).get(
                        "source_type"
                    ) == wanted_type and it not in picked:
                        picked.append(it)
                        break

            if prefer_news:
                add_first_of_type("news")
            if prefer_market:
                add_first_of_type("market")
            if len(picked) < top_k:
                for it in items:
                    if it in picked:
                        continue
                    picked.append(it)
                    if len(picked) >= top_k:
                        break
            return picked[:top_k]

        items.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        # Diversity for non-reranked case
        picked: List[Dict[str, Any]] = []
        seen_sections = set()
        seen_types = set()

        # Ensure at least one news/market if present
        def pick_best_of_type_nr(t: str) -> None:
            for it in items:
                if (it.get("metadata") or {}).get("source_type") == t and it not in picked:
                    picked.append(it)
                    break

        if any((it.get("metadata") or {}).get("source_type") == "news" for it in items):
            pick_best_of_type_nr("news")
        if any((it.get("metadata") or {}).get("source_type") == "market" for it in items):
            pick_best_of_type_nr("market")
        for it in items:
            sec = (it.get("metadata") or {}).get("section")
            if sec and sec not in seen_sections:
                if it in picked:
                    continue
                picked.append(it)
                seen_sections.add(sec)
            if len(picked) >= top_k:
                break

        def add_first_of_type_nr(wanted_type: str) -> None:
            if any((it.get("metadata") or {}).get("source_type") == wanted_type for it in picked):
                return
            for it in items:
                if (it.get("metadata") or {}).get(
                    "source_type"
                ) == wanted_type and it not in picked:
                    picked.append(it)
                    break

        if prefer_news:
            add_first_of_type_nr("news")
        if prefer_market:
            add_first_of_type_nr("market")
        if len(picked) < top_k:
            for it in items:
                if it in picked:
                    continue
                picked.append(it)
                if len(picked) >= top_k:
                    break
        return picked[:top_k]
