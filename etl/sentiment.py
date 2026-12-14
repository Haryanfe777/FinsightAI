"""Financial sentiment scoring with FinBERT and a simple confidence index."""

from typing import Dict, List

import numpy as np
from transformers import pipeline  # type: ignore


class SentimentAnalyzer:
    """Wraps a HF pipeline to score text tone and compute a confidence score."""

    def __init__(self, model_name: str = "yiyanghkust/finbert-tone"):
        self.pipe = pipeline(
            "text-classification",
            model=model_name,
            tokenizer=model_name,
            return_all_scores=True,
            truncation=True,
        )

    def score_texts(self, texts: List[str]) -> List[Dict[str, float]]:
        """Return list of dicts with positive/neutral/negative probabilities per text."""
        scores: List[Dict[str, float]] = []
        for t in texts:
            outputs = self.pipe(t[:2048])  # simple truncation
            # outputs: [[{label, score}, ...]]
            if not outputs:
                scores.append({"positive": 0.0, "neutral": 1.0, "negative": 0.0})
                continue
            dist = {o["label"].lower(): float(o["score"]) for o in outputs[0]}
            scores.append(
                {
                    "positive": float(dist.get("positive", 0.0)),
                    "neutral": float(dist.get("neutral", 0.0)),
                    "negative": float(dist.get("negative", 0.0)),
                }
            )
        return scores

    def company_confidence_score(self, scores: List[Dict[str, float]]) -> float:
        """Compute a 0..1 confidence index from average positive vs negative tone."""
        if not scores:
            return 0.5
        pos = np.mean([s["positive"] for s in scores])
        neg = np.mean([s["negative"] for s in scores])
        # Map to 0..1 scale: 0.5 baseline + (pos - neg)/2
        return float(np.clip(0.5 + (pos - neg) / 2.0, 0.0, 1.0))
