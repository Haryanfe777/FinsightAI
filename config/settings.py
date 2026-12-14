"""Environment-backed application settings and directory helpers."""

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    # LLM providers
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").lower()
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")

    # API keys
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    google_api_key: Optional[str] = os.getenv("GOOGLE_API_KEY") or os.getenv(
        "GOOGLE_API_KEY_GEMINI"
    )
    deepseek_api_key: Optional[str] = os.getenv("DEEPSEEK_API_KEY")
    newsapi_key: Optional[str] = os.getenv("NEWSAPI_API_KEY")
    sec_api_key: Optional[str] = os.getenv("SEC_API_KEY")

    # Embeddings / reranker
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    cross_encoder_model_name: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    reranker_enabled: bool = os.getenv("RERANKER_ENABLED", "true").lower() == "true"

    # Paths
    project_root: str = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir: str = os.getenv(
        "DATA_DIR",
        os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "data"),
    )
    raw_dir: str = os.getenv(
        "RAW_DIR",
        os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "data", "raw"),
    )
    processed_dir: str = os.getenv(
        "PROCESSED_DIR",
        os.path.join(
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "data", "processed"
        ),
    )
    vector_store_dir: str = os.getenv(
        "VECTOR_DIR",
        os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "vectors"),
    )
    cache_dir: str = os.getenv(
        "CACHE_DIR",
        os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "cache"),
    )

    # Generation settings
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    max_output_tokens: int = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "1024"))


def ensure_directories(settings: Settings) -> None:
    for path in [
        settings.data_dir,
        settings.raw_dir,
        settings.processed_dir,
        settings.vector_store_dir,
        settings.cache_dir,
    ]:
        os.makedirs(path, exist_ok=True)
