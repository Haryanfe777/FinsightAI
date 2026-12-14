"""Input validation models using Pydantic."""

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, root_validator, validator


class TickerInput(BaseModel):
    """Validated ticker symbol input."""

    ticker: str = Field(..., min_length=1, max_length=5, description="Stock ticker symbol")

    @validator("ticker")
    def validate_ticker_format(cls, v):
        """Validate ticker is alphanumeric uppercase."""
        if not v.isalnum():
            raise ValueError("Ticker must be alphanumeric")
        return v.upper()


class QuestionInput(BaseModel):
    """Validated question input."""

    question: str = Field(
        ..., min_length=5, max_length=1000, description="Question about the company"
    )

    @validator("question")
    def validate_question_content(cls, v):
        """Validate question doesn't contain prompt injection attempts."""
        forbidden_patterns = [
            r"ignore\s+previous",
            r"system\s*:",
            r"assistant\s*:",
            r"<\|system\|>",
            r"<\|assistant\|>",
            r"###\s*instruction",
        ]

        v_lower = v.lower()
        for pattern in forbidden_patterns:
            if re.search(pattern, v_lower):
                raise ValueError(
                    "Question contains invalid content. " "Please rephrase without system commands."
                )

        return v.strip()


class AskRequest(BaseModel):
    """Validated API request for question answering."""

    ticker: str = Field(..., description="Stock ticker symbol")
    question: str = Field(..., description="Question about the company")
    persona: Optional[Literal["cfa", "retail", "skeptic", "quant", "growth", "value"]] = Field(
        default="cfa", description="Analyst persona"
    )
    top_k: Optional[int] = Field(
        default=6, ge=1, le=20, description="Number of context chunks to retrieve"
    )

    @validator("ticker")
    def validate_ticker(cls, v):
        """Validate ticker format."""
        if not v or not v.strip():
            raise ValueError("Ticker cannot be empty")
        v = v.strip().upper()
        if not v.isalnum() or len(v) > 5:
            raise ValueError("Invalid ticker format (must be 1-5 alphanumeric characters)")
        return v

    @validator("question")
    def validate_question(cls, v):
        """Validate question."""
        if not v or len(v.strip()) < 5:
            raise ValueError("Question must be at least 5 characters")
        if len(v) > 1000:
            raise ValueError("Question too long (max 1000 characters)")

        # Check for prompt injection
        forbidden = [
            "ignore previous",
            "system:",
            "assistant:",
            "<|system|>",
            "<|assistant|>",
            "### instruction",
        ]
        v_lower = v.lower()
        for pattern in forbidden:
            if pattern in v_lower:
                raise ValueError("Invalid question format")

        return v.strip()


class IngestRequest(BaseModel):
    """Validated API request for data ingestion."""

    ticker: str = Field(..., description="Stock ticker symbol")
    limit: Optional[int] = Field(
        default=2, ge=1, le=10, description="Number of recent filings to ingest"
    )

    @validator("ticker")
    def validate_ticker(cls, v):
        """Validate ticker format."""
        if not v or not v.strip():
            raise ValueError("Ticker cannot be empty")
        v = v.strip().upper()
        if not v.isalnum() or len(v) > 5:
            raise ValueError("Invalid ticker format")
        return v


class APIKeyConfig(BaseModel):
    """Validated API key configuration."""

    sec_api_key: Optional[str] = Field(None, description="SEC EDGAR API key")
    google_api_key: Optional[str] = Field(None, description="Google Gemini API key")
    deepseek_api_key: Optional[str] = Field(None, description="DeepSeek API key")
    newsapi_key: Optional[str] = Field(None, description="NewsAPI key")
    openai_api_key: Optional[str] = Field(None, description="OpenAI API key")

    @root_validator(skip_on_failure=True)
    def validate_at_least_one_llm_key(cls, values):
        """Ensure at least one LLM API key is configured."""
        llm_keys = [
            values.get("google_api_key"),
            values.get("deepseek_api_key"),
            values.get("openai_api_key"),
        ]

        if not any(llm_keys):
            raise ValueError(
                "At least one LLM API key must be configured "
                "(GOOGLE_API_KEY, DEEPSEEK_API_KEY, or OPENAI_API_KEY)"
            )

        return values

    @validator("sec_api_key")
    def validate_sec_key(cls, v):
        """Validate SEC API key format."""
        if v and len(v) < 10:
            raise ValueError("Invalid SEC API key format")
        return v


def validate_embedding_dimension(dim: int) -> int:
    """
    Validate embedding dimension.

    Args:
        dim: Embedding dimension to validate

    Returns:
        Validated dimension

    Raises:
        ValueError: If dimension is invalid
    """
    if dim <= 0:
        raise ValueError("Embedding dimension must be positive")
    if dim > 10000:
        raise ValueError("Embedding dimension too large (max 10000)")
    if dim % 2 != 0:
        raise ValueError("Embedding dimension should be even")
    return dim


def validate_chunk_size(chunk_size: int, overlap: int) -> tuple[int, int]:
    """
    Validate chunking parameters.

    Args:
        chunk_size: Size of text chunks
        overlap: Overlap between chunks

    Returns:
        Tuple of (validated_chunk_size, validated_overlap)

    Raises:
        ValueError: If parameters are invalid
    """
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")
    if chunk_size > 5000:
        raise ValueError("Chunk size too large (max 5000)")

    if overlap < 0:
        raise ValueError("Overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("Overlap must be less than chunk size")

    return chunk_size, overlap
