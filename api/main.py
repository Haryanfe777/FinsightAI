"""
Enhanced FastAPI service with validation, rate limiting, monitoring, and error handling.
Production-ready version with all enterprise features.
"""

import time
from contextlib import asynccontextmanager

import structlog
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.responses import Response

from config.settings import Settings, ensure_directories
from data_pipeline.news import fetch_company_news
from data_pipeline.sec import fetch_latest_filings_text
from data_pipeline.yahoo import fetch_market_snapshot
from etl.ingest import ingest_market_snapshot, ingest_news_articles, ingest_sec_filings
from rag_engine.llm import LLMClient
from rag_engine.qa import answer_question
from utils.retry import APIRateLimitError, APITimeoutError, DataFetchError
from utils.validation import APIKeyConfig, AskRequest, IngestRequest

# Configure structured logging
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer(),
    ]
)

logger = structlog.get_logger()

# Prometheus metrics
requests_total = Counter(
    "finsightai_requests_total", "Total API requests", ["method", "endpoint", "status"]
)

request_duration = Histogram(
    "finsightai_request_duration_seconds", "Request duration in seconds", ["method", "endpoint"]
)

questions_total = Counter(
    "finsightai_questions_total", "Total questions asked", ["ticker", "persona"]
)

ingestions_total = Counter("finsightai_ingestions_total", "Total data ingestions", ["ticker"])

grounding_scores = Histogram(
    "finsightai_grounding_scores", "Distribution of grounding scores", ["persona"]
)

# Rate limiter
limiter = Limiter(key_func=get_remote_address)


# Lifespan context manager for startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle management for FastAPI app."""
    # Startup
    logger.info("starting_finsightai_api", version="0.2.0")
    settings = Settings()
    ensure_directories(settings)

    # Validate configuration
    try:
        APIKeyConfig(
            sec_api_key=settings.sec_api_key,
            google_api_key=settings.google_api_key,
            deepseek_api_key=settings.deepseek_api_key,
            newsapi_key=settings.newsapi_key,
            openai_api_key=settings.openai_api_key,
        )
        logger.info("configuration_validated")
    except Exception as e:
        logger.error("configuration_validation_failed", error=str(e))

    yield

    # Shutdown
    logger.info("shutting_down_finsightai_api")


# Initialize FastAPI app
app = FastAPI(
    title="FinSightAI API",
    version="0.2.0",
    description="Production-grade API for AI equity research analysis",
    lifespan=lifespan,
)

# Add rate limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure specific origins in production
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all requests with timing."""
    start_time = time.time()

    # Process request
    try:
        response = await call_next(request)
        duration = time.time() - start_time

        # Log request
        logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_seconds=duration,
            client_ip=get_remote_address(request),
        )

        # Record metrics
        requests_total.labels(
            method=request.method, endpoint=request.url.path, status=response.status_code
        ).inc()

        request_duration.labels(method=request.method, endpoint=request.url.path).observe(duration)

        return response

    except Exception as e:
        duration = time.time() - start_time
        logger.error(
            "request_failed",
            method=request.method,
            path=request.url.path,
            error=str(e),
            duration_seconds=duration,
        )
        raise


# Dependency for settings
def get_settings() -> Settings:
    """Dependency injection for settings."""
    return Settings()


# Health check endpoints
@app.get("/health", tags=["Health"])
def health_check():
    """Basic health check."""
    return {"status": "ok", "version": "0.2.0"}


@app.get("/health/llm", tags=["Health"])
def health_llm():
    """Check LLM provider availability."""
    providers = {}

    # Gemini
    try:
        gem = LLMClient("gemini")
        providers["gemini"] = {"available": True, "model": gem.model}
    except Exception as e:
        providers["gemini"] = {"available": False, "error": str(e)}

    # DeepSeek
    try:
        ds = LLMClient("deepseek")
        providers["deepseek"] = {"available": True, "model": ds.model}
    except Exception as e:
        providers["deepseek"] = {"available": False, "error": str(e)}

    # OpenAI
    try:
        oa = LLMClient("openai")
        providers["openai"] = {"available": True, "model": oa.model}
    except Exception as e:
        providers["openai"] = {"available": False, "error": str(e)}

    return {"status": "ok", "providers": providers}


@app.get("/metrics", tags=["Monitoring"])
def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Personas endpoint
@app.get("/personas", tags=["Configuration"])
def list_personas():
    """List available analyst personas."""
    return {
        "personas": {
            "cfa": {
                "name": "Emily Chen, CFA",
                "title": "Managing Director, Investment Bank",
                "style": "Institutional, quantitative, ratings-focused",
                "best_for": "Professional investors, detailed analysis",
            },
            "retail": {
                "name": "Alex (The Smart Investor)",
                "title": "YouTube Financial Educator",
                "style": "Conversational, educational, jargon-free",
                "best_for": "Individual investors, learning",
            },
            "skeptic": {
                "name": "Dr. Marcus Webb",
                "title": "Short-Seller & Forensic Accountant",
                "style": "Contrarian, investigative, risk-focused",
                "best_for": "Due diligence, red flag identification",
            },
            "quant": {
                "name": "Dr. Sarah Liu, PhD",
                "title": "Quantitative Strategist, Hedge Fund",
                "style": "Data-driven, statistical, emotionless",
                "best_for": "Signal-based trading, ratio analysis",
            },
            "growth": {
                "name": "Jamie Park",
                "title": "Growth Equity PM, Crossover Fund",
                "style": "Visionary, long-term, disruption-focused",
                "best_for": "High-growth stocks, 10x potential",
            },
            "value": {
                "name": "Warren Chen",
                "title": "Deep Value Investor",
                "style": "Conservative, margin-of-safety, cash-flow focused",
                "best_for": "Undervalued stocks, downside protection",
            },
        }
    }


# Data ingestion endpoint
@app.post("/ingest/{ticker}", tags=["Data"])
@limiter.limit("5/minute")  # 5 ingestions per minute per IP
async def ingest_data(
    ticker: str, request: Request, limit: int = 2, settings: Settings = Depends(get_settings)
):
    """
    Ingest SEC filings, news, and market data for a ticker.

    Rate limit: 5 requests per minute
    """
    # Validate ticker
    try:
        validated = IngestRequest(ticker=ticker, limit=limit)
        ticker = validated.ticker
    except Exception as e:
        logger.error("validation_error", ticker=ticker, error=str(e))
        raise HTTPException(status_code=422, detail=str(e))

    if not settings.sec_api_key:
        raise HTTPException(
            status_code=400, detail="SEC_API_KEY not configured. Set it in your .env file."
        )

    logger.info("ingestion_started", ticker=ticker, limit=limit)

    try:
        # Fetch SEC filings with retry
        try:
            filings = fetch_latest_filings_text(
                ticker=ticker,
                api_key=settings.sec_api_key,
                form_types=("10-Q", "10-K"),
                limit=limit,
            )
        except (DataFetchError, APITimeoutError) as e:
            logger.error("sec_fetch_failed", ticker=ticker, error=str(e))
            raise HTTPException(status_code=503, detail=f"SEC API unavailable: {e}")

        if not filings:
            raise HTTPException(status_code=404, detail=f"No filings found for {ticker}")

        total_chunks = 0

        # Ingest filings
        filings_chunks = ingest_sec_filings(settings, filings, vector_subdir=ticker)
        total_chunks += filings_chunks
        logger.info("filings_ingested", ticker=ticker, chunks=filings_chunks)

        # Ingest news (optional)
        news_chunks = 0
        if settings.newsapi_key:
            try:
                articles = fetch_company_news(
                    settings.newsapi_key, query=ticker, days=7, page_size=25
                )
                news_chunks = ingest_news_articles(settings, articles, vector_subdir=ticker)
                total_chunks += news_chunks
                logger.info("news_ingested", ticker=ticker, chunks=news_chunks)
            except Exception as e:
                logger.warning("news_ingestion_failed", ticker=ticker, error=str(e))

        # Ingest market snapshot
        market_chunks = 0
        try:
            snapshot = fetch_market_snapshot(ticker)
            if snapshot:
                market_chunks = ingest_market_snapshot(settings, snapshot, vector_subdir=ticker)
                total_chunks += market_chunks
                logger.info("market_ingested", ticker=ticker, chunks=market_chunks)
        except Exception as e:
            logger.warning("market_ingestion_failed", ticker=ticker, error=str(e))

        # Record metric
        ingestions_total.labels(ticker=ticker).inc()

        logger.info("ingestion_completed", ticker=ticker, total_chunks=total_chunks)

        return {
            "ticker": ticker,
            "chunks_indexed": total_chunks,
            "breakdown": {"filings": filings_chunks, "news": news_chunks, "market": market_chunks},
            "status": "success",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("ingestion_failed", ticker=ticker, error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


# Question answering endpoint
@app.post("/ask", tags=["Analysis"])
@limiter.limit("20/minute")  # 20 questions per minute per IP
async def ask_question(
    request: Request, req: AskRequest, settings: Settings = Depends(get_settings)
):
    """
    Ask a question about a company using RAG.

    Rate limit: 20 requests per minute
    """
    logger.info(
        "question_received",
        ticker=req.ticker,
        persona=req.persona,
        question_length=len(req.question),
    )

    start_time = time.time()

    try:
        result = answer_question(
            settings,
            vector_subdir=req.ticker,
            question=req.question,
            persona=req.persona,
            top_k=req.top_k,
        )

        duration = time.time() - start_time

        # Record metrics
        questions_total.labels(ticker=req.ticker, persona=req.persona).inc()
        grounding_scores.labels(persona=req.persona).observe(result["grounding_score"])

        logger.info(
            "question_answered",
            ticker=req.ticker,
            persona=req.persona,
            grounding_score=result["grounding_score"],
            model_route=result["model_route"],
            duration_seconds=duration,
        )

        return result

    except Exception as e:
        logger.error(
            "question_failed", ticker=req.ticker, persona=req.persona, error=str(e), exc_info=True
        )
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {str(e)}")


# Market data endpoint
@app.get("/market/{ticker}", tags=["Data"])
@limiter.limit("30/minute")
async def get_market_data(ticker: str, request: Request):
    """Get market snapshot for a ticker."""
    try:
        data = fetch_market_snapshot(ticker)
        return data
    except Exception as e:
        logger.error("market_data_failed", ticker=ticker, error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


# News endpoint
@app.get("/news/{ticker}", tags=["Data"])
@limiter.limit("30/minute")
async def get_news(ticker: str, request: Request, settings: Settings = Depends(get_settings)):
    """Get recent news for a ticker."""
    if not settings.newsapi_key:
        return {"articles": []}

    try:
        articles = fetch_company_news(settings.newsapi_key, query=ticker, days=7, page_size=20)
        return {"articles": articles}
    except Exception as e:
        logger.error("news_fetch_failed", ticker=ticker, error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


# Error handlers
@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle validation errors."""
    logger.warning("validation_error", path=request.url.path, error=str(exc))
    return JSONResponse(status_code=422, content={"detail": str(exc), "type": "validation_error"})


@app.exception_handler(DataFetchError)
async def data_fetch_error_handler(request: Request, exc: DataFetchError):
    """Handle data fetching errors."""
    logger.error("data_fetch_error", path=request.url.path, error=str(exc))
    return JSONResponse(status_code=503, content={"detail": str(exc), "type": "data_fetch_error"})


@app.exception_handler(APIRateLimitError)
async def rate_limit_error_handler(request: Request, exc: APIRateLimitError):
    """Handle API rate limit errors."""
    logger.warning("api_rate_limit", path=request.url.path, error=str(exc))
    return JSONResponse(
        status_code=429,
        content={
            "detail": "External API rate limit exceeded. Please try again later.",
            "type": "rate_limit_error",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
