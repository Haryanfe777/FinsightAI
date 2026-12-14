# Changelog

All notable changes to FinSightAI will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `eval/`: page-level retrieval evaluation on FinanceBench (127 10-K/10-Q questions; Hit@6 50.4%) and an answer-level evaluation script that needs API keys.

### Fixed
- Installation: `sec-api` was pinned to a version that does not exist on PyPI (now 1.0.36); pinned `pyarrow` so Streamlit works with the NumPy 1.26 pin.
- Vector store now rejects NaN or infinite vectors, wrong dimensions and metadata/vector count mismatches instead of indexing them silently; empty adds are a no-op; added a `size` property.
- Embedding an empty list returns a `(0, dim)` array instead of crashing downstream ingestion.
- Retriever rejects empty queries and `top_k < 1`, and returns no results for an empty index.
- `answer_question` raises on an unknown persona instead of silently using the CFA persona.
- Test fixture now isolates every test in a temporary directory (tests previously wrote FAISS indexes into the repository's `vectors/`).
- `answer_question` crashed on any context mentioning "gross margin": the keyword alternation in `extract_percentage` was not grouped, so the regex matched without capturing a number. Currency extractors could also parse a lone comma. All extractors now stay within one sentence and return nothing rather than a number from an unrelated sentence.
- Grounding score with the reranker on: cross-encoder logits were averaged and clamped, so scores were almost always 0.0 or 1.0. Logits now go through a sigmoid.
- LLM routing matched triggers as substrings ("pe" in "operating", "ratio" in "operations"), sending most questions down the numeric route. Triggers now match whole words, plurals included.
- SEC ingestion indexed the wrong filings and too little of them: unquoted `formType:10-K` also matched 8-K filings, and the code called `ExtractorApi.get_document_text`, which sec-api does not have, so only Risk Factors was ever indexed. Form types are now quoted and the key sections are extracted (10-K: Business, Risk Factors, MD&A, Market Risk, Financial Statements; 10-Q equivalents).
- Gemini never worked with the pinned `google-generativeai==0.3.2`, which does not support the `system_instruction` argument the client uses. Pinned 0.8.6 (verified against the live API). Gemini calls now also honour the temperature setting.
- When a configured provider fails at call time (quota, billing, outage), the answer is retried once with the other provider instead of coming back empty; if both fail, the user gets a clear message.
- With only a Gemini key configured, numeric questions returned "LLM provider is not available". Each route now falls back to the other configured provider.
- Stale API tests updated; the rate-limit test now asserts that the 6th `/ingest` call in a minute returns 429.

### Changed
- Coverage settings moved from `pytest.ini` (which coverage.py never reads) to `.coveragerc`. The old setup counted the test files themselves, so the reported 80.9% was inflated; application code alone was at 70.5%. New tests for the data fetchers, retry helpers and metrics extractors bring it to 81.3%, measured on application code only.
- Test-only shims for faiss, google.generativeai, slowapi, structlog and yfinance moved from the repository root (where they shadowed the real packages) to `tests/stubs/`.
- Code formatted with black and isort; flake8 clean; removed a pre-commit hook whose pinned version did not exist.
- CI: separate lint and test jobs, CPU-only torch, Hugging Face model cache.
- Documentation moved to `docs/` and updated to the current file layout.

## [0.2.0] - 2025-01-15

### Added
- **6 Analyst Personas**: CFA Analyst, Retail Investor, Bear/Skeptic, Quant/Data, Growth Investor, Value Investor
  - Each persona has unique investment philosophy, communication style, and analytical frameworks
  - API endpoint `/personas` to list all available personas with descriptions
- **Normalized Embeddings**: L2-normalized vectors for cosine similarity
  - Grounding scores now range from 0.0 (weak) to 1.0 (strong)
  - More semantically meaningful and interpretable similarity scores
- **Multi-Source RAG**: Integrated SEC filings, news articles, and market snapshots
  - Source diversity in retrieval (ensures filings + news + market data are retrieved)
  - Structured prompt building by source type
- **Sentiment Analysis Integration**: 
  - FinBERT-based sentiment scoring
  - Company Confidence Score (0-100 scale)
  - Sentiment-weighted insights in LLM responses
- **Quantitative Analysis Layer**:
  - Financial metrics extraction (revenue, margins, P/E, growth rates)
  - Market metrics (price momentum, 52-week ranges, dividend yield)
  - Derived calculations (YoY growth %, margin analysis)
- **Enhanced System Prompts**:
  - CFA-level analytical frameworks (Porter's Five Forces, SWOT, DCF thinking)
  - Multi-hop reasoning instructions (connect filings → news → market reaction)
  - Historical and comparative analysis directives
- **Enhanced Streamlit UI** (`ui/app_enhanced.py`):
  - Modern gradient design with custom CSS
  - Tabbed interface (Answer, Metrics, Sources, History)
  - Question history tracking
  - Progress bars and loading states
  - Grounding score visualizations
  - Sentiment breakdown charts (Plotly)
  - Export functionality (text format)
  - Index status indicators
- **Documentation**:
  - `ENHANCEMENTS.md`: Detailed guide to intelligence enhancements
  - `NORMALIZED_EMBEDDINGS.md`: Mathematical foundation and implementation guide
  - `PERSONAS_GUIDE.md`: Complete persona documentation with examples
  - `CRITICAL_REVIEW.md`: Comprehensive code review and improvement plan
  - `.env.example`: Environment variable template

### Changed
- **Retriever Diversity Logic**: Explicitly prioritize unique sections and source types
  - Ensures at least one "news" and one "market snapshot" item when available
  - Section-aware diversity to avoid duplicate filing sections
- **Prompt Builder**: Structured context by source type (SEC Filings, News, Market Data)
  - Added synthesis instructions for multi-source reasoning
- **Grounding Score Calculation**: Updated to use normalized [0, 1] range
  - Clearer interpretation (0.5 = moderate, 0.8+ = high confidence)
- **Chunking**: Expanded section patterns to detect more 10-K/10-Q sections
  - Added MD&A (both 10-Q and 10-K), Market Risk, Controls and Procedures
  - Handle curly apostrophes in regex patterns
- **LLM Client**: Fixed Gemini API 400 error
  - Use `system_instruction` parameter instead of `system` role in content
- **Settings**: Normalized environment variable names
  - Accept both `GOOGLE_API_KEY` and `GEMINI_API_KEY`

### Fixed
- Source diversity issue: Previously only fetched "Risk Factors" from 10-K
  - Root cause: Incomplete section detection + missing source type tagging
  - Solution: Enhanced chunking patterns + explicit source_type metadata
- Gemini API compatibility: 400 error due to invalid role usage
- Environment variable inconsistency: `NEWS_API_KEY` vs `NEWSAPI_API_KEY`
- Missing docstrings: Added comprehensive module and function documentation

## [0.1.0] - 2025-01-10

### Added
- Initial release of FinSightAI
- SEC EDGAR filing ingestion (10-Q, 10-K)
- Yahoo Finance market data integration
- NewsAPI integration
- FAISS vector store for semantic search
- Sentence Transformers embeddings
- Cross-encoder reranking
- Basic Streamlit UI
- FastAPI backend
- Hybrid LLM support (Gemini + DeepSeek routing)
- Basic persona system (CFA, Retail, Skeptic)
- Section-aware chunking for SEC filings
- RAG-based question answering
- Company Confidence Score (sentiment analysis)

### Known Issues
- No test suite
- Limited error handling
- No caching layer
- Basic UI/UX
- No observability/monitoring

---

## Future Roadmap

### v0.3.0 (Planned)
- [ ] Basic test suite (pytest)
- [ ] Error handling and retry logic (tenacity)
- [ ] Input validation (Pydantic)
- [ ] Rate limiting (slowapi)
- [ ] Structured logging (structlog)

### v0.4.0 (Planned)
- [ ] Caching layer (Redis or disk-based)
- [ ] Multi-ticker comparison
- [ ] Historical tracking (SQLite)
- [ ] Watchlist & alerts
- [ ] PDF export

### v0.5.0 (Planned)
- [ ] Async operations
- [ ] Background jobs (Celery)
- [ ] Database layer (SQLAlchemy)
- [ ] Monitoring (Prometheus/Grafana)
- [ ] Advanced UI features (React/Next.js)

### v1.0.0 (Planned)
- [ ] Production-ready with full test coverage
- [ ] Enterprise-grade error handling
- [ ] Scalable architecture
- [ ] Complete documentation
- [ ] Performance optimizations

