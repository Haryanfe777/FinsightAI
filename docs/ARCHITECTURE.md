# FinSightAI Architecture Guide

## 📁 **File Structure Overview**

```
FinSightAI/
├── api/
│   └── main.py              # FastAPI service: rate limiting, metrics, structured logging, validation
│
├── ui/
│   └── app.py               # 🎨 Streamlit UI (modern design with tabs)
│
├── config/
│   └── settings.py          # Configuration management
│
├── data_pipeline/
│   ├── sec.py               # SEC EDGAR API fetcher
│   ├── yahoo.py             # Yahoo Finance fetcher
│   └── news.py              # NewsAPI fetcher
│
├── etl/
│   ├── ingest.py            # Data ingestion pipeline
│   ├── chunking.py          # Section-aware chunking
│   ├── preprocess_text.py   # Text cleaning utilities
│   ├── sentiment.py         # Sentiment analysis (FinBERT)
│   ├── financial_metrics.py # Quantitative analysis
│   └── delta.py             # Text diff utilities
│
├── rag_engine/
│   ├── embeddings.py        # SentenceTransformer embeddings
│   ├── vectorstore.py       # FAISS vector store
│   ├── retriever.py         # Hybrid retriever with reranking
│   ├── llm.py               # Multi-LLM orchestration (Gemini, DeepSeek, OpenAI)
│   └── qa.py                # RAG pipeline with persona support
│
├── utils/
│   ├── retry.py             # Error handling & exponential backoff
│   └── validation.py        # Input validation with Pydantic
│
├── tests/
│   ├── conftest.py          # Test fixtures
│   ├── test_embeddings.py
│   ├── test_vectorstore.py
│   ├── test_retriever.py
│   ├── test_qa.py
│   └── test_api.py
│
├── .env.example             # Environment variables template
├── requirements.txt         # Python dependencies
├── pytest.ini               # Test configuration
├── Makefile                 # Development commands
├── README.md                # Main documentation
├── CHANGELOG.md             # Version history
└── docs/                    # Architecture, production, personas, embeddings, testing guides
```

---

## 🎯 **Entry Points**

| Component | File | Notes |
|-----------|------|-------|
| **API** | `api/main.py` | Rate limiting, Prometheus metrics, retry logic, structured logging, Pydantic validation |
| **UI** | `ui/app.py` | Streamlit app with tabs, sentiment charts and history |
| **Config** | `.env` | API keys; copy from `.env.example` and never commit it |
| **Tests** | `tests/*.py` | `pytest` or `make test-cov` |

---

## 🚀 **Quick Start Commands**

### **Production Setup**

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Edit .env with your API keys

# 3. Run tests to verify setup
make test-cov

# 4. Start production API
make run-api
# API available at http://localhost:8000

# 5. In another terminal, start UI
make run-ui
# UI available at http://localhost:8501
```

### **Development Workflow**

```bash
# Run tests
make test              # All tests
make test-fast         # Skip slow tests

# Format code
make format

# Run linting
make lint

# Clean generated files
make clean
```

---

## 🎨 **UI Architecture**

**Single UI:** `ui/app.py` (enhanced version with all features)

**Features:**
- ✅ Modern gradient design with custom CSS
- ✅ Multi-tab layout (Answer, Metrics, Citations, History)
- ✅ Real-time progress bars during data ingestion
- ✅ Interactive Plotly charts for sentiment analysis
- ✅ Question history with expandable items
- ✅ Export answers as text files
- ✅ Persona selector with descriptions
- ✅ Index status indicator in sidebar

**Run:**
```bash
streamlit run ui/app.py
```

---

## 🧠 **RAG Pipeline Flow**

```mermaid
graph LR
    A[User Question] --> B[Retriever]
    B --> C[FAISS Vector Search]
    C --> D[Cross-Encoder Reranking]
    D --> E[Source Diversity Filter]
    E --> F[Quantitative Analysis]
    F --> G[Sentiment Analysis]
    G --> H[LLM Routing]
    H --> I{Question Type?}
    I -->|Narrative| J[Gemini 1.5 Pro]
    I -->|Numeric| K[DeepSeek Coder]
    I -->|Hybrid| L[Both + Fusion]
    J --> M[Final Answer]
    K --> M
    L --> M
    M --> N[Grounding Score Calculation]
    N --> O[Response to User]
```

**Key Components:**
1. **Retriever** (`rag_engine/retriever.py`) - Multi-source retrieval with diversity boosting
2. **Vector Store** (`rag_engine/vectorstore.py`) - FAISS with L2-normalized embeddings
3. **LLM Orchestration** (`rag_engine/llm.py`) - Hybrid routing between providers
4. **QA Pipeline** (`rag_engine/qa.py`) - End-to-end orchestration with personas

---

## 📊 **Data Flow**

### **1. Ingestion Pipeline**

```
User Selects Ticker (e.g., AAPL)
    ↓
Fetch Data:
├── SEC EDGAR API → 10-K, 10-Q filings
├── NewsAPI → Recent news articles
└── Yahoo Finance → Market snapshot
    ↓
Clean & Chunk:
├── HTML → Plain text
├── Section-aware chunking (Risk Factors, MD&A, etc.)
└── Metadata tagging (source_type, section, URL)
    ↓
Embed:
├── SentenceTransformer (all-MiniLM-L6-v2)
└── L2-normalized vectors (384-dim)
    ↓
Index:
└── FAISS IndexFlatIP (cosine similarity)
    ↓
Save:
├── vectors/{ticker}/index.faiss
└── vectors/{ticker}/metadata.jsonl
```

### **2. Question Answering Pipeline**

```
User Asks Question
    ↓
Embed Query → L2-normalized vector
    ↓
FAISS Search → Top-k similar chunks (k=10-20)
    ↓
Optional Rerank → Cross-encoder scores
    ↓
Diversity Filter:
├── Ensure filing + news + market
└── Unique sections within filings
    ↓
Quantitative Analysis → Extract metrics
    ↓
Sentiment Analysis → FinBERT scores
    ↓
Build Prompt:
├── Structured context (by source type)
├── Quantitative summary
├── Sentiment note
└── Persona instructions
    ↓
LLM Generation → Route to best model
    ↓
Calculate Grounding Score → [0, 1] range
    ↓
Return:
├── Answer (text)
├── Context (sources with scores)
├── Grounding score
├── Model route
└── Quantitative metrics
```

---

## 🔑 **Environment Variables**

**Required:**
```bash
# At least ONE LLM provider is required
GOOGLE_API_KEY=your_gemini_key          # For Gemini 1.5 Pro
# OR
DEEPSEEK_API_KEY=your_deepseek_key      # For DeepSeek Coder
# OR
OPENAI_API_KEY=your_openai_key          # For GPT-4

# SEC filings (required for ingestion)
SEC_API_KEY=your_sec_api_key            # From sec-api.io
```

**Optional (recommended):**
```bash
NEWSAPI_API_KEY=your_newsapi_key        # From newsapi.org
```

---

## 🧪 **Testing Strategy**

**Test Coverage:** 80%+ (configured in `pytest.ini`)

**Test Types:**
- **Unit Tests** - Individual component testing
- **Integration Tests** - Multi-component workflows
- **API Tests** - Endpoint validation with mocking

**Running Tests:**
```bash
# All tests with coverage report
pytest tests/ -v --cov=. --cov-report=html

# Specific test file
pytest tests/test_retriever.py -v

# With markers
pytest -m "unit" -v        # Unit tests only
pytest -m "not slow" -v    # Skip slow tests
```

**Viewing Coverage:**
Open `htmlcov/index.html` after running `make test-cov`

---

## 📈 **Monitoring & Observability**

### **Metrics Endpoint**
`GET /metrics` (Prometheus format)

**Key Metrics:**
- Request rate by endpoint
- Request duration (p50, p95, p99)
- Grounding score distribution
- Questions per ticker/persona
- Error rate

### **Structured Logs**
JSON format with:
- `event` - Action name
- `timestamp` - ISO 8601
- `level` - INFO/WARNING/ERROR
- `ticker`, `persona`, `grounding_score` - Contextual data

### **Health Checks**
- `GET /health` - Basic liveness check
- `GET /health/llm` - LLM provider availability

---

## 🔐 **Security Best Practices**

1. **Never commit `.env` file** - Use `.env.example` as template
2. **Rotate API keys regularly** - Set expiration dates
3. **Use rate limiting** - Already configured in production API
4. **Validate all inputs** - Pydantic models prevent injection
5. **Monitor for abuse** - Check `/metrics` for anomalies

---

## 🚢 **Deployment Options**

### **Option 1: Direct with Uvicorn**
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### **Option 2: Gunicorn (Production)**
```bash
gunicorn api.main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000
```

### **Option 3: Docker (Future)**
See `docs/PRODUCTION_GUIDE.md` for Docker configuration.

---

## 📚 **Documentation Index**

| Document | Purpose |
|----------|---------|
| `README.md` | Main project overview |
| `docs/ARCHITECTURE.md` | This document |
| `docs/PRODUCTION_GUIDE.md` | Production deployment guide |
| `docs/ENHANCEMENTS.md` | RAG intelligence features |
| `docs/PERSONAS_GUIDE.md` | Analyst personas documentation |
| `docs/NORMALIZED_EMBEDDINGS.md` | Embedding normalization details |
| `docs/TESTING.md` | Test suite and coverage |
| `CHANGELOG.md` | Version history |

---

## ❓ **FAQ**

**Q: Do I need both Gemini AND DeepSeek?**
A: No, at least ONE LLM provider is required. The system will use whichever is configured.

**Q: How do I add a new data source?**
A: 1) Create fetcher in `data_pipeline/`, 2) Add ingest function in `etl/ingest.py`, 3) Call in API/UI.

---

## 🎓 **Summary**

**Use These Files:**
- `api/main.py`: API service
- `ui/app.py`: Streamlit UI
- `.env`: your API keys

**Run This:**
```bash
make run-api  # Terminal 1
make run-ui   # Terminal 2
```
