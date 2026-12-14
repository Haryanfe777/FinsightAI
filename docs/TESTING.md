# Testing Strategy & Best Practices for FinSightAI

## Overview

FinSightAI implements a comprehensive testing strategy covering:
- **Unit Tests**: Testing individual components in isolation
- **Integration Tests**: Testing component interactions
- **Edge Case Tests**: Testing boundary conditions and error scenarios
- **Performance Tests**: Benchmarking critical paths
- **Error Handling Tests**: Ensuring graceful degradation and proper error reporting

---

## Test Coverage Goals

### Current Coverage Targets
- **Overall Coverage**: ≥80% (enforced by pytest)
- **Critical Paths**: ≥95%
  - RAG retrieval (`rag_engine/`)
  - Embeddings generation
  - API endpoints
  - Data ingestion (`etl/`)
- **Error Handling**: 100% of exception paths
- **Performance Tests**: Baseline established for all critical operations

### Modules & Coverage Targets

Only the 80% overall gate is enforced (by `pytest.ini`, locally and in CI). The per-module figures below are targets, not measured results.


| Module | Target coverage | Priority | Notes |
|--------|-------------|----------|-------|
| `rag_engine/qa.py` | 95% | Critical | Core QA logic |
| `rag_engine/retriever.py` | 95% | Critical | Retrieval is essential |
| `rag_engine/embeddings.py` | 90% | High | Embedding generation |
| `etl/ingest.py` | 85% | High | Data pipeline |
| `api/main.py` | 85% | High | API endpoints |
| `config/settings.py` | 80% | Medium | Configuration |
| `utils/` | 80% | Medium | Utilities |

---

## Test Structure

### Directory Layout
```
tests/
├── conftest.py              # Shared fixtures and configuration
├── test_api.py              # API endpoint tests
├── test_embeddings.py       # Embeddings tests
├── test_qa.py               # QA module tests
├── test_retriever.py        # Retriever tests
├── test_vectorstore.py      # Vector store tests
├── test_error_handling.py   # NEW: Edge cases and error scenarios
├── test_performance.py      # NEW: Performance benchmarks
└── __init__.py
```

### Test Categories

#### 1. Unit Tests (`test_*.py`)
Test individual functions/classes in isolation with mocked dependencies.

```python
def test_grounding_score_range(self):
    """Test grounding score is in [0, 1]."""
    chunks = [{"score": 0.9}, {"score": 0.8}]
    result = grounding_score(chunks)
    assert 0.0 <= result <= 1.0
```

#### 2. Edge Case Tests (`test_error_handling.py`)
Test boundary conditions, invalid inputs, and error scenarios.

```python
class TestEmbeddingsEdgeCases:
    def test_embed_empty_text_list(self, test_settings):
        """Test embedding empty text list."""
        embeddings = Embeddings(test_settings)
        result = embeddings.embed_texts([])
        assert result.shape == (0, 384)
```

#### 3. Error Handling Tests
Test that errors are properly caught and handled gracefully.

```python
def test_vectorstore_nan_vectors(self, test_settings):
    """Test handling of NaN in vectors."""
    with pytest.raises((ValueError, RuntimeError)):
        store.add(bad_vectors, metadata)
```

#### 4. Performance Tests (`test_performance.py`)
Benchmark critical paths to establish baseline performance.

```python
def test_embed_batch_speed(self, test_settings):
    """Test embedding generation speed."""
    embeddings = Embeddings(test_settings)
    texts = [f"Sample {i}" for i in range(100)]
    start = time.time()
    result = embeddings.embed_texts(texts)
    elapsed = time.time() - start
    assert elapsed < 60  # Baseline
```

#### 5. Integration Tests
Test interactions between components.

```python
@pytest.fixture
def populated_index(self, test_settings, sample_filing):
    """Create populated index for testing."""
    ingest_sec_filings(test_settings, [sample_filing], "TEST")
    return "TEST"

def test_retrieve_returns_results(self, test_settings, populated_index):
    """Test end-to-end retrieval."""
    retriever = Retriever(test_settings, vector_subdir=populated_index)
    results = retriever.retrieve("What are risks?", top_k=3)
    assert len(results) > 0
```

---

## Running Tests

### Run All Tests
```bash
make test
# or
pytest tests/ -v
```

### Run Tests with Coverage Report
```bash
make test-cov
# or
pytest tests/ --cov=. --cov-report=html --cov-report=term
```

### Run Specific Test File
```bash
pytest tests/test_api.py -v
```

### Run Specific Test Class
```bash
pytest tests/test_api.py::TestHealthEndpoints -v
```

### Run Specific Test
```bash
pytest tests/test_api.py::TestHealthEndpoints::test_health_endpoint -v
```

### Run Tests by Marker
```bash
# Run only performance tests
pytest tests/ -m performance -v

# Run everything except slow tests
pytest tests/ -m "not slow" -v

# Run error handling tests
pytest tests/ -m error_handling -v
```

### Run Tests in Parallel (for faster execution)
```bash
# Install pytest-xdist first
pip install pytest-xdist

# Run with 4 workers
pytest tests/ -n 4
```

### Generate HTML Coverage Report
```bash
pytest tests/ --cov=. --cov-report=html
# Open htmlcov/index.html in browser
```

---

## Test Fixtures

### Core Fixtures (in `conftest.py`)

#### Data Fixtures
```python
@pytest.fixture
def sample_filing():
    """Sample SEC filing for testing."""
    return {...}

@pytest.fixture
def sample_news_article():
    """Sample news article for testing."""
    return {...}

@pytest.fixture
def sample_market_snapshot():
    """Sample market data for testing."""
    return {...}
```

#### Edge Case Fixtures
```python
@pytest.fixture
def empty_filing():
    """Empty SEC filing for edge case testing."""
    return {...}

@pytest.fixture
def malformed_filing():
    """Malformed filing with corrupted data."""
    return {...}

@pytest.fixture
def very_large_filing():
    """Large filing for performance testing."""
    return {...}

@pytest.fixture
def special_characters_filing():
    """Filing with unicode and special characters."""
    return {...}
```

#### Environment Fixtures
```python
@pytest.fixture
def test_settings():
    """Create test settings with temporary directories."""
    # Yields isolated Settings instance
    yield settings

@pytest.fixture
def performance_test_settings(test_settings):
    """Settings optimized for performance testing."""
    settings.batch_size = 256
    settings.max_retries = 3
    return settings
```

### Using Fixtures
```python
def test_example(self, test_settings, sample_filing):
    """Test using fixtures."""
    embedder = Embeddings(test_settings)
    # test_settings and sample_filing are automatically provided
```

---

## Writing New Tests

### Test Naming Conventions
- Test files: `test_<module>.py`
- Test classes: `Test<Component><Aspect>`
- Test methods: `test_<scenario>_<expected_outcome>`

Examples:
```python
# Good
def test_grounding_score_returns_zero_for_empty_chunks(self):
def test_embeddings_normalized_have_unit_norm(self, test_settings):
def test_retriever_handles_empty_index_gracefully(self, test_settings):

# Avoid
def test_score(self):  # Too vague
def test_1(self):      # Not descriptive
```

### Checklist for New Tests
- [ ] Test has descriptive docstring
- [ ] Test is marked with appropriate decorator (`@pytest.mark.slow`, etc.)
- [ ] Test uses fixtures for common setup
- [ ] Test asserts meaningful conditions
- [ ] Test includes both success and failure cases
- [ ] Test handles edge cases when applicable
- [ ] Mock external dependencies appropriately

### Example: Adding a New Test
```python
class TestNewFeature:
    """Test new feature functionality."""
    
    def test_new_feature_basic(self, test_settings):
        """Test basic functionality of new feature."""
        # Arrange
        input_data = "test data"
        expected = "expected result"
        
        # Act
        result = new_feature(input_data, test_settings)
        
        # Assert
        assert result == expected
    
    def test_new_feature_edge_case(self, test_settings):
        """Test new feature with edge case."""
        # Arrange
        edge_case_input = None
        
        # Act & Assert
        with pytest.raises(ValueError):
            new_feature(edge_case_input, test_settings)
    
    @pytest.mark.slow
    def test_new_feature_performance(self, test_settings):
        """Test new feature performance."""
        import time
        
        # Arrange
        large_input = [...]
        
        # Act
        start = time.time()
        result = new_feature(large_input, test_settings)
        elapsed = time.time() - start
        
        # Assert
        assert elapsed < 5.0  # Should complete in < 5 seconds
```

---

## Mocking Best Practices

### When to Mock
- External APIs (LLM services, data providers)
- I/O operations (file system, network)
- Slow operations for unit tests

### When NOT to Mock
- Core business logic
- Data transformations
- In-memory operations (unless testing error paths)

### Examples

#### Mock External API
```python
with patch('api.main.answer_question') as mock_answer:
    mock_answer.return_value = {"answer": "response"}
    response = client.post("/ask", json={"ticker": "AAPL"})
    assert response.status_code == 200
```

#### Mock Partial Function
```python
with patch('etl.ingest.Embeddings') as mock_embeddings_class:
    mock_instance = MagicMock()
    mock_instance.embed_texts.return_value = np.array([...])
    mock_embeddings_class.return_value = mock_instance
    
    result = ingest_sec_filings(...)
```

#### Verify Mock Was Called
```python
mock_func.assert_called_once()
mock_func.assert_called_with(expected_args)
mock_func.assert_not_called()
```

---

## Performance Testing Guidelines

### Baseline Performance Targets

| Operation | Target | Notes |
|-----------|--------|-------|
| Embedding 100 texts | < 60s | Batch processing |
| Single embedding | < 0.3s | Large text OK |
| Vector search (1K vectors) | < 0.5s | Single query |
| Vector search (10K vectors) | < 1s | Scaling acceptable |
| Ingest 10K chunks | < 30s | Including embedding |
| API response (ask) | < 5s | End-to-end |
| Concurrent embeddings (10x) | Linear scaling | Should maintain throughput |

### Running Performance Tests
```bash
# Run all performance tests
pytest tests/test_performance.py -v

# Run with timing information
pytest tests/test_performance.py -v --durations=10

# Profile with pytest-benchmark
pip install pytest-benchmark
pytest tests/test_performance.py --benchmark-only
```

---

## Continuous Integration

### Pre-commit Checks
Add to `.git/hooks/pre-commit`:
```bash
#!/bin/bash
pytest tests/ -m "not slow" --cov=. --cov-fail-under=80
```

### CI/CD Pipeline (GitHub Actions)
```yaml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run tests
        run: pytest tests/ --cov=. --cov-fail-under=80
      - name: Upload coverage
        uses: codecov/codecov-action@v2
```

---

## Debugging Tests

### Verbose Output
```bash
pytest tests/test_api.py::TestAskEndpoint::test_ask_endpoint_success -vv
```

### Show Print Statements
```bash
pytest tests/ -s
```

### Stop on First Failure
```bash
pytest tests/ -x
```

### Enter Debugger on Failure
```bash
pytest tests/ --pdb
```

### Generate Test Report
```bash
pytest tests/ --html=report.html
```

---

## Common Issues & Solutions

### Issue: Import Errors in Tests
**Solution**: Ensure project root is in `sys.path` (done in `conftest.py`)

### Issue: Fixture Scope Problems
**Solution**: Use appropriate scope (`function`, `class`, `module`, `session`)
```python
@pytest.fixture(scope="module")
def expensive_fixture():
    # Initialized once per module
    pass
```

### Issue: Flaky Tests (Intermittent Failures)
**Solution**: 
- Add retries: `@pytest.mark.flaky(reruns=3)`
- Use timeouts: `@pytest.mark.timeout(30)`
- Isolate test state better

### Issue: Test Timeout
**Solution**: Mark as slow and skip during quick runs
```python
@pytest.mark.slow
def test_long_running():
    pass

# Run without slow tests
pytest tests/ -m "not slow"
```

---

## Test Maintenance

### Code Review Checklist for Tests
- [ ] Tests are isolated and independent
- [ ] No hard-coded file paths or credentials
- [ ] Cleanup is handled (temp files, resources)
- [ ] Mock objects are properly configured
- [ ] Assertions are specific and meaningful
- [ ] Test names clearly describe what's tested
- [ ] Both success and failure cases covered

### Updating Tests
When modifying code:
1. Run affected tests: `pytest tests/test_module.py`
2. Run full suite: `pytest tests/`
3. Check coverage didn't decrease: `--cov-fail-under=80`
4. Update fixtures if data structures change

---

## Resources

- [Pytest Documentation](https://docs.pytest.org/)
- [Testing Best Practices](https://testdriven.io/)
- [Mocking with unittest.mock](https://docs.python.org/3/library/unittest.mock.html)
- [FastAPI Testing](https://fastapi.tiangolo.com/advanced/testing-events/)

---

## Contact & Questions

For questions about testing strategy, open an issue or contact the development team.
