# FinSightAI Makefile
# Quick commands for development, testing, and deployment

.PHONY: help install test test-cov test-fast test-perf test-errors test-all lint format clean run-api run-ui run-ui-enhanced

help:
	@echo "FinSightAI Development Commands"
	@echo "================================"
	@echo ""
	@echo "Installation & Dependencies:"
	@echo "  install          Install dependencies"
	@echo ""
	@echo "Testing:"
	@echo "  test             Run unit tests (quick)"
	@echo "  test-cov         Run tests with coverage report (80% required)"
	@echo "  test-fast        Run fast tests only (exclude slow tests)"
	@echo "  test-errors      Run error handling and edge case tests"
	@echo "  test-perf        Run performance benchmarks"
	@echo "  test-all         Run full test suite (including slow tests)"
	@echo ""
	@echo "Code Quality:"
	@echo "  lint             Run linting checks (pylint)"
	@echo "  format           Format code with black"
	@echo ""
	@echo "Deployment:"
	@echo "  clean            Clean generated files and caches"
	@echo "  run-api          Run FastAPI server (development)"
	@echo "  run-api-enhanced Run enhanced FastAPI server (production)"
	@echo "  run-ui           Run basic Streamlit UI"
	@echo "  run-ui-enhanced  Run enhanced Streamlit UI"

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ --cov=. --cov-report=html --cov-report=term-missing:skip-covered --cov-fail-under=80 -v

test-fast:
	pytest tests/ -m "not slow" -v --tb=short

test-errors:
	pytest tests/test_error_handling.py -v --tb=short

test-perf:
	pytest tests/test_performance.py -v --tb=short

test-all:
	pytest tests/ -v --tb=short --cov=. --cov-report=html --cov-report=term-missing:skip-covered

lint:
	@echo "Running linting checks..."
	@python -m pylint config/ data_pipeline/ etl/ rag_engine/ utils/ api/ ui/ || true

format:
	@echo "Formatting code with black..."
	@black config/ data_pipeline/ etl/ rag_engine/ utils/ api/ ui/ tests/

clean:
	@echo "Cleaning generated files..."
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@rm -rf htmlcov/ .coverage .coverage.*

run-api:
	uvicorn api.main:app --reload --port 8000

run-api-enhanced:
	uvicorn api.main:app --reload --port 8000 --env-file .env

run-ui:
	streamlit run ui/app.py

run-ui-enhanced:
	streamlit run ui/app.py

# Docker commands (if needed in future)
docker-build:
	docker build -t finsightai:latest .

docker-run:
	docker run -p 8000:8000 -p 8501:8501 --env-file .env finsightai:latest

