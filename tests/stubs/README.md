# Test stubs

Lightweight local shims for faiss, google.generativeai, slowapi, structlog and
yfinance. They let the test suite import the application code without the real
packages installed. They previously sat at the repository root, where they
shadowed the real installed packages; they now live here so production runs
use the real dependencies from requirements.txt. Add this directory to
PYTHONPATH only for offline test runs.
