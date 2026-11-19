.PHONY: setup check format test
PY_SOURCES = app/rag app/llm scripts/ingest.py scripts/search.py tests/unit tests/integration
setup:
	uv sync --locked --extra rag
check:
	uv run --locked --extra rag ruff check $(PY_SOURCES)
	uv run --locked --extra rag ruff format --check $(PY_SOURCES)
	uv run --locked --extra rag mypy app/rag app/llm scripts/ingest.py scripts/search.py
	uv run --locked --extra rag pytest tests/unit tests/integration -q
format:
	uv run --locked --extra rag ruff check --fix $(PY_SOURCES)
	uv run --locked --extra rag ruff format $(PY_SOURCES)
test:
	uv run --locked --extra rag pytest tests/unit tests/integration -q
