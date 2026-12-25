.PHONY: setup check format test ingest serve acceptance seed-ledger mcp mcp-http web web-dev
PY_SOURCES = app scripts/ingest.py scripts/search.py scripts/retrieval_eval.py scripts/search_latency.py scripts/rulepack.py scripts/seed_ledger.py tests
MYPY_SOURCES = app/mcp app/rag app/llm app/agents app/api app/core app/tools app/telemetry app/evaluation app/main.py scripts/ingest.py scripts/search.py scripts/retrieval_eval.py scripts/search_latency.py scripts/rulepack.py
setup:
	uv sync --locked --extra rag
check:
	uv run --locked --extra rag ruff check $(PY_SOURCES)
	uv run --locked --extra rag ruff format --check $(PY_SOURCES)
	uv run --locked --extra rag mypy $(MYPY_SOURCES)
	uv run --locked --extra rag pytest -q
format:
	uv run --locked --extra rag ruff check --fix $(PY_SOURCES)
	uv run --locked --extra rag ruff format $(PY_SOURCES)
test:
	uv run --locked --extra rag pytest -q
ingest:
	uv run --locked --extra rag python -m scripts.ingest $(if $(CORPUS),--corpus $(CORPUS),)
serve:
	uv run --locked --extra rag uvicorn app.main:app --host 127.0.0.1 --port 8000
acceptance:
	AGENTBENCH_LIVE_LLM=1 uv run --locked --extra rag pytest -q tests/integration/test_baseline_live.py
seed-ledger:
	uv run --locked python -m scripts.seed_ledger
mcp:
	uv run --locked python -m app.mcp.server
mcp-http:
	uv run --locked python -m app.mcp.server --transport http --port 8765
web:
	cd web && npm ci && npm run build
web-dev:
	cd web && npm run dev
