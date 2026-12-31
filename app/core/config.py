"""Application settings, loaded only from the server's environment. Never from a browser.

Sources, highest priority first:
1. Environment variables (e.g. Cloud Run `--set-secrets ADMIN_API_KEY=admin-key:latest`).
2. `.env` in the working directory (local development only; git-ignored).
3. Files in SECRETS_DIR, one per setting, named like the field: `admin_api_key`,
   `openrouter_api_key`. This is the form Secret Manager volume mounts, Vault Agent
   templates, Kubernetes and Docker secrets produce, so any vault works unchanged.
"""

import os
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", secrets_dir=os.environ.get("SECRETS_DIR") or None
    )
    app_env: str = "development"
    log_level: str = "INFO"
    # Each corpus lives in <corpora_dir>/<name>/{docs,index}.
    corpora_dir: str = "./data/corpora"
    default_corpus: str = "engineering-docs"
    rulepacks_dir: str = "./data/rulepacks"
    traces_dir: str = "./reports/traces"
    ledger_db: str = "./data/ledger/ledger.sqlite"  # build with `make seed-ledger`
    # For machine clients (CLI, CI, scripts) on admin routes, sent as X-Admin-Key.
    # Unset means only trusted local callers (below) can use admin routes.
    admin_api_key: SecretStr | None = None
    # Treat requests from this machine (127.0.0.1 / ::1) as the admin, so the local
    # UI needs no credential. Never enable where a proxy on the same host forwards
    # outside traffic. Deployed, put an identity proxy (e.g. IAP) in front instead.
    trust_loopback: bool = False
    # Which agent serves POST /v1/tasks when the request does not choose. "baseline"
    # (plain RAG) stays available as the control group for comparisons.
    task_agent: Literal["baseline", "graph"] = "graph"
    max_graph_steps: int = 8
    max_tool_calls: int = 4
    task_timeout_seconds: float = 60
    # Questions per conversation (session_id). Follow-ups are rewritten with the
    # earlier turns as context, so the cap keeps that context small.
    session_max_questions: int = 5

    # Retrieval
    retrieval_top_k: int = 5
    # "vector" searches by meaning. "hybrid" adds keyword search (BM25), so exact codes
    # and terms are found too. Read at startup: restart the server to change it.
    retrieval_mode: Literal["vector", "hybrid"] = "hybrid"
    # Reorder the candidates with a local cross-encoder before the top_k cut. Finds more
    # of the right passages; adds about 0.2 s per search on a laptop CPU.
    rerank: bool = True
    embedding_local_files_only: bool = False

    # Model provider: "ollama" for local development, "openrouter" for hosted use.
    llm_provider: Literal["unconfigured", "ollama", "openrouter"] = "unconfigured"
    llm_model: str = ""
    llm_timeout_seconds: float = 50
    ollama_base_url: str = "http://localhost:11434"
    # qwen3:4b answered 4/4 demo questions correctly with thinking on, but returned
    # empty or wrong answers with it off. Costs ~8-12s per answer locally.
    ollama_think: bool | None = True
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: SecretStr | None = None

    # LLM judge for evals (scripts/run_evals.py --judge). Same provider as the agent.
    # A different model family from llm_model, so the agent does not grade itself.
    judge_model: str = "anthropic/claude-haiku-5.5"
    judge_min_groundedness: float = 0.8
    judge_guides_dir: str = "./judge_guides"  # <team>/team.md, team = corpus name
