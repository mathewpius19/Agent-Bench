"""Application settings loaded from environment variables and `.env`."""

from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    app_env: str = "development"
    log_level: str = "INFO"
    # Each corpus lives in <corpora_dir>/<name>/{docs,index}.
    corpora_dir: str = "./data/corpora"
    default_corpus: str = "engineering-docs"
    rulepacks_dir: str = "./data/rulepacks"
    traces_dir: str = "./reports/traces"
    ledger_db: str = "./data/ledger/ledger.sqlite"  # build with `make seed-ledger`
    # Required for upload endpoints. Unset means uploads are disabled.
    admin_api_key: SecretStr | None = None
    # Which agent serves POST /v1/tasks. Switch to "graph" once its nodes are implemented.
    task_agent: Literal["baseline", "graph"] = "baseline"
    max_graph_steps: int = 8
    max_tool_calls: int = 4
    task_timeout_seconds: float = 60

    # Retrieval
    retrieval_top_k: int = 5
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
