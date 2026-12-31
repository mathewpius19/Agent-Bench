"""In-process agent for eval runs: the same pipeline as POST /v1/tasks, no HTTP."""

from pathlib import Path
from typing import Any

from app.agents.baseline import run_baseline_task
from app.agents.common import EvidenceSearcher
from app.agents.orchestrator import run_graph_task
from app.api.dependencies import _build_llm_client, _embedder, _load_retriever, _reranker
from app.core.config import Settings
from app.evaluation.review import AgentRun
from app.llm.client import LLMClient
from app.llm.prompts import ANSWER_PROMPT_VERSION, REWRITE_PROMPT_VERSION, TOOL_PROMPT_VERSION
from app.rag.corpus import corpus_paths
from app.telemetry.persistence import TraceStore


class BaselineAgent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        key = settings.openrouter_api_key.get_secret_value() if settings.openrouter_api_key else ""
        self.llm: LLMClient = _build_llm_client(
            settings.llm_provider,
            settings.llm_model,
            settings.llm_timeout_seconds,
            settings.ollama_base_url,
            settings.ollama_think,
            settings.openrouter_base_url,
            key,
        )
        self.traces = TraceStore(Path(settings.traces_dir))
        self._retrievers: dict[str, EvidenceSearcher] = {}

    @property
    def description(self) -> dict[str, Any]:
        return {
            "name": "baseline",
            "provider": self.settings.llm_provider,
            "model": self.llm.model,
            "prompt_version": ANSWER_PROMPT_VERSION,
            "rewrite_prompt_version": REWRITE_PROMPT_VERSION,
            "top_k": self.settings.retrieval_top_k,
            "retrieval_mode": self.settings.retrieval_mode,
            "rerank": self.settings.rerank,
        }

    def retriever(self, corpus: str) -> EvidenceSearcher:
        if corpus not in self._retrievers:
            paths = corpus_paths(self.settings.corpora_dir, corpus)
            generation = (paths.index / "CURRENT").read_text(encoding="utf-8").strip()
            local_only = self.settings.embedding_local_files_only
            self._retrievers[corpus] = _load_retriever(
                str(paths.index),
                generation,
                _embedder(local_only),
                self.settings.retrieval_mode,
                _reranker(local_only) if self.settings.rerank else None,
            )
        return self._retrievers[corpus]

    async def run(
        self,
        question: str,
        corpus: str,
        fixture: str = "baseline",
        conversation: list[dict[str, Any]] | None = None,
        carried: list[dict[str, Any]] | None = None,
    ) -> AgentRun:
        paths = corpus_paths(self.settings.corpora_dir, corpus)
        task = await run_baseline_task(
            question,
            retriever=self.retriever(corpus),
            llm=self.llm,
            top_k=self.settings.retrieval_top_k,
            timeout_seconds=self.settings.task_timeout_seconds,
            docs_dir=str(paths.docs),
            corpus=corpus,
            trace_store=self.traces,
            conversation=conversation,
        )
        return AgentRun(task, self.traces.load(task.trace_id))


class GraphAgent(BaselineAgent):
    """The LangGraph agent: retrieve -> (tools) -> synthesize -> verify, one repair."""

    @property
    def description(self) -> dict[str, Any]:
        return {
            **super().description,
            "name": "graph",
            "max_steps": self.settings.max_graph_steps,
            "max_tool_calls": self.settings.max_tool_calls,
            "tool_prompt_version": TOOL_PROMPT_VERSION,
        }

    async def run(
        self,
        question: str,
        corpus: str,
        fixture: str = "baseline",
        conversation: list[dict[str, Any]] | None = None,
        carried: list[dict[str, Any]] | None = None,
    ) -> AgentRun:
        paths = corpus_paths(self.settings.corpora_dir, corpus)
        task = await run_graph_task(
            question,
            retriever=self.retriever(corpus),
            llm=self.llm,
            top_k=self.settings.retrieval_top_k,
            timeout_seconds=self.settings.task_timeout_seconds,
            docs_dir=str(paths.docs),
            corpus=corpus,
            max_steps=self.settings.max_graph_steps,
            max_tool_calls=self.settings.max_tool_calls,
            fixture=fixture,
            ledger_path=self.settings.ledger_db,
            trace_store=self.traces,
            conversation=conversation,
            carried=carried,
        )
        return AgentRun(task, self.traces.load(task.trace_id))


AGENTS = {"baseline": BaselineAgent, "graph": GraphAgent}
