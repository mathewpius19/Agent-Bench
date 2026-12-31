"""Process-wide resources, built once and overridable in tests."""

import threading
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import Depends, HTTPException

from app.agents.common import EvidenceSearcher
from app.core.config import Settings
from app.llm.client import LLMClient, OllamaClient, OpenRouterClient
from app.rag.corpus import CorpusPaths, corpus_paths
from app.rag.index import IndexRebuildRequired
from app.rag.retriever import RetrievalMode

if TYPE_CHECKING:
    from app.evaluation.judges import Judge

RetrieverFactory = Callable[[str], EvidenceSearcher]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@lru_cache(maxsize=1)
def _embedder(local_files_only: bool) -> Any:
    # Heavy imports (torch, sentence-transformers) only when an index is used.
    from app.rag.embeddings import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(local_files_only=local_files_only)


def get_embedder(settings: Settings = Depends(get_settings)) -> Any:
    return _embedder(settings.embedding_local_files_only)


@lru_cache(maxsize=1)
def _reranker(local_files_only: bool) -> Any:
    from app.rag.reranker import CrossEncoderReranker

    return CrossEncoderReranker(local_files_only=local_files_only)


# Each loaded index holds a copy in memory and a running search process.
MAX_LOADED_INDEXES = 4
_loaded: dict[str, tuple[Any, Any]] = {}  # index folder -> (store, embedder), latest used last
_loaded_lock = threading.Lock()


def _load_retriever(
    index_dir: str,
    generation: str,
    embedder: Any,
    mode: RetrievalMode = "vector",
    reranker: Any = None,
) -> EvidenceSearcher:
    """Searches the current index generation. Both modes share one loaded index.

    Only the latest generation of a corpus is kept, so a re-ingest is picked up on the
    next request. A task still using the old one keeps it until it finishes; the old
    search process then closes.
    """
    from app.rag.index import FaissStore
    from app.rag.retriever import Retriever

    with _loaded_lock:
        store, used = _loaded.get(index_dir, (None, None))
        if store is None or store.generation != generation or used is not embedder:
            store = FaissStore.load(Path(index_dir), embedder.spec)
        _loaded.pop(index_dir, None)
        _loaded[index_dir] = (store, embedder)
        while len(_loaded) > MAX_LOADED_INDEXES:
            del _loaded[next(iter(_loaded))]
    return Retriever(store, embedder, reranker, mode)


def resolve_corpus(settings: Settings, name: str) -> CorpusPaths:
    try:
        paths = corpus_paths(settings.corpora_dir, name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not paths.docs.is_dir():
        raise HTTPException(status_code=404, detail=f"corpus {name!r} not found")
    return paths


def get_retriever_factory(
    settings: Settings = Depends(get_settings), embedder: Any = Depends(get_embedder)
) -> RetrieverFactory:
    """Retrievers share the same embedder as ingestion, so query and index vectors match."""

    def factory(corpus: str) -> EvidenceSearcher:
        paths = resolve_corpus(settings, corpus)
        reranker = _reranker(settings.embedding_local_files_only) if settings.rerank else None
        try:
            generation = (paths.index / "CURRENT").read_text(encoding="utf-8").strip()
            return _load_retriever(
                str(paths.index), generation, embedder, settings.retrieval_mode, reranker
            )
        except IndexRebuildRequired as exc:
            raise HTTPException(status_code=503, detail=f"corpus {corpus!r}: {exc}") from exc
        except (FileNotFoundError, ValueError, OSError, RuntimeError, ImportError) as exc:
            raise HTTPException(status_code=503, detail=f"corpus {corpus!r} not indexed") from exc

    return factory


@lru_cache(maxsize=4)
def _build_llm_client(
    provider: str,
    model: str,
    timeout: float,
    ollama_url: str,
    ollama_think: bool | None,
    openrouter_url: str,
    key: str,
) -> LLMClient:
    if provider == "ollama":
        return OllamaClient(ollama_url, model, timeout, think=ollama_think)
    if provider == "openrouter":
        return OpenRouterClient(key, model, timeout, base_url=openrouter_url)
    raise ValueError("LLM_PROVIDER is not configured")


def get_llm_client(settings: Settings = Depends(get_settings)) -> LLMClient:
    key = settings.openrouter_api_key.get_secret_value() if settings.openrouter_api_key else ""
    try:
        return _build_llm_client(
            settings.llm_provider,
            settings.llm_model,
            settings.llm_timeout_seconds,
            settings.ollama_base_url,
            settings.ollama_think,
            settings.openrouter_base_url,
            key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="llm_not_configured") from exc


JudgeFactory = Callable[[str], "Judge"]


def build_judge(
    settings: Settings,
    teams: set[str],
    model: str | None = None,
    default_if_missing: bool = False,
) -> "Judge":
    """The LLM judge for `teams` (corpus names), with each team's guide loaded now.

    A team without judge_guides/<team>/team.md raises GuideError (evals: a guide is
    deliberate), or with `default_if_missing` (live) gets the generic expectations.
    Guides are read on every call, so an approved lesson applies to the next request.
    """
    from app.evaluation.judges import Judge, load_guide

    key = settings.openrouter_api_key.get_secret_value() if settings.openrouter_api_key else ""
    llm = _build_llm_client(
        settings.llm_provider,
        model or settings.judge_model,
        settings.llm_timeout_seconds,
        settings.ollama_base_url,
        settings.ollama_think,
        settings.openrouter_base_url,
        key,
    )
    guides = {
        team: load_guide(settings.judge_guides_dir, team, default_if_missing)
        for team in sorted(teams)
    }
    return Judge(llm, guides, min_groundedness=settings.judge_min_groundedness)


def get_judge_factory(settings: Settings = Depends(get_settings)) -> JudgeFactory:
    """team -> Judge for live tasks. No guide yet -> generic expectations; no judge
    model configured -> 503."""

    def factory(team: str) -> "Judge":
        try:
            return build_judge(settings, {team}, default_if_missing=True)
        except ValueError as exc:
            raise HTTPException(status_code=503, detail="judge_not_configured") from exc

    return factory
