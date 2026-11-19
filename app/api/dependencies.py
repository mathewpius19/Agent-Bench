"""Process-wide resources, built once and overridable in tests."""

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import Depends, HTTPException

from app.agents.baseline import EvidenceSearcher
from app.core.config import Settings
from app.llm.client import LLMClient, OllamaClient, OpenRouterClient
from app.rag.corpus import CorpusPaths, corpus_paths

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


@lru_cache(maxsize=16)
def _load_retriever(index_dir: str, generation: str, embedder: Any) -> EvidenceSearcher:
    """Cached per index generation, so a re-ingest is picked up on the next request."""
    from app.rag.index import FaissStore
    from app.rag.retriever import Retriever

    return Retriever(FaissStore.load(Path(index_dir), embedder.spec), embedder)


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
        try:
            generation = (paths.index / "CURRENT").read_text(encoding="utf-8").strip()
            return _load_retriever(str(paths.index), generation, embedder)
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
