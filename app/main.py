"""FastAPI application: health checks and versioned routes."""

from fastapi import Depends, FastAPI

from app.api import routes_evals, routes_ingest, routes_rulepacks, routes_tasks, routes_traces
from app.api.dependencies import (
    RetrieverFactory,
    get_llm_client,
    get_retriever_factory,
    get_settings,
)
from app.core.config import Settings
from app.llm.client import LLMClient

app = FastAPI(
    title="AgentBench",
    version="0.1.0",
    description="Domain-independent agent evaluation platform",
)
app.include_router(routes_tasks.router)
app.include_router(routes_ingest.router)
app.include_router(routes_rulepacks.router)
app.include_router(routes_evals.router)
app.include_router(routes_traces.router)


@app.get("/healthz", tags=["health"])
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz", tags=["health"])
def readyz(
    retrievers: RetrieverFactory = Depends(get_retriever_factory),
    llm: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
) -> dict[str, str]:
    """Default corpus index loads and a provider is configured. Does not call the model."""
    retrievers(settings.default_corpus)
    return {"status": "ready", "model": llm.model, "default_corpus": settings.default_corpus}
