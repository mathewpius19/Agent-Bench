"""Corpus endpoints: list corpora, upload documents and rebuild an index.

Uploads require X-Admin-Key. Rebuilding loads the embedding model and re-embeds
the whole corpus, so it is synchronous and serialized per process.
"""

import asyncio
import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_embedder, get_settings
from app.api.schemas import IngestRequest
from app.api.security import require_admin
from app.core.config import Settings
from app.rag.corpus import build_index, corpus_paths, list_corpora, write_documents

router = APIRouter()
_REBUILD_LOCK = threading.Lock()


@router.get("/v1/corpora")
async def get_corpora(settings: Settings = Depends(get_settings)) -> list[dict[str, Any]]:
    return list_corpora(settings.corpora_dir)


@router.post("/v1/documents/ingest", dependencies=[Depends(require_admin)])
async def ingest_documents(
    payload: IngestRequest,
    settings: Settings = Depends(get_settings),
    embedder: Any = Depends(get_embedder),
) -> dict[str, Any]:
    try:
        paths = corpus_paths(settings.corpora_dir, payload.corpus)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    documents = [(doc.filename, doc.text) for doc in payload.documents]

    def rebuild() -> dict[str, Any]:
        with _REBUILD_LOCK:
            uploaded = write_documents(paths.docs, documents, payload.replace)
            return {**build_index(paths, embedder), "uploaded": uploaded}

    try:
        return await asyncio.to_thread(rebuild)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
