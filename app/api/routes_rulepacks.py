"""Rule pack endpoints: upload (YAML or JSON body), list and fetch by version."""

from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.dependencies import get_settings
from app.api.security import require_admin
from app.core.config import Settings
from app.evaluation.packs import MAX_PACK_BYTES, PackConflict, PackError, PackStore, parse_pack

router = APIRouter()


@lru_cache(maxsize=4)
def _store(root: str) -> PackStore:
    return PackStore(root)


def get_pack_store(settings: Settings = Depends(get_settings)) -> PackStore:
    return _store(settings.rulepacks_dir)


def _summary(stored: Any) -> dict[str, Any]:
    pack = stored.pack
    return {
        "ref": stored.ref,
        "pack_id": pack.pack_id,
        "version": pack.version,
        "sha256": stored.sha256,
        "domain": pack.domain,
        "categories": sorted(pack.category_defaults),
        "scenarios": [s.scenario_id for s in pack.scenarios],
    }


@router.post("/v1/rulepacks", status_code=201, dependencies=[Depends(require_admin)])
async def upload_rulepack(
    request: Request, store: PackStore = Depends(get_pack_store)
) -> dict[str, Any]:
    """Body is the pack file itself (application/yaml or application/json)."""
    body = await request.body()
    if len(body) > MAX_PACK_BYTES:
        raise HTTPException(status_code=413, detail="rule pack too large")
    try:
        stored = store.save(parse_pack(body))
    except PackError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PackConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _summary(stored)


@router.get("/v1/rulepacks")
async def list_rulepacks(store: PackStore = Depends(get_pack_store)) -> list[dict[str, Any]]:
    return store.list()


@router.get("/v1/rulepacks/{pack_id}")
async def get_latest_rulepack(
    pack_id: str, store: PackStore = Depends(get_pack_store)
) -> dict[str, Any]:
    return _fetch(store, pack_id, None)


@router.get("/v1/rulepacks/{pack_id}/{version}")
async def get_rulepack(
    pack_id: str, version: int, store: PackStore = Depends(get_pack_store)
) -> dict[str, Any]:
    return _fetch(store, pack_id, version)


def _fetch(store: PackStore, pack_id: str, version: int | None) -> dict[str, Any]:
    try:
        stored = store.get(pack_id, version)
    except PackError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {**_summary(stored), "pack": stored.pack.model_dump(mode="json", exclude_none=True)}
