"""Read-only ledger browsing for the UI. AI-written.

Queries go through ToolRegistry.execute with the accounting allowlist, so the UI
sees exactly what the agent and MCP clients see: validated arguments, read-only
SQLite, computed figures. No authentication, like /v1/tasks (which can return
the same tool outputs): bind to loopback locally.
"""

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.dependencies import get_settings
from app.core.config import Settings
from app.tools import ledger
from app.tools.registry import TOOL_SETS, ToolContext, ToolRegistry

router = APIRouter()
REGISTRY = ToolRegistry()
VIEWS = {
    "reconcile": "reconcile_cash_account",
    "flux": "flux_analysis",
    "entries": "get_gl_entries",
}


@router.get("/v1/ledger/accounts")
async def accounts(settings: Settings = Depends(get_settings)) -> list[dict[str, Any]]:
    try:
        return await asyncio.to_thread(ledger.list_accounts, settings.ledger_db)
    except ledger.LedgerError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/v1/ledger/{view}")
async def ledger_view(
    view: Literal["reconcile", "flux", "entries"],
    account: str,
    period: str,
    limit: int = Query(default=50, ge=1, le=50),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    arguments: dict[str, Any] = {"account": account, "period": period}
    if view == "entries":
        arguments["limit"] = limit
    result = await REGISTRY.execute(
        VIEWS[view],
        arguments,
        ToolContext(ledger_path=settings.ledger_db),
        TOOL_SETS["accounting-close"],
    )
    if result.status != "ok" or result.output is None:
        code = 422 if result.status == "invalid_arguments" else 400
        raise HTTPException(status_code=code, detail=result.error or result.status)
    return result.output
