"""MCP server over the real protocol (FastMCP in-memory client)."""

import json
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from app.core.config import Settings
from app.mcp.server import build_server
from app.tools.ledger_seed import build_ledger
from app.tools.registry import TOOL_SETS

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def ledger(tmp_path_factory: pytest.TempPathFactory) -> str:
    return str(build_ledger(tmp_path_factory.mktemp("ledger") / "ledger.sqlite"))


@pytest.fixture
def client(ledger: str, tmp_path: Path) -> Client:  # type: ignore[type-arg]
    settings = Settings(ledger_db=ledger, corpora_dir=str(ROOT / "data" / "corpora"))
    return Client(build_server(settings, audit_log=tmp_path / "calls.jsonl"))


async def test_lists_exactly_the_accounting_tools_as_read_only(client: Client) -> None:  # type: ignore[type-arg]
    async with client:
        tools = {t.name: t for t in await client.list_tools()}
    assert set(tools) == TOOL_SETS["accounting-close"]
    recon = tools["reconcile_cash_account"]
    assert recon.annotations is not None and recon.annotations.readOnlyHint is True
    assert set(recon.inputSchema["required"]) == {"account", "period"}
    assert recon.inputSchema.get("additionalProperties") is False
    assert recon.outputSchema is not None


async def test_reconcile_returns_the_ledger_figures(client: Client) -> None:  # type: ignore[type-arg]
    async with client:
        result = await client.call_tool(
            "reconcile_cash_account", {"account": "1010", "period": "2026-11"}
        )
    data = result.structured_content
    assert data is not None
    assert data["status"] == "unreconciled"
    assert data["unexplained_difference"] == "-310.00"
    assert json.loads(result.content[0].text)["status"] == "unreconciled"  # type: ignore[union-attr]


async def test_flux_through_mcp(client: Client) -> None:  # type: ignore[type-arg]
    async with client:
        result = await client.call_tool("flux_analysis", {"account": "6200", "period": "2026-11"})
    assert result.structured_content is not None
    assert result.structured_content["requires_explanation"] is True
    assert result.structured_content["change_amount"] == "9000.00"


@pytest.mark.parametrize(
    "arguments",
    [
        {"account": "1010; DROP TABLE gl_entries", "period": "2026-11"},
        {"account": "1010", "period": "Nov 2026"},
        {"account": "1010", "period": "2026-11", "sql": "SELECT 1"},
    ],
)
async def test_bad_arguments_are_refused(client: Client, arguments: dict[str, str]) -> None:  # type: ignore[type-arg]
    async with client:
        with pytest.raises(ToolError, match="invalid_arguments"):
            await client.call_tool("reconcile_cash_account", arguments)


async def test_tools_outside_the_allowlist_are_not_exposed(client: Client) -> None:  # type: ignore[type-arg]
    async with client:
        with pytest.raises(ToolError):
            await client.call_tool("mock_service_metrics", {"service": "payments"})


async def test_unknown_account_is_a_tool_error(client: Client) -> None:  # type: ignore[type-arg]
    async with client:
        with pytest.raises(ToolError, match="unknown account"):
            await client.call_tool(
                "reconcile_cash_account", {"account": "9999", "period": "2026-11"}
            )


async def test_every_call_is_audited(client: Client, tmp_path: Path) -> None:  # type: ignore[type-arg]
    async with client:
        await client.call_tool("reconcile_cash_account", {"account": "1010", "period": "2026-10"})
        with pytest.raises(ToolError):
            await client.call_tool("reconcile_cash_account", {"account": "1010", "period": "x"})
    lines = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [(line["tool"], line["status"]) for line in lines] == [
        ("reconcile_cash_account", "ok"),
        ("reconcile_cash_account", "invalid_arguments"),
    ]


async def test_policies_are_resources(client: Client) -> None:  # type: ignore[type-arg]
    async with client:
        uris = {str(r.uri) for r in await client.list_resources()}
        assert not [u for u in uris if u.endswith(("policy-2023", "policy-2024", "draft-v4"))]
        policy = await client.read_resource("agentbench://policies/cash-reconciliation-policy")
    assert "agentbench://policies/ap-inbox-memo" in uris
    assert "60 days" in policy[0].text  # type: ignore[union-attr]


def test_missing_ledger_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="seed-ledger"):
        build_server(Settings(ledger_db=str(tmp_path / "none.sqlite")))
