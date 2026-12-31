"""MCP server: the accounting ledger tools and close policies over MCP.

A thin FastMCP layer over ToolRegistry. Every call goes through
`ToolRegistry.execute`, so MCP clients get exactly what the agent gets:
the same allowlist, strict argument validation, timeout, result-size cap and
read-only, parameterized SQLite access. The input and output schemas are the
registry's pydantic models, so the MCP contract cannot drift from the agent's.

Run it:
  uv run python -m app.mcp.server                                 # stdio (Claude Code)
  uv run python -m app.mcp.server --transport http --port 8765    # streamable HTTP

Every call is appended to reports/mcp/calls.jsonl (tool, arguments, status,
duration). Logs go to stderr: on stdio, stdout belongs to the protocol.
"""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.resources import TextResource
from fastmcp.tools import Tool
from fastmcp.tools.tool import ToolResult
from mcp.types import ToolAnnotations
from pydantic import PrivateAttr

from app.core.config import Settings
from app.rag.corpus import HEADER_PATTERN, corpus_paths
from app.tools.registry import TOOL_SETS, ToolContext, ToolRegistry, ToolSpec

TOOLSET = "accounting-close"
log = logging.getLogger("agentbench.mcp")

INSTRUCTIONS = """\
Read-only month-end close tools over a company general ledger (SQLite).
reconcile_cash_account and flux_analysis do all arithmetic in exact decimals;
report their figures as returned instead of recomputing them. Periods are
YYYY-MM. Policies are available as resources under agentbench://policies/."""


class RegistryTool(Tool):
    """One registry tool. Refused or failed calls become MCP tool errors."""

    _registry: ToolRegistry = PrivateAttr()
    _context: ToolContext = PrivateAttr()
    _allowed: set[str] = PrivateAttr()
    _audit_log: Path | None = PrivateAttr(default=None)

    @classmethod
    def wrap(
        cls,
        spec: ToolSpec,
        registry: ToolRegistry,
        context: ToolContext,
        allowed: set[str],
        audit_log: Path | None,
    ) -> "RegistryTool":
        tool = cls(
            name=spec.name,
            description=spec.description,
            parameters=spec.input_model.model_json_schema(),
            output_schema=spec.output_model.model_json_schema(mode="serialization"),
            annotations=ToolAnnotations(
                readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
            ),
        )
        tool._registry, tool._context, tool._allowed = registry, context, allowed
        tool._audit_log = audit_log
        return tool

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        result = await self._registry.execute(self.name, arguments, self._context, self._allowed)
        record = {
            "at": datetime.now(UTC).isoformat(),
            "tool": self.name,
            "arguments": result.arguments,
            "status": result.status,
            "error": result.error,
            "duration_ms": result.duration_ms,
        }
        log.info(json.dumps(record))
        if self._audit_log is not None:
            with self._audit_log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
        if result.status != "ok" or result.output is None:
            raise ToolError(f"{result.status}: {result.error}")
        return ToolResult(structured_content=result.output)


def build_server(settings: Settings | None = None, audit_log: Path | None = None) -> FastMCP:
    settings = settings or Settings()
    ledger = Path(settings.ledger_db)
    if not ledger.is_file():
        raise FileNotFoundError(f"ledger not found at {ledger}; run `make seed-ledger`")

    server = FastMCP("agentbench-ledger", instructions=INSTRUCTIONS)
    registry, allowed = ToolRegistry(), TOOL_SETS[TOOLSET]
    context = ToolContext(ledger_path=str(ledger))
    if audit_log is not None:
        audit_log.parent.mkdir(parents=True, exist_ok=True)
    for spec in registry.specs(allowed):
        server.add_tool(RegistryTool.wrap(spec, registry, context, allowed, audit_log))

    docs = corpus_paths(settings.corpora_dir, TOOLSET).docs
    for doc in sorted(docs.glob("*.md")):
        text = doc.read_text(encoding="utf-8")
        header = HEADER_PATTERN.match(text)
        if header is None or header["status"] != "active":
            continue  # drafts and superseded documents are not served
        server.add_resource(
            TextResource(
                uri=f"agentbench://policies/{doc.stem}",  # type: ignore[arg-type]
                name=doc.stem,
                description=text.splitlines()[0].lstrip("# ").strip(),
                mime_type="text/markdown",
                text=text,
            )
        )
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="AgentBench MCP server (ledger tools).")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--audit-log", type=Path, default=Path("reports/mcp/calls.jsonl"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")

    server = build_server(audit_log=args.audit_log)
    if args.transport == "http":
        server.run(transport="http", host=args.host, port=args.port, show_banner=False)
    else:
        server.run(show_banner=False)


if __name__ == "__main__":
    main()
