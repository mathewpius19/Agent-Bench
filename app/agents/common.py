"""Helpers shared by the baseline and the graph nodes. AI-written plumbing."""

import json
import re
from pathlib import Path
from typing import Any, Protocol

NO_EVIDENCE_ANSWER = "The indexed documents contain no passages relevant to this question."

# A document can mark itself superseded with a header line like
# "Status: superseded by the payments service document". Matched per chunk text.
SUPERSEDED_PATTERN = re.compile(r"^\s*status:\s*superseded\b", re.IGNORECASE | re.MULTILINE)


def is_superseded(text: str) -> bool:
    return SUPERSEDED_PATTERN.search(text) is not None


class EvidenceSearcher(Protocol):
    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]: ...


def display_source(source: str, docs_dir: str) -> str:
    """Path relative to the corpus root; never expose absolute host paths."""
    try:
        return Path(source).resolve().relative_to(Path(docs_dir).resolve()).as_posix()
    except ValueError:
        return Path(source).name


def alias_evidence(hits: list[Any]) -> dict[str, Any]:
    """Short IDs for the prompt. Real chunk IDs are ~150 characters, which small
    models copy unreliably; aliases map back to the retrieved chunk."""
    return {f"chunk-{i}": hit for i, hit in enumerate(hits, 1)}


def tool_result_evidence(call: dict[str, Any], number: int) -> dict[str, Any]:
    """One successful tool result as an evidence item. AI-written.

    Added to state["evidence"] by the tool node, so the answer can cite a tool
    result like any passage, and numbers_traceable counts its numbers. `number`
    is the call's 1-based position, which keeps IDs unique and stable:
    "tool-call-1:mock_service_metrics".
    """
    name = str(call["tool"])
    record = {"tool": name, "arguments": call.get("arguments"), "output": call.get("output")}
    return {
        "chunk_id": f"tool-call-{number}:{name}",
        "document_id": f"tool:{name}",
        "source": f"tool:{name}",
        "text": "Tool result: " + json.dumps(record, sort_keys=True, ensure_ascii=False),
        "score": 1.0,
    }
