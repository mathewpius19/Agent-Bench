"""What every graph node can use, built once per task by the orchestrator.

Nodes get dependencies through this object instead of importing globals, so
tests can pass fakes (a fake retriever, a scripted LLM) without patching.
"""

from dataclasses import dataclass, field

from app.agents.common import EvidenceSearcher
from app.llm.client import LLMClient
from app.llm.usage import UsageTotals
from app.telemetry.tracing import Tracer
from app.tools.registry import ToolContext, ToolRegistry


@dataclass
class NodeDeps:
    retriever: EvidenceSearcher
    llm: LLMClient
    tracer: Tracer  # one per task; nodes record spans and events on it
    docs_dir: str  # corpus docs folder, for display_source()
    top_k: int = 5
    usage: UsageTotals = field(default_factory=UsageTotals)  # add every LLMResponse here
    # Tool step. tools=None means no tools for this task.
    tools: ToolRegistry | None = None
    tool_context: ToolContext = field(default_factory=ToolContext)
    allowed_tools: set[str] | None = None  # None = every registered tool
