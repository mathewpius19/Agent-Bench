"""What every graph node can use, built once per task by the orchestrator. AI-written plumbing.

Nodes get dependencies through this object instead of importing globals, so
tests can pass fakes (a fake retriever, a scripted LLM) without patching.
"""

from dataclasses import dataclass, field

from app.agents.common import EvidenceSearcher
from app.llm.client import LLMClient
from app.llm.usage import UsageTotals
from app.telemetry.tracing import Tracer


@dataclass
class NodeDeps:
    retriever: EvidenceSearcher
    llm: LLMClient
    tracer: Tracer  # one per task; nodes record spans and events on it
    docs_dir: str  # corpus docs folder, for display_source()
    top_k: int = 5
    usage: UsageTotals = field(default_factory=UsageTotals)  # add every LLMResponse here
