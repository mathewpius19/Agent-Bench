"""Read-only runbook lookup over the indexed corpus. AI-written at the learner's request."""

from pathlib import Path
from typing import Any, Protocol

from app.tools.schemas import RunbookInput, RunbookOutput, RunbookPassage


class EvidenceSearcher(Protocol):
    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]: ...


def lookup_runbook(args: RunbookInput, retriever: EvidenceSearcher) -> RunbookOutput:
    hits = retriever.search(args.query, args.top_k)
    return RunbookOutput(
        passages=[
            RunbookPassage(
                chunk_id=str(hit["chunk_id"]),
                document_id=str(hit["document_id"]),
                source=Path(str(hit["source"])).name,
                text=str(hit["text"]),
                score=round(float(hit["score"]), 4),
            )
            for hit in hits
        ]
    )
