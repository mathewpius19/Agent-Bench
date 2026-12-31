"""Retrieve node: search the corpus once and add the hits to state["evidence"]."""

import asyncio
from typing import Any

from app.agents.common import MAX_QUERY_WORDS, RETRY_MARKER, display_source
from app.agents.deps import NodeDeps
from app.agents.graph import NodeFn
from app.agents.state import AgentState, Evidence


def make_retrieve_node(deps: NodeDeps) -> NodeFn:
    async def retrieve(state: AgentState) -> dict[str, Any]:
        """Search for state["question"] and return the evidence update.

        Rules (tests/unit/test_graph_nodes.py checks each one):
        1. Call deps.retriever.search(question, deps.top_k) through
           asyncio.to_thread (it is blocking: embeddings + FAISS). Search the text
           before RETRY_MARKER (a judge retry: the question and the judge's remarks,
           not the rejected answer), cut to MAX_QUERY_WORDS words.
        2. Wrap the search in deps.tracer.span("retrieval_started",
           "retrieval_finished", top_k=deps.top_k) and fill the yielded dict with
           chunk_ids, scores and sources (lists, in rank order). Evals read these.
        3. Convert each hit to an Evidence dict: chunk_id, document_id, text as str;
           source = display_source(hit["source"], deps.docs_dir); score rounded to 4.
        4. Return {"retrieval_done": True, "evidence": [...]}. Zero hits is not an
           error: return an empty list, still with retrieval_done True.
        5. If the search raises, return {"retrieval_done": True, "outcome": "failed",
           "error": "retrieval failed: <ExceptionType>"}. The type only: messages
           can contain query text.
        """
        try:
            with deps.tracer.span(
                "retrieval_started",
                "retrieval_finished",
                top_k=deps.top_k,
                retrieval_mode=getattr(deps.retriever, "mode", "vector"),
                rerank=getattr(deps.retriever, "reranker", None) is not None,
            ) as found:
                query = " ".join(
                    state["question"].split(RETRY_MARKER, 1)[0].split()[:MAX_QUERY_WORDS]
                )
                hits = await asyncio.to_thread(deps.retriever.search, query, deps.top_k)
                evidence: list[Evidence] = [
                    {
                        "chunk_id": str(hit["chunk_id"]),
                        "document_id": str(hit["document_id"]),
                        "source": display_source(str(hit["source"]), deps.docs_dir),
                        "text": str(hit["text"]),
                        "score": round(float(hit["score"]), 4),
                    }
                    for hit in hits
                ]
                found["chunk_ids"] = [e["chunk_id"] for e in evidence]
                found["scores"] = [e["score"] for e in evidence]
                found["sources"] = [e["source"] for e in evidence]
        except Exception as exc:
            return {
                "retrieval_done": True,
                "outcome": "failed",
                "error": f"retrieval failed: {type(exc).__name__}",
            }
        return {"retrieval_done": True, "evidence": evidence}

    return retrieve
