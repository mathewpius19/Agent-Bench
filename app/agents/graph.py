"""Wire the nodes into a LangGraph StateGraph.

Learner-owned. `GraphNodes` is an AI-written contract; `build_graph` is yours.

Shape (hub and spoke): every worker node returns to the supervisor, and the
supervisor's `route` decides where to go next.

    START -> supervisor --route--> retrieve   --+
                        |--------> tools      --+
                        |--------> synthesize --+--> supervisor
                        |--------> verify     --+
                        +--------> finish -> END
"""

from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any, Protocol

from langgraph.graph import END, START, StateGraph

from app.agents.state import AgentState
from app.agents.supervisor import supervisor_node


class NodeFn(Protocol):
    """An async node. The parameter must be named `state`: LangGraph's types require it."""

    def __call__(self, state: AgentState) -> Awaitable[dict[str, Any]]: ...


@dataclass(frozen=True)
class GraphNodes:
    """The worker nodes. Tests pass fakes; app/agents/orchestrator.py passes real ones."""

    retrieve: NodeFn
    tools: NodeFn
    synthesize: NodeFn
    verify: NodeFn
    finish: NodeFn


def build_graph(nodes: GraphNodes) -> Any:
    """Return a compiled graph (the result of StateGraph(...).compile()).

    Steps:
    1. StateGraph(AgentState)
    2. add_node("supervisor", supervisor_node) and one add_node per GraphNodes field,
       using the field name as the node name.
    3. add_edge(START, "supervisor")
    4. add_conditional_edges("supervisor", <fn reading state["route"]>,
       {"retrieve": "retrieve", ..., "finish": "finish"})
    5. add_edge(<each worker except finish>, "supervisor")
    6. add_edge("finish", END)
    7. return graph.compile()
    """

    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("retrieve", nodes.retrieve)
    g.add_node("tools", nodes.tools)
    g.add_node("synthesize", nodes.synthesize)
    g.add_node("verify", nodes.verify)
    g.add_node("finish", nodes.finish)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        lambda s: s["route"],
        {
            "retrieve": "retrieve",
            "tools": "tools",
            "synthesize": "synthesize",
            "verify": "verify",
            "finish": "finish",
        },
    )
    g.add_edge("retrieve", "supervisor")
    g.add_edge("tools", "supervisor")
    g.add_edge("synthesize", "supervisor")
    g.add_edge("verify", "supervisor")
    g.add_edge("finish", END)

    return g.compile()


def recursion_limit(max_steps: int) -> int:
    """LangGraph's own hard stop, a backstop behind the supervisor's step limit.

    Each loop is two node visits (supervisor + worker), plus finish. AI-written.
    """
    return 2 * max_steps + 4
