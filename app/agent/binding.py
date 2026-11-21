"""决策图与 Supervisor 图共用的节点绑定。"""

from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite

from app.agent.run_context import AgentContext, RunLimitExceeded, ToolAuthorizationError
from app.agent.state import DecisionState


def bind_node(node, context: AgentContext, *, overwrite_limitations: bool = False, name: str | None = None):
    async def bound(state: DecisionState) -> dict:
        try:
            context.check_time()
            update = await node(state, context)
            context.check_time()
        except RunLimitExceeded as error:
            return {
                "status": "failed",
                "errors": [{
                    "code": error.code,
                    "scope": name or node.__name__,
                    "message": error.message,
                }],
                "tool_calls": context.tool_calls,
            }
        except ToolAuthorizationError as error:
            return {"status": "failed", "errors": [{
                "code": error.code, "scope": name or node.__name__, "message": error.message,
            }], "tool_calls": context.tool_calls}
        if overwrite_limitations:
            update["limitations"] = Overwrite(update["limitations"])
        return update | {
            "steps": [name or node.__name__, *update.get("steps", [])],
            "tool_calls": context.tool_calls,
        }

    return bound


def add_pipeline(graph: StateGraph, nodes, context: AgentContext) -> None:
    def next_step(state: DecisionState) -> str:
        return "continue" if state["status"] == "running" else "stop"

    names = [node.__name__ for node in nodes]
    for node in nodes:
        graph.add_node(
            node.__name__,
            bind_node(node, context, overwrite_limitations=node.__name__ == "finalize"),
        )
    graph.add_edge(START, names[0])
    for current, following in zip(names, names[1:]):
        graph.add_conditional_edges(
            current, next_step, {"continue": following, "stop": END}
        )
    graph.add_edge(names[-1], END)
