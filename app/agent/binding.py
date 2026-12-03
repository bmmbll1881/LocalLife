"""Agent 图共用的节点绑定。"""

from langgraph.types import Overwrite

from app.agent.run_context import AgentContext, RunLimitExceeded, ToolAuthorizationError
from app.agent.state import DecisionState


def bind_node(node, context: AgentContext, *, overwrite_limitations: bool = False, name: str | None = None):
    async def bound(state: DecisionState) -> dict:
        try:
            context.check_time()
            update = await node(state, context)
            context.check_time()
        except (RunLimitExceeded, ToolAuthorizationError) as error:
            return {
                "status": "failed",
                "errors": [{
                    "code": error.code,
                    "scope": name or node.__name__,
                    "message": error.message,
                }],
                "tool_calls": context.tool_calls,
            }
        if overwrite_limitations:
            update["limitations"] = Overwrite(update["limitations"])
        return update | {
            "steps": [name or node.__name__, *update.get("steps", [])],
            "tool_calls": context.tool_calls,
        }

    return bound
