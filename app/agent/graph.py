"""把决策节点绑定到一次运行的业务客户端。"""

from typing import Annotated

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Overwrite
from pydantic import Field, TypeAdapter

from app.agent import nodes
from app.agent.business_client import BusinessAPIClient
from app.agent.category_mapper import SemanticCategoryMapper
from app.agent.run_context import AgentContext, RunBudget, RunLimitExceeded
from app.agent.schemas import DecisionRequest
from app.agent.state import DecisionState


PIPELINE = (
    nodes.check_conditions,
    nodes.resolve_category,
    nodes.discover_shops,
    nodes.collect_evidence,
    nodes.evaluate_vouchers,
    nodes.estimate_expenses,
    nodes.verify,
    nodes.finalize,
)
BILL_AMOUNT = TypeAdapter(Annotated[int, Field(strict=True, ge=0, le=1_000_000_000)] | None)
CONFIRMED = TypeAdapter(Annotated[bool, Field(strict=True)])


def build_graph(context: AgentContext) -> CompiledStateGraph:
    def bind(node):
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
                        "scope": node.__name__,
                        "message": error.message,
                    }],
                    "tool_calls": context.tool_calls,
                }

            if node is nodes.finalize:
                update["limitations"] = Overwrite(update["limitations"])
            return update | {
                "steps": [node.__name__],
                "tool_calls": context.tool_calls,
            }

        return bound

    def next_step(state: DecisionState) -> str:
        return "continue" if state["status"] == "running" else "stop"

    graph = StateGraph(DecisionState)
    names = [node.__name__ for node in PIPELINE]
    for node in PIPELINE:
        graph.add_node(node.__name__, bind(node))
    graph.add_edge(START, names[0])
    for current, following in zip(names, names[1:]):
        graph.add_conditional_edges(
            current, next_step, {"continue": following, "stop": END}
        )
    graph.add_edge(names[-1], END)
    return graph.compile()


async def run_decision(
    client: BusinessAPIClient,
    request: DecisionRequest,
    *,
    bill_amount_fen: int | None = None,
    budget: RunBudget | None = None,
    conditions_confirmed: bool = False,
    category_mapper: SemanticCategoryMapper | None = None,
) -> dict:
    initial: DecisionState = {
        "request": request.model_dump(mode="json"),
        "bill_amount_fen": BILL_AMOUNT.validate_python(bill_amount_fen),
        "conditions_confirmed": CONFIRMED.validate_python(conditions_confirmed),
        "status": "running",
        "missing": [],
        "question": None,
        "matched_type": None,
        "candidates": [],
        "evidence": [],
        "vouchers": [],
        "expenses": [],
        "suggestions": [],
        "limitations": [],
        "errors": [],
        "steps": [],
        "tool_calls": 0,
    }
    context = AgentContext(client, budget=budget, category_mapper=category_mapper)
    result = await build_graph(context).ainvoke(initial)
    return result | {"limitations": list(dict.fromkeys(result["limitations"]))}
