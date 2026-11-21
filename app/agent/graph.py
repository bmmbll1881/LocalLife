"""把决策节点绑定到一次运行的业务客户端。"""

from typing import Annotated

from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import Field, TypeAdapter

from app.agent import nodes
from app.agent.business_client import BusinessAPIClient
from app.agent.category_mapper import SemanticCategoryMapper
from app.agent.binding import add_pipeline
from app.agent.run_context import AgentContext, RunBudget
from app.agent.schemas import DecisionRequest
from app.agent.state import DecisionState
from app.agent.trace import READ_ONLY_TOOLS, TurnTrace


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
    graph = StateGraph(DecisionState)
    add_pipeline(graph, PIPELINE, context)
    return graph.compile()


def initial_state(
    request: DecisionRequest, *, bill_amount_fen: int | None, conditions_confirmed: bool
) -> DecisionState:
    return {
        "request": request.model_dump(mode="json"),
        "bill_amount_fen": BILL_AMOUNT.validate_python(bill_amount_fen),
        "conditions_confirmed": CONFIRMED.validate_python(conditions_confirmed),
        "status": "running", "missing": [], "question": None,
        "matched_type": None, "candidates": [], "evidence": [],
        "vouchers": [], "expenses": [], "suggestions": [],
        "limitations": [], "errors": [], "steps": [], "tool_calls": 0,
    }


async def run_decision(
    client: BusinessAPIClient,
    request: DecisionRequest,
    *,
    bill_amount_fen: int | None = None,
    budget: RunBudget | None = None,
    conditions_confirmed: bool = False,
    category_mapper: SemanticCategoryMapper | None = None,
    allowed_tools: frozenset[str] = READ_ONLY_TOOLS,
    trace: TurnTrace | None = None,
) -> dict:
    initial = initial_state(request, bill_amount_fen=bill_amount_fen,
                            conditions_confirmed=conditions_confirmed)
    context = AgentContext(client, budget=budget, category_mapper=category_mapper,
                           allowed_tools=allowed_tools, trace=trace)
    result = await build_graph(context).ainvoke(initial)
    return result | {"limitations": list(dict.fromkeys(result["limitations"]))}
