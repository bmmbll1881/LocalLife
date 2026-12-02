"""有界 handoff 的确定性 Supervisor 图。"""

import asyncio

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent import nodes
from app.agent.binding import bind_node
from app.agent.business_client import BusinessAPIClient
from app.agent.category_mapper import SemanticCategoryMapper
from app.agent.experts import ExpertAgent, default_experts
from app.agent.graph import initial_state
from app.agent.planner import ModelPlanner
from app.agent.run_context import AgentContext, RunBudget, RunLimitExceeded, ToolAuthorizationError
from app.agent.schemas import DecisionRequest
from app.agent.state import DecisionState
from app.agent.tasks import AgentRole, TaskRequest, TaskResult
from app.agent.trace import READ_ONLY_TOOLS, TurnTrace


class Supervisor:
    def __init__(self, experts: dict[AgentRole, ExpertAgent] | None = None):
        self.experts = experts or default_experts()

    async def run(
        self, state: DecisionState, context: AgentContext, planner: ModelPlanner | None = None,
    ) -> dict:
        update = await nodes.check_conditions(state, context)
        work = dict(state)
        work["limitations"] = [*state.get("limitations", []), *update.get("limitations", [])]
        work["errors"] = [*state.get("errors", []), *update.get("errors", [])]
        work.update({key: value for key, value in update.items()
                     if key not in ("limitations", "errors")})
        if update["status"] != "running":
            return self._terminal(work, context)
        roles = list(AgentRole)
        for index in range(len(roles)):
            if index == 1 and planner is not None and work["candidates"]:
                try:
                    first = await planner.prioritize(work, context)
                except RunLimitExceeded:
                    raise
                except Exception:
                    context.check_time()
                    work["limitations"].append("模型规划失败，本轮使用默认专家顺序。")
                    work["errors"].append({
                        "code": "planner_fallback", "scope": "planner",
                        "message": "模型未能返回可用的专家顺序。",
                    })
                else:
                    if first == AgentRole.VOUCHER:
                        roles[1], roles[2] = roles[2], roles[1]
            role = roles[index]
            try:
                result = await self._handoff(role, work, context)
            except RunLimitExceeded as error:
                work["status"] = "failed"
                work["errors"].append({
                    "code": error.code, "scope": role.value, "message": error.message,
                })
                return self._terminal(work, context)
            except ToolAuthorizationError as error:
                work["status"] = "failed"
                work["errors"].append({"code": error.code, "scope": role.value, "message": error.message})
                work["suggestions"] = []
                return self._terminal(work, context)
            work = self._merge(work, result)
            if result.status == "needs_input":
                return self._terminal(work, context)
            if result.status == "failed":
                if role in (AgentRole.EVIDENCE, AgentRole.VOUCHER):
                    label = "证据专家失败，本轮建议无笔记引用。" if role == AgentRole.EVIDENCE else "优惠专家失败，本轮无优惠资料。"
                    work["limitations"].append(label)
                    if not result.errors:
                        work["errors"].append({"code": "expert_failed", "scope": role.value, "message": label})
                    if role == AgentRole.EVIDENCE:
                        work["evidence"] = []
                    else:
                        work["vouchers"], work["expenses"] = [], []
                    continue
                work["status"] = "failed"
                work["suggestions"] = []
                return self._terminal(work, context)
        work["status"] = "running"
        return self._terminal(work, context)

    @staticmethod
    def _terminal(work: dict, context: AgentContext) -> dict:
        keys = ("status", "missing", "question", "matched_type", "candidates", "evidence",
                "vouchers", "expenses", "suggestions", "limitations", "errors", "steps")
        return {key: work[key] for key in keys} | {"tool_calls": context.tool_calls}

    async def _handoff(self, role: AgentRole, state: DecisionState, context: AgentContext) -> TaskResult:
        context.handoff()
        payload_keys = {
            AgentRole.SHOP_DISCOVERY: ("request",),
            AgentRole.EVIDENCE: ("candidates",),
            AgentRole.VOUCHER: ("candidates", "request", "bill_amount_fen", "conditions_confirmed"),
            AgentRole.VERIFICATION: ("candidates", "evidence", "vouchers", "expenses", "request",
                                     "bill_amount_fen", "conditions_confirmed", "suggestions", "errors"),
        }[role]
        task = TaskRequest(task_id=f"{role.value}:{context.handoffs}", role=role, depth=1,
                           payload={key: state[key] for key in payload_keys})
        try:
            async with asyncio.timeout(context.check_time()):
                result = await self.experts[role].handle(task, context)
        except RunLimitExceeded:
            raise
        except ToolAuthorizationError:
            raise
        except TimeoutError:
            context.check_time()
            return self._failure(task, "expert_timeout", "专家执行超时。")
        except Exception:
            context.check_time()
            return self._failure(task, "expert_failed", "专家执行失败。")
        if not isinstance(result, TaskResult):
            return self._failure(task, "expert_failed", "专家未返回结构化任务结果。")
        if result.task_id != task.task_id or result.role != role:
            return self._failure(task, "expert_failed", "专家返回了不匹配的任务标识或角色。")
        return result

    @staticmethod
    def _failure(task: TaskRequest, code: str, message: str) -> TaskResult:
        return TaskResult(task_id=task.task_id, role=task.role, status="failed",
                          errors=[{"code": code, "scope": task.role.value, "message": message}])

    @staticmethod
    def _merge(state: DecisionState, result: TaskResult) -> DecisionState:
        merged = dict(state)
        merged.update(result.data)
        merged["limitations"] = [*state["limitations"], *result.limitations]
        merged["errors"] = [*state["errors"], *result.errors]
        merged["steps"] = [*state["steps"], result.role.value]
        if result.status in ("failed", "needs_input"):
            merged["status"] = result.status
        if result.status == "needs_input":
            merged["missing"], merged["question"] = result.missing, result.question
        return merged


def build_supervisor_graph(
    context: AgentContext, supervisor: Supervisor | None = None, planner: ModelPlanner | None = None,
) -> CompiledStateGraph:
    supervisor = supervisor or Supervisor()

    async def run_supervisor_node(state: DecisionState, run_context: AgentContext) -> dict:
        if planner is None:
            return await supervisor.run(state, run_context)
        return await supervisor.run(state, run_context, planner)

    graph = StateGraph(DecisionState)
    graph.add_node("supervisor", bind_node(run_supervisor_node, context, name="supervisor"))
    graph.add_node("finalize", bind_node(nodes.finalize, context, overwrite_limitations=True))
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", lambda state: "finalize" if state["status"] == "running" else "stop", {"finalize": "finalize", "stop": END})
    graph.add_edge("finalize", END)
    return graph.compile()


async def run_supervisor(
    client: BusinessAPIClient,
    request: DecisionRequest,
    *,
    bill_amount_fen: int | None = None,
    budget: RunBudget | None = None,
    conditions_confirmed: bool = False,
    category_mapper: SemanticCategoryMapper | None = None,
    supervisor: Supervisor | None = None,
    planner: ModelPlanner | None = None,
    allowed_tools: frozenset[str] = READ_ONLY_TOOLS,
    trace: TurnTrace | None = None,
) -> dict:
    context = AgentContext(client, budget=budget, category_mapper=category_mapper,
                           allowed_tools=allowed_tools, trace=trace)
    result = await build_supervisor_graph(context, supervisor, planner).ainvoke(
        initial_state(request, bill_amount_fen=bill_amount_fen,
                      conditions_confirmed=conditions_confirmed)
    )
    return result | {"limitations": list(dict.fromkeys(result["limitations"])),
                     "handoffs": context.handoffs}
