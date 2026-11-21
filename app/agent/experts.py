"""专家任务处理器，复用现有决策节点。"""

from typing import Protocol

from app.agent import nodes
from app.agent.run_context import AgentContext
from app.agent.tasks import AgentRole, TaskRequest, TaskResult


class ExpertAgent(Protocol):
    role: AgentRole

    async def handle(self, task: TaskRequest, context: AgentContext) -> TaskResult: ...


class ShopDiscoveryExpert:
    role = AgentRole.SHOP_DISCOVERY

    async def handle(self, task: TaskRequest, context: AgentContext) -> TaskResult:
        state = {"request": task.payload["request"], "errors": [], "limitations": []}
        category = await nodes.resolve_category(state, context)
        state.update(category)
        if category.get("status") == "needs_input":
            return TaskResult(task_id=task.task_id, role=self.role, status="needs_input",
                              question=category.get("question"), missing=category.get("missing", []),
                              limitations=state["limitations"], errors=state["errors"])
        if category.get("status") == "failed":
            return TaskResult(task_id=task.task_id, role=self.role, status="failed",
                              data={"matched_type": state.get("matched_type")},
                              limitations=state["limitations"], errors=state["errors"])
        discovery = await nodes.discover_shops(state, context)
        limitations = [*category.get("limitations", []), *discovery.get("limitations", [])]
        errors = [*category.get("errors", []), *discovery.get("errors", [])]
        state.update(discovery)
        if discovery.get("status") == "needs_input":
            return TaskResult(task_id=task.task_id, role=self.role, status="needs_input",
                              data={"matched_type": state.get("matched_type")},
                              missing=discovery.get("missing", []), question=discovery.get("question"),
                              limitations=limitations, errors=errors)
        return TaskResult(task_id=task.task_id, role=self.role,
                          status="failed" if discovery.get("status") == "failed" else "ok",
                          data={key: state[key] for key in ("matched_type", "candidates") if key in state},
                          limitations=limitations, errors=errors)


class EvidenceExpert:
    role = AgentRole.EVIDENCE

    async def handle(self, task: TaskRequest, context: AgentContext) -> TaskResult:
        result = await nodes.collect_evidence({"candidates": task.payload["candidates"]}, context)
        return TaskResult(task_id=task.task_id, role=self.role,
                          data={"evidence": result["evidence"]}, errors=result.get("errors", []))


class VoucherExpert:
    role = AgentRole.VOUCHER

    async def handle(self, task: TaskRequest, context: AgentContext) -> TaskResult:
        state = dict(task.payload) | {"errors": [], "limitations": []}
        voucher_result = await nodes.evaluate_vouchers(state, context)
        expense_result = await nodes.estimate_expenses(state | voucher_result, context)
        state.update(voucher_result)
        state.update(expense_result)
        errors = [*voucher_result.get("errors", []), *expense_result.get("errors", [])]
        limitations = [*voucher_result.get("limitations", []), *expense_result.get("limitations", [])]
        return TaskResult(task_id=task.task_id, role=self.role,
                          data={"vouchers": state.get("vouchers", []),
                                "expenses": state.get("expenses", [])},
                          errors=errors, limitations=limitations)


class VerificationExpert:
    role = AgentRole.VERIFICATION

    async def handle(self, task: TaskRequest, context: AgentContext) -> TaskResult:
        state = dict(task.payload) | {"errors": [], "limitations": []}
        result = await nodes.verify(state, context)
        return TaskResult(task_id=task.task_id, role=self.role,
                          data={"suggestions": result["suggestions"]}, errors=result.get("errors", []),
                          limitations=result.get("limitations", []))


def default_experts() -> dict[AgentRole, ExpertAgent]:
    experts: list[ExpertAgent] = [ShopDiscoveryExpert(), EvidenceExpert(), VoucherExpert(), VerificationExpert()]
    return {expert.role: expert for expert in experts}
