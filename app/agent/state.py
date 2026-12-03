"""图里的共享状态由可序列化数据组成。"""

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import Field, TypeAdapter

from app.agent.schemas import DecisionRequest


RunStatus = Literal["running", "needs_input", "completed", "failed"]


class RunError(TypedDict):
    code: str
    scope: str
    message: str


class BudgetMatch(TypedDict):
    status: Literal["no_budget", "price_unknown", "within_budget", "over_budget"]
    budget_per_person_fen: int | None
    registered_price_per_person_fen: int | None
    source: dict[str, str]
    reason: str


class ExcludedCandidate(TypedDict):
    shop_id: int
    name: str
    reason: str


class Suggestion(TypedDict):
    shop_id: int
    name: str
    address: str
    distance_m: float | None
    budget_match: BudgetMatch
    citations: list[str]
    voucher_ids: list[int]
    expense: dict | None
    limitations: list[str]
    recommendation_reason: str | None


class DecisionState(TypedDict, total=False):
    request: dict
    bill_amount_fen: int | None
    conditions_confirmed: bool
    status: RunStatus
    missing: list[str]
    question: str | None
    matched_type: dict | None
    candidates: list[dict]
    evidence: list[dict]
    vouchers: list[dict]
    expenses: list[dict]
    suggestions: list[Suggestion]
    excluded_candidates: list[ExcludedCandidate]
    model_ranked: bool
    limitations: Annotated[list[str], operator.add]
    errors: Annotated[list[RunError], operator.add]
    steps: Annotated[list[str], operator.add]
    tool_calls: int


BILL_AMOUNT = TypeAdapter(Annotated[int, Field(strict=True, ge=0, le=1_000_000_000)] | None)
CONFIRMED = TypeAdapter(Annotated[bool, Field(strict=True)])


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
        "excluded_candidates": [], "model_ranked": False,
        "limitations": [], "errors": [], "steps": [], "tool_calls": 0,
    }
