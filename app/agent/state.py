"""图里的共享状态由可序列化数据组成。"""

import operator
from typing import Annotated, Literal, TypedDict


RunStatus = Literal["running", "needs_input", "completed", "failed"]


class RunError(TypedDict):
    code: str
    scope: str
    message: str


class Suggestion(TypedDict):
    shop_id: int
    name: str
    address: str
    distance_m: float | None
    citations: list[str]
    voucher_ids: list[int]
    expense: dict | None
    limitations: list[str]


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
    limitations: Annotated[list[str], operator.add]
    errors: Annotated[list[RunError], operator.add]
    steps: Annotated[list[str], operator.add]
    tool_calls: int