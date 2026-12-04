"""多轮会话入口及供单进程调用和测试使用的内存存储。"""

import asyncio
from collections.abc import Iterable
import inspect
import time
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
from typing import Annotated, Any, Literal, Protocol
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from pydantic import Field, model_validator

from app.agent.business_client import BusinessAPIClient
from app.agent.intent import (
    MAX_TEXT, ClearableField, IntentError, budget_reply, extract_request, mentions_budget_amount, read_turn_edits,
)
from app.agent.llm import ModelNotConfigured, ModelUnavailableError
from app.agent.memory import Episode, MemoryUse, apply_memory
from app.agent.multi_agent import run_multi_agent
from app.agent.run_context import AgentContext, RunBudget, RunLimitExceeded
from app.agent.schemas import AgentModel, DecisionRequest
from app.agent.state import initial_state
from app.agent.tool_agent import run_tool_agent
from app.agent.trace import READ_ONLY_TOOLS, TurnTrace
from app.agent.trace_store import TraceWriteError


Longitude = Annotated[float, Field(strict=True, ge=-180, le=180)]
Latitude = Annotated[float, Field(strict=True, ge=-85.05112878, le=85.05112878)]


def _bill_field():
    return Field(default=None, strict=True, ge=0, le=1_000_000_000)


Orchestration = Literal["single_agent", "multi_agent"]
StoredOrchestration = Literal[
    "single_agent", "multi_agent", "agent", "pipeline", "supervisor", "model_planner"
]
INTENT_TIMEOUT_SECONDS = 8.0
TERMINAL_ERROR_CODES = (
    "timeout", "auth_error", "model_budget_exceeded", "delegate_budget_exceeded",
    "budget_exceeded", "tool_forbidden",
)


class TurnInput(AgentModel):
    """HTTP 与库级入口共用的轮次字段。"""

    session_id: str | None = Field(default=None, min_length=1, max_length=64)
    text: str | None = Field(default=None, min_length=1, max_length=MAX_TEXT)
    conditions: DecisionRequest | None = None
    location: tuple[Longitude, Latitude] | None = None
    clear_fields: list[ClearableField] = Field(
        default_factory=list,
        max_length=4,
        exclude_if=lambda value: not value,
    )
    reset: bool = False
    bill_amount_fen: int | None = _bill_field()
    conditions_confirmed: bool | None = Field(default=None, strict=True)
    memory_enabled: bool | None = Field(default=None, strict=True, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_input(self):
        if self.text is not None and self.conditions is not None:
            raise ValueError("text 与 conditions 不能同时提供")
        if len(set(self.clear_fields)) != len(self.clear_fields):
            raise ValueError("clear_fields 不能包含重复字段")
        cleared = set(self.clear_fields)
        if "budget_per_person_fen" in cleared and self.conditions is not None and self.conditions.budget_per_person_fen is not None:
            raise ValueError("不能同时设置并清空 budget_per_person_fen")
        if "radius_m" in cleared and self.conditions is not None and self.conditions.radius_m is not None:
            raise ValueError("不能同时设置并清空 radius_m")
        if "location" in cleared and (
            self.location is not None
            or (self.conditions is not None and (self.conditions.longitude is not None or self.conditions.latitude is not None))
        ):
            raise ValueError("不能同时设置并清空 location")
        if "bill_amount_fen" in cleared and self.bill_amount_fen is not None:
            raise ValueError("不能同时设置并清空 bill_amount_fen")
        inputs = (self.text, self.conditions,
                  self.bill_amount_fen, self.conditions_confirmed,
                  self.clear_fields or None)
        if all(value is None for value in inputs):
            raise ValueError("至少提供一项轮次输入")
        if self.location is not None and self.text is None:
            raise ValueError("location 只能与 text 一起使用")
        return self


class TurnRequest(TurnInput):
    """库级调用的轮次输入，身份与灰度模式由可信调用方提供。"""

    user_id: int = Field(strict=True, gt=0)
    orchestration: Orchestration


class TurnRecord(AgentModel):
    """轮次摘要；不保存完整决策结果。"""

    turn_index: int = Field(strict=True, ge=1)
    user_text: str | None = None
    conditions: DecisionRequest = Field(description="本轮合并后的显式条件，不含长期记忆补入值")
    bill_amount_fen: int | None = _bill_field()
    conditions_confirmed: bool = False
    orchestration: StoredOrchestration
    trace_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    status: Literal["needs_input", "completed", "failed"]
    missing: list[str] = Field(default_factory=list)
    question: str | None = None
    suggestion_count: int = Field(default=0, strict=True, ge=0)
    error_count: int = Field(default=0, strict=True, ge=0)
    created_at: datetime


class SessionState(AgentModel):
    """会话的当前条件、费用上下文和轮次历史。"""

    session_id: str = Field(min_length=1, max_length=64)
    user_id: int = Field(strict=True, gt=0)
    conditions: DecisionRequest = Field(default_factory=DecisionRequest)
    bill_amount_fen: int | None = _bill_field()
    conditions_confirmed: bool = False
    confirmed_conditions_fingerprint: str | None = None
    cleared_memory_fields: list[Literal["budget_per_person_fen", "radius_m"]] = Field(
        default_factory=list, exclude_if=lambda value: not value,
    )
    turns: list[TurnRecord] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class TurnResult(AgentModel):
    """一轮会话的返回；`decision` 是完整决策图输出。"""

    session_id: str = Field(min_length=1, max_length=64)
    turn_index: int = Field(strict=True, ge=1)
    conditions: DecisionRequest = Field(description="本轮实际用于决策的条件，可含长期记忆补入值")
    bill_amount_fen: int | None = _bill_field()
    conditions_confirmed: bool
    orchestration: StoredOrchestration
    trace_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    decision: dict[str, Any]
    memory: list[MemoryUse] = Field(default_factory=list, exclude_if=lambda value: not value)
    explicit_conditions: DecisionRequest | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="长期记忆改变决策条件时，返回记忆补入前的显式条件",
    )


def derived_session_id(user_id: int, key_digest: str) -> str:
    return sha256(f"locallife-turn:{user_id}:{key_digest}".encode()).hexdigest()[:32]


@dataclass(frozen=True)
class TurnKey:
    digest: str
    fingerprint: str
    accepted_fingerprints: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_request(cls, key: str, request: TurnRequest):
        digest = sha256(key.encode("utf-8")).hexdigest()
        fingerprint = sha256(request.model_dump_json().encode("utf-8")).hexdigest()
        derived = derived_session_id(request.user_id, digest)
        session_ids = {None, derived} if request.session_id in (None, derived) else {request.session_id}
        accepted = {
            sha256(request.model_copy(update={"session_id": session_id})
                   .model_dump_json().encode("utf-8")).hexdigest()
            for session_id in session_ids
        }
        return cls(digest, fingerprint, frozenset(accepted))

    def check(self, fingerprint: str):
        if fingerprint != self.fingerprint and fingerprint not in self.accepted_fingerprints:
            raise SessionConflict("idempotency_conflict", "幂等键已用于不同的轮次输入。")


def merge_conditions(
    current: DecisionRequest,
    update: DecisionRequest,
    *,
    clear_fields: Iterable[str] = (),
) -> DecisionRequest:
    """只覆盖 update 中非 None 的字段，并按 clear_fields 显式清空指定字段。"""
    values = current.model_dump()
    cleared = set(clear_fields)
    if "budget_per_person_fen" in cleared:
        values["budget_per_person_fen"] = None
    if "radius_m" in cleared:
        values["radius_m"] = None
    if "location" in cleared:
        values["longitude"] = None
        values["latitude"] = None
    if update.preference_text is not None and update.preference_text != current.preference_text:
        values.pop("search_keyword", None)
    values.update(update.model_dump(exclude_none=True))
    return DecisionRequest.model_validate(values)


@dataclass
class AgentSession:
    """一次会话的运行时状态；in_flight 由 store 的 acquire 维护。"""

    state: SessionState
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    in_flight: int = 0
    last_seen: float = 0.0
    replays: dict[str, tuple[str, TurnResult | None]] = field(default_factory=dict)
    max_replays: int = 100

    async def replay(self, key: TurnKey) -> TurnResult | None:
        entry = self.replays.get(key.digest)
        if entry is None:
            return None
        fingerprint, result = entry
        key.check(fingerprint)
        if result is None:
            raise SessionConflict(
                "idempotency_expired",
                "该幂等键的历史回执已超出保留上限，请更换幂等键后重试。",
            )
        return result.model_copy(deep=True)

    def _prune_replays(self):
        full = [digest for digest, (_, result) in self.replays.items() if result is not None]
        excess = len(full) - self.max_replays
        for digest in full[:max(excess, 0)]:
            fingerprint, _ = self.replays[digest]
            self.replays[digest] = (fingerprint, None)
        max_entries = max(self.max_replays * 10, 1000)
        if len(self.replays) > max_entries:
            drop_count = len(self.replays) - max_entries
            tombstones = [digest for digest, (_, result) in self.replays.items() if result is None]
            for digest in tombstones[:drop_count]:
                del self.replays[digest]

    async def commit(self, state: SessionState, result: TurnResult,
                     key: TurnKey | None, *, reset: bool, episode: Episode | None = None):
        if key is not None:
            self.replays.pop(key.digest, None)
            self.replays[key.digest] = (key.fingerprint, result.model_copy(deep=True))
            self._prune_replays()
        self.state = state


class SessionLimitExceeded(RuntimeError):
    """会话轮次或容量达到上限。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class SessionConflict(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class SessionTurn(Protocol):
    state: SessionState

    async def replay(self, key: TurnKey) -> TurnResult | None: ...

    async def commit(self, state: SessionState, result: TurnResult,
                     key: TurnKey | None, *, reset: bool, episode: Episode | None = None): ...


class SessionStore(Protocol):
    """一次 acquire 内串行读写同一用户的同一会话。

    可选的长期记忆能力由实现方提供（如 MySQLSessionStore 的 memory_context）；
    InMemorySessionStore 不持久化长期记忆，开启 memory_enabled 时保持为空。
    """

    max_turns: int

    def acquire(
        self, user_id: int, session_id: str, *, auth_epoch: int | None = None
    ) -> AbstractAsyncContextManager[SessionTurn]: ...

    async def delete(self, user_id: int, session_id: str) -> bool: ...


class InMemorySessionStore:
    """单进程内存存储；TTL、LRU 和 delete 都跳过运行中的会话。"""

    def __init__(
        self,
        *,
        max_sessions: int = 1000,
        max_turns: int = 20,
        max_replays: int = 100,
        ttl_seconds: float = 3600.0,
        clock=time.monotonic,
    ):
        if max_sessions < 1 or max_turns < 1 or max_replays < 1 or ttl_seconds <= 0:
            raise ValueError("会话容量、轮次、回执保留数和 TTL 参数必须为正数")
        self.max_sessions = max_sessions
        self.max_turns = max_turns
        self.max_replays = max_replays
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._sessions: dict[tuple[int, str], AgentSession] = {}
        self._lock = asyncio.Lock()

    def _prune_locked(self):
        now = self._clock()
        for key, session in list(self._sessions.items()):
            if session.in_flight == 0 and now - session.last_seen >= self.ttl_seconds:
                del self._sessions[key]

    def _evict_if_needed_locked(self):
        if len(self._sessions) < self.max_sessions:
            return
        idle = [
            (session.last_seen, key)
            for key, session in self._sessions.items()
            if session.in_flight == 0
        ]
        if not idle:
            raise SessionLimitExceeded(
                "session_capacity_exceeded", "会话容量已达上限。"
            )
        del self._sessions[min(idle)[1]]

    def _new_session(self, user_id: int, session_id: str) -> AgentSession:
        now = datetime.now(timezone.utc)
        state = SessionState(
            session_id=session_id, user_id=user_id,
            created_at=now, updated_at=now,
        )
        return AgentSession(state=state, last_seen=self._clock(), max_replays=self.max_replays)

    @asynccontextmanager
    async def acquire(self, user_id: int, session_id: str, *, auth_epoch: int | None = None):
        key = (user_id, session_id)
        async with self._lock:
            self._prune_locked()
            session = self._sessions.get(key)
            if session is None:
                self._evict_if_needed_locked()
                session = self._new_session(user_id, session_id)
                self._sessions[key] = session
            session.in_flight += 1
            session.last_seen = self._clock()
        try:
            async with session.lock:
                yield session
        finally:
            # 单事件循环下无需 await 全局锁，避免取消时漏减 in_flight。
            session.in_flight -= 1
            session.last_seen = self._clock()

    async def delete(self, user_id: int, session_id: str) -> bool:
        async with self._lock:
            session = self._sessions.get((user_id, session_id))
            if session is None or session.in_flight:
                return False
            del self._sessions[(user_id, session_id)]
            return True


def _remaining(budget: RunBudget, started: float) -> float:
    value = budget.max_seconds - (time.monotonic() - started)
    if value <= 0:
        raise RunLimitExceeded("timeout", "本轮运行时间已达上限。")
    return value


def _call_optional_kwargs(fn, optional: dict[str, Any]):
    try:
        params = inspect.signature(fn).parameters
        accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return {}
    if accepts_varkw:
        return optional
    return {k: v for k, v in optional.items() if k in params}


async def run_turn(
    store: SessionStore,
    client: BusinessAPIClient,
    request: TurnRequest,
    *,
    model: BaseChatModel | None = None,
    budget: RunBudget | None = None,
    allowed_tools: frozenset[str] = READ_ONLY_TOOLS,
    trace: TurnTrace | None = None,
    idempotency_key: str | None = None,
    auth_epoch: int | None = None,
) -> TurnResult:
    """执行一轮会话。

    先在局部计算所有新状态，决策成功返回后一次性提交；任何异常都不改变会话。
    预算从拿到会话锁后开始计时，等待锁的时间不计入本轮。
    """
    budget = budget or RunBudget()
    key = TurnKey.from_request(idempotency_key, request) if idempotency_key is not None else None
    session_id = request.session_id
    if session_id is None:
        session_id = derived_session_id(request.user_id, key.digest) if key is not None else uuid4().hex
    if trace is not None:
        trace.bind_context(session_id=session_id)
    async with store.acquire(request.user_id, session_id, auth_epoch=auth_epoch) as session:
        if key is not None:
            replay = await session.replay(key)
            if replay is not None:
                if trace is not None and replay.trace_id:
                    await trace.record_replay(replay.trace_id, session_id=session_id)
                return replay
        if not request.reset and len(session.state.turns) >= store.max_turns:
            raise SessionLimitExceeded("max_turns_exceeded", "会话轮次已达上限。")
        # 编排模式由服务端发布决定，并在会话首次落库后锁定；不允许会话内切换。
        stored_mode = (
            session.state.turns[0].orchestration
            if session.state.turns
            else request.orchestration
        )
        # 历史首轮保留原标签。续轮和新回执记录实际执行的模式。
        orchestration: Orchestration = "multi_agent" if stored_mode == "multi_agent" else "single_agent"
        if model is None:
            raise ModelNotConfigured("请配置 Agent 模型。")
        if trace is not None:
            trace.bind_orchestration(orchestration)
            await trace.ensure_started(session_id=session_id)
        started = time.monotonic()
        agent_id = "master" if orchestration == "multi_agent" else "single_agent"
        turn_context = AgentContext(
            client,
            budget=budget,
            allowed_tools=allowed_tools,
            trace=trace,
            agent_id=agent_id,
        )
        update = DecisionRequest()
        edits = read_turn_edits(request.text) if request.text is not None else None
        text_to_extract = edits.text if edits is not None else ""
        clear_fields = set(request.clear_fields)
        bill_amount_fen = request.bill_amount_fen
        confirmation = request.conditions_confirmed
        if edits is not None:
            clear_fields.update(edits.clear_fields)
            if edits.bill_amount_fen is not None:
                if bill_amount_fen is not None and bill_amount_fen != edits.bill_amount_fen:
                    raise IntentError("消息中的整桌账单与随消息提交的金额不一致。")
                bill_amount_fen = edits.bill_amount_fen
            if edits.conditions_confirmed is not None:
                if confirmation is not None and confirmation != edits.conditions_confirmed:
                    raise IntentError("请明确是否接受优惠试算的适用假设。")
                confirmation = edits.conditions_confirmed
            if "location" in clear_fields and request.location is not None:
                raise IntentError("请在本轮选择使用当前位置或清除当前位置。")
            if "bill_amount_fen" in clear_fields and (bill_amount_fen is not None or confirmation is True):
                raise IntentError("请在本轮选择取消账单或确认账单试算。")
        awaiting_budget = bool(
            not request.reset and session.state.turns
            and "budget_per_person_fen" in session.state.turns[-1].missing
        )
        answered_budget = budget_reply(text_to_extract) if awaiting_budget else None
        if answered_budget is not None:
            update = DecisionRequest(
                budget_per_person_fen=answered_budget * 100,
                **({"longitude": request.location[0], "latitude": request.location[1]} if request.location else {}),
            )
        elif text_to_extract:
            turn_context.consume_model_call()
            intent_step_id: str | None = None
            intent_stats: dict[str, Any] = {}
            if trace is not None:
                intent_step_id = await trace.start_step(
                    kind="model_call",
                    agent_id="intent_extractor",
                    name="extract_request",
                    input_data={"text_len": len(request.text), "has_location": request.location is not None},
                )
            try:
                intent_budget = min(turn_context.check_time(), INTENT_TIMEOUT_SECONDS)
                intent_deadline = time.monotonic() + intent_budget
                extract_kwargs = _call_optional_kwargs(
                    extract_request,
                    {
                        "location": request.location,
                        "remaining": lambda: min(
                            turn_context.check_time(),
                            max(0.0, intent_deadline - time.monotonic()),
                        ),
                        "stats": intent_stats,
                        "clarify_budget": True,
                    },
                )
                update = await asyncio.wait_for(
                    extract_request(
                        text_to_extract,
                        model=model,
                        **extract_kwargs,
                    ),
                    timeout=intent_budget,
                )
            except TimeoutError as error:
                if intent_step_id is not None and trace is not None:
                    await trace.finish_step(
                        intent_step_id,
                        status="timed_out",
                        attempt=intent_stats.get("attempts", 1),
                        retries=intent_stats.get("retries", 0),
                        error_code="timeout",
                        error_message="需求提取超时。",
                        duration_ms=intent_stats.get("duration_ms"),
                    )
                raise RunLimitExceeded("timeout", "本轮运行时间已达上限。") from error
            except TraceWriteError:
                raise
            except ModelUnavailableError as error:
                if intent_step_id is not None and trace is not None:
                    await trace.finish_step(
                        intent_step_id,
                        status="failed",
                        attempt=intent_stats.get("attempts", 1),
                        retries=intent_stats.get("retries", 0),
                        error_code="model_unavailable",
                        error_message=str(error),
                        duration_ms=intent_stats.get("duration_ms"),
                    )
                raise
            except Exception as error:
                if intent_step_id is not None and trace is not None:
                    await trace.finish_step(
                        intent_step_id,
                        status="failed",
                        attempt=intent_stats.get("attempts", 1),
                        retries=intent_stats.get("retries", 0),
                        error_code="intent_error",
                        error_message=str(error),
                        duration_ms=intent_stats.get("duration_ms"),
                    )
                raise
            else:
                if intent_step_id is not None and trace is not None:
                    await trace.finish_step(
                        intent_step_id,
                        status="completed",
                        attempt=intent_stats.get("attempts", 1),
                        retries=intent_stats.get("retries", 0),
                        output_data=update.model_dump(mode="json", exclude_none=True),
                        duration_ms=intent_stats.get("duration_ms"),
                        metrics={
                            "input_tokens": intent_stats.get("input_tokens"),
                            "output_tokens": intent_stats.get("output_tokens"),
                            "model_name": intent_stats.get("model_name"),
                        },
                    )
        elif request.conditions is not None:
            update = request.conditions
        elif request.location is not None:
            update = DecisionRequest(longitude=request.location[0], latitude=request.location[1])

        if ("budget_per_person_fen" in clear_fields and update.budget_per_person_fen is not None
                or "radius_m" in clear_fields and update.radius_m is not None):
            raise IntentError("请在本轮选择取消条件或提供新值。")
        base = DecisionRequest() if request.reset else session.state.conditions
        explicit_conditions = merge_conditions(base, update, clear_fields=clear_fields)
        saved_clears = set() if request.reset else set(session.state.cleared_memory_fields)
        cleared_memory_fields = [
            name for name in ("budget_per_person_fen", "radius_m")
            if getattr(explicit_conditions, name) is None and (name in clear_fields or name in saved_clears)
        ]
        next_conditions = explicit_conditions
        memory_uses = []
        turn_limitations: list[str] = []
        budget_needs_clarification = (
            update.budget_per_person_fen is None and "budget_per_person_fen" not in clear_fields
            and (mentions_budget_amount(text_to_extract) or (edits is not None and awaiting_budget))
        )
        if budget_needs_clarification:
            turn_limitations.append("未识别到人均预算，本轮未按原文金额更新预算。")
        memory_read_failed = False
        memory_reader = getattr(session, "memory_context", None) if request.memory_enabled else None
        if memory_reader is not None:
            deadline = asyncio.timeout(_remaining(budget, started))
            try:
                async with deadline:
                    profile, candidates = await memory_reader()
            except asyncio.CancelledError:
                raise
            except SessionConflict:
                raise
            except TimeoutError as error:
                if deadline.expired():
                    raise RunLimitExceeded("timeout", "本轮运行时间已达上限。") from error
                _remaining(budget, started)
                memory_read_failed = True
                turn_limitations.append("长期记忆读取失败，本轮未应用长期记忆。")
            except Exception:
                _remaining(budget, started)
                memory_read_failed = True
                turn_limitations.append("长期记忆读取失败，本轮未应用长期记忆。")
            else:
                next_conditions, memory_uses = apply_memory(
                    explicit_conditions,
                    profile,
                    candidates,
                    skip_fields=frozenset(cleared_memory_fields),
                )
        previous_bill = None if request.reset else session.state.bill_amount_fen
        if "bill_amount_fen" in clear_fields:
            next_bill = None
        elif bill_amount_fen is not None:
            next_bill = bill_amount_fen
        else:
            next_bill = previous_bill
        previous_confirmed = (
            False if request.reset else session.state.conditions_confirmed
        )
        next_confirmed = (
            confirmation
            if confirmation is not None
            else previous_confirmed
        )
        confirmed_fingerprint = sha256(next_conditions.model_dump_json().encode()).hexdigest()
        previous_fingerprint = None if request.reset else session.state.confirmed_conditions_fingerprint
        conditions_changed = (confirmed_fingerprint != previous_fingerprint if previous_fingerprint is not None
                              else next_conditions != base)
        changed = conditions_changed or next_bill != previous_bill
        if (changed and confirmation is not True) or (edits is not None and next_bill is None):
            next_confirmed = False

        runner = run_multi_agent if orchestration == "multi_agent" else run_tool_agent
        runner_kwargs = _call_optional_kwargs(
            runner,
            {
                "model": model,
                "bill_amount_fen": next_bill,
                "budget": turn_context.budget,
                "conditions_confirmed": next_confirmed,
                "allowed_tools": allowed_tools,
                "trace": trace,
                "context": turn_context,
            },
        )
        try:
            missing = []
            question = ""
            if budget_needs_clarification:
                missing = ["budget_per_person_fen"]
                question = "你的人均预算上限是多少？也可以回复「不限预算」。"
            elif edits is not None and edits.conditions_confirmed and next_bill is None:
                missing = ["bill_amount_fen"]
                question = "试算前需要你给出整桌账单金额，例如「整桌账单 200 元」。"
            if missing:
                decision = initial_state(next_conditions, bill_amount_fen=next_bill,
                                         conditions_confirmed=next_confirmed) | {
                    "status": "needs_input", "missing": missing, "question": question,
                }
            else:
                decision = await runner(client, next_conditions, **runner_kwargs)
            status = decision.get("status")
            if status == "failed":
                for error in decision.get("errors", []):
                    if error["code"] == "timeout":
                        raise RunLimitExceeded("timeout", error["message"])
            if status not in {"needs_input", "completed", "failed"}:
                raise ValueError("决策图返回未知状态")
            if turn_limitations:
                decision = decision | {
                    "limitations": list(dict.fromkeys([*decision.get("limitations", []), *turn_limitations]))
                }

            now = datetime.now(timezone.utc)
            index = 1 if request.reset else len(session.state.turns) + 1
            trace_id = trace.trace_id if trace is not None else None
            record = TurnRecord(
                turn_index=index, user_text=request.text,
                conditions=explicit_conditions.model_copy(deep=True),
                bill_amount_fen=next_bill,
                conditions_confirmed=next_confirmed,
                orchestration=orchestration,
                trace_id=trace_id,
                status=status,
                missing=decision.get("missing", []),
                question=decision.get("question"),
                suggestion_count=len(decision.get("suggestions", [])),
                error_count=len(decision.get("errors", [])),
                created_at=now,
            )
            new_turns = [record] if request.reset else [*session.state.turns, record]
            result = TurnResult(
                session_id=session_id, turn_index=index,
                conditions=next_conditions.model_copy(deep=True),
                bill_amount_fen=next_bill,
                conditions_confirmed=next_confirmed,
                orchestration=orchestration,
                trace_id=trace_id,
                decision=decision,
                memory=memory_uses,
                explicit_conditions=explicit_conditions if next_conditions != explicit_conditions else None,
            )
            next_state = session.state.model_copy(update={
                "conditions": explicit_conditions.model_copy(deep=True),
                "bill_amount_fen": next_bill,
                "conditions_confirmed": next_confirmed,
                "confirmed_conditions_fingerprint": confirmed_fingerprint if next_confirmed else None,
                "cleared_memory_fields": cleared_memory_fields,
                "turns": new_turns,
                "updated_at": now,
            })
            episode = None
            if (
                memory_reader is not None
                and not memory_read_failed
                and status == "completed"
                and next_conditions == explicit_conditions
            ):
                episode = Episode.from_conditions(explicit_conditions, base, record.suggestion_count)
            if episode is None:
                await session.commit(next_state, result, key, reset=request.reset)
            else:
                await session.commit(next_state, result, key, reset=request.reset, episode=episode)
            if trace is not None:
                dec_errors = decision.get("errors", [])
                chosen = next(
                    (err for err in dec_errors if err.get("code") in TERMINAL_ERROR_CODES),
                    dec_errors[0] if dec_errors else None,
                )
                err_code = chosen.get("code") if status == "failed" and chosen else None
                err_msg = chosen.get("message") if status == "failed" and chosen else None
                await trace.finish_persistent(
                    status=status,
                    session_id=session_id,
                    error_code=err_code,
                    error_message=err_msg,
                    summary={
                        "turn_index": index,
                        "suggestion_count": record.suggestion_count,
                        "error_count": record.error_count,
                        "tool_calls": decision.get("tool_calls"),
                        "model_calls": turn_context.model_calls,
                        "delegates": turn_context.delegates,
                    },
                )
            return result
        except TraceWriteError:
            raise
        except RunLimitExceeded as error:
            if trace is not None:
                try:
                    await trace.finish_persistent(
                        status="timed_out" if error.code == "timeout" else "failed",
                        session_id=session_id,
                        error_code=error.code,
                        error_message=error.message,
                        summary={
                            "tool_calls": turn_context.tool_calls,
                            "model_calls": turn_context.model_calls,
                            "delegates": turn_context.delegates,
                        },
                    )
                except TraceWriteError:
                    pass
            raise
        except asyncio.CancelledError:
            if trace is not None:
                try:
                    await trace.finish_persistent(
                        status="cancelled",
                        session_id=session_id,
                        error_code="cancelled",
                        error_message="请求已取消。",
                    )
                except (asyncio.CancelledError, TraceWriteError):
                    pass
            raise
        except Exception as error:
            if trace is not None:
                try:
                    await trace.finish_persistent(
                        status="failed",
                        session_id=session_id,
                        error_code=getattr(error, "code", "internal_error"),
                        error_message=str(error),
                    )
                except TraceWriteError:
                    pass
            raise
