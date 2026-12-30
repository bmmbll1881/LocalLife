"""每轮运行的安全追踪：随机编号、固定允许列表、结构化日志与持久化步骤追踪。"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any
from uuid import uuid4


log = logging.getLogger("locallife.agent.turn")
TRACE_HEADER = "X-Trace-Id"
ORCHESTRATION_MODES = frozenset({"single_agent", "multi_agent", "agent"})
READ_ONLY_TOOLS = frozenset({
    "get_shop_evidence", "search_shops", "list_shop_types",
    "search_nearby_shops", "list_vouchers", "estimate_expense",
})
TRACE_SOURCES = frozenset({"business", "knowledge"})
ERROR_CODES = frozenset({
    "auth_error", "tool_forbidden", "budget_exceeded",
    "timeout", "transport", "http_status", "business_error", "invalid_response",
    "invalid_input", "internal_error", "tool_error",
    "max_turns_exceeded", "session_capacity", "model_unavailable", "intent_error",
    "cancelled", "idempotency_conflict", "idempotency_expired", "session_in_flight", "session_reset_in_progress",
    "verify_failed", "model_output_error", "model_call_error",
    "memory_changed", "unavailable", "malformed", "scope_denied", "knowledge_refused",
    "model_budget_exceeded", "delegate_budget_exceeded", "delegate_depth_exceeded",
    "unknown_tool", "tool_unavailable_for_conditions", "subtask_timeout",
    "voucher_snapshot_missing", "voucher_snapshot_changed",
    "too_many_shop_ids", "already_checked", "already_searched", "shop_already_checked",
    "choose_type_from_list_shop_types", "type_id_requires_location",
    "shop_ids_must_come_from_current_search", "shop_ids_must_meet_budget",
    "trace_write_failed", "interrupted_or_unknown",
})
REJECT_CATEGORY_BY_CODE: dict[str, str] = {
    # 工具边界矛盾（越权或违背当前输入条件）
    "tool_forbidden": "tool_policy",
    "tool_unavailable_for_conditions": "tool_policy",
    # 参数格式 / 数量越界
    "invalid_input": "input_schema",
    "too_many_shop_ids": "input_schema",
    # 状态 / 前置契约违反
    "already_checked": "state_order",
    "already_searched": "state_order",
    "shop_already_checked": "state_order",
    "voucher_snapshot_missing": "state_order",
    # 引用 / 范围越界
    "choose_type_from_list_shop_types": "grounding_scope",
    "type_id_requires_location": "grounding_scope",
    "shop_ids_must_come_from_current_search": "grounding_scope",
    "shop_ids_must_meet_budget": "grounding_scope",
}


def reject_category(code: str | None) -> str:
    if isinstance(code, str) and code in REJECT_CATEGORY_BY_CODE:
        return REJECT_CATEGORY_BY_CODE[code]
    return "contract_validation"


def safe_error(code):
    return code if isinstance(code, str) and code in ERROR_CODES else "tool_error"


class TurnTrace:
    max_events = 32

    def __init__(
        self,
        orchestration: str,
        *,
        trace_id: str | None = None,
        store: Any | None = None,
        user_id: int | None = None,
        session_id: str | None = None,
        model_name: str | None = None,
        auth_epoch: int = 0,
    ):
        self.trace_id = trace_id or uuid4().hex
        self.orchestration = orchestration if orchestration in ORCHESTRATION_MODES else "unknown"
        self.started = time.monotonic()
        self.events = []
        self.dropped = 0
        self.store = store
        self.user_id = user_id
        self.session_id = session_id
        self.model_name = model_name
        self.auth_epoch = auth_epoch
        self._seq = 0
        self._persisted_started = False
        self._persisted_finished = False
        self._seq_lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()

    def bind_orchestration(self, orchestration: str) -> None:
        self.orchestration = orchestration if orchestration in ORCHESTRATION_MODES else "unknown"

    def bind_context(
        self,
        *,
        store: Any | None = None,
        user_id: int | None = None,
        session_id: str | None = None,
        model_name: str | None = None,
        auth_epoch: int | None = None,
    ) -> None:
        if store is not None:
            self.store = store
        if user_id is not None:
            self.user_id = user_id
        if session_id is not None:
            self.session_id = session_id
        if model_name is not None:
            self.model_name = model_name
        if auth_epoch is not None:
            self.auth_epoch = auth_epoch

    async def ensure_started(
        self,
        *,
        session_id: str | None = None,
        model_name: str | None = None,
    ) -> None:
        if session_id is not None:
            self.session_id = session_id
        if model_name is not None:
            self.model_name = model_name
        if self.store is None or self.user_id is None:
            return
        async with self._start_lock:
            if self._persisted_started:
                return
            await self.store.create_trace(
                trace_id=self.trace_id,
                user_id=self.user_id,
                session_id=self.session_id,
                orchestration=self.orchestration,
                model=self.model_name,
                auth_epoch=self.auth_epoch,
            )
            self._persisted_started = True

    async def start_step(
        self,
        *,
        kind: str,
        agent_id: str,
        name: str,
        parent_step_id: str | None = None,
        attempt: int = 1,
        retries: int = 0,
        input_data: Any = None,
        metrics: dict[str, Any] | None = None,
    ) -> str:
        async with self._seq_lock:
            self._seq += 1
            seq = self._seq
            step_id = f"step-{seq}"
        if self.store is not None and self.user_id is not None:
            await self.ensure_started()
            await self.store.start_step(
                trace_id=self.trace_id,
                step_id=step_id,
                parent_step_id=parent_step_id,
                seq=seq,
                kind=kind,
                agent_id=agent_id,
                name=name,
                attempt=attempt,
                retries=retries,
                input_data=input_data,
                metrics=metrics,
            )
        return step_id

    async def finish_step(
        self,
        step_id: str | None,
        *,
        status: str,
        attempt: int | None = None,
        retries: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        output_data: Any = None,
        metrics: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> None:
        if not step_id or self.store is None or self.user_id is None or not self._persisted_started:
            return
        await self.store.finish_step(
            trace_id=self.trace_id,
            step_id=step_id,
            status=status,
            attempt=attempt,
            retries=retries,
            error_code=safe_error(error_code) if error_code is not None else None,
            error_message=error_message,
            output_data=output_data,
            metrics=metrics,
            duration_ms=duration_ms,
        )

    async def finish_persistent(
        self,
        *,
        status: str,
        session_id: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        summary: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> None:
        if self.store is None or self.user_id is None or self._persisted_finished:
            return
        if not self._persisted_started:
            if error_code == "trace_write_failed":
                return
            await self.ensure_started(session_id=session_id)
        safe_status = status if status in ("completed", "needs_input", "failed", "cancelled", "timed_out") else "failed"
        await self.store.finish_trace(
            trace_id=self.trace_id,
            status=safe_status,
            session_id=session_id or self.session_id,
            error_code=safe_error(error_code) if error_code is not None else None,
            error_message=error_message,
            summary=summary,
            duration_ms=duration_ms,
        )
        self._persisted_finished = True

    async def record_replay(self, original_trace_id: str, *, session_id: str | None = None) -> bool:
        if self.store is None or self.user_id is None:
            return False
        return await self.store.append_replay_event(
            trace_id=original_trace_id,
            user_id=self.user_id,
            replay_trace_id=self.trace_id,
            orchestration=self.orchestration,
            session_id=session_id or self.session_id,
            auth_epoch=self.auth_epoch,
        )

    def tool_finished(self, name, started, error, *, duration_ms=None, source="business"):
        if len(self.events) >= self.max_events:
            self.dropped += 1
            return
        elapsed = round((time.monotonic() - started) * 1000) if duration_ms is None else max(0, int(duration_ms))
        self.events.append({
            "tool": name if name in READ_ONLY_TOOLS else "unknown",
            "source": source if source in TRACE_SOURCES else "business",
            "duration_ms": elapsed,
            "error_code": safe_error(error) if error is not None else None,
        })

    def finish(self, status, errors=()):
        log.info("%s", json.dumps({
            "event": "agent_turn",
            "trace_id": self.trace_id,
            "orchestration": self.orchestration,
            "status": status if status in ("completed", "needs_input", "failed", "cancelled") else "failed",
            "duration_ms": round((time.monotonic() - self.started) * 1000),
            "tools": self.events,
            "dropped_tool_events": self.dropped,
            "error_codes": sorted({safe_error(code) for code in errors}),
        }, ensure_ascii=False))
