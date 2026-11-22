"""每轮运行的安全追踪：随机编号、固定允许列表和结构化日志。"""

import json
import logging
import time
from uuid import uuid4


log = logging.getLogger("locallife.agent.turn")
TRACE_HEADER = "X-Trace-Id"
READ_ONLY_TOOLS = frozenset({
    "get_shop_evidence", "search_shops", "list_shop_types",
    "search_nearby_shops", "list_vouchers", "estimate_expense",
})
ERROR_CODES = frozenset({
    "auth_error", "tool_forbidden", "budget_exceeded", "handoff_budget_exceeded",
    "timeout", "transport", "http_status", "business_error", "invalid_response",
    "invalid_input", "internal_error", "tool_error", "expert_failed",
    "max_turns_exceeded", "session_capacity", "model_unavailable", "intent_error",
    "cancelled", "idempotency_conflict", "session_in_flight", "session_reset_in_progress",
    "planner_fallback",
})


def safe_error(code):
    return code if isinstance(code, str) and code in ERROR_CODES else "tool_error"


class TurnTrace:
    max_events = 32

    def __init__(self, orchestration):
        self.trace_id = uuid4().hex
        self.orchestration = orchestration if orchestration in ("pipeline", "supervisor", "model_planner") else "unknown"
        self.started = time.monotonic()
        self.events = []
        self.dropped = 0

    def tool_finished(self, name, started, error):
        if len(self.events) >= self.max_events:
            self.dropped += 1
            return
        self.events.append({
            "tool": name if name in READ_ONLY_TOOLS else "unknown",
            "duration_ms": round((time.monotonic() - started) * 1000),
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
