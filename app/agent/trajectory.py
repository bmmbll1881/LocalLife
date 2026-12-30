"""可选轨迹采集钩子：仅在配置目录时将模型调用写入 JSONL，不影响生产追踪。"""

from __future__ import annotations

from contextvars import ContextVar, Token
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage


TRAJECTORY_DIR_ENV = "LOCALLIFE_AGENT_TRAJECTORY_DIR"
SCHEMA_VERSION = 1
logger = logging.getLogger("locallife.agent.trajectory")
current_trajectory: ContextVar["TrajectoryRecorder | None"] = ContextVar(
    "locallife_agent_trajectory",
    default=None,
)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return str(value)
    return value


def serialize_tool_calls(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    calls: list[dict[str, Any]] = []
    for call in raw:
        if not isinstance(call, dict):
            calls.append({"id": None, "name": None, "args": _json_safe(call)})
            continue
        entry: dict[str, Any] = {
            "id": call.get("id"),
            "name": call.get("name"),
            "args": _json_safe(call.get("args")),
        }
        if call.get("error") is not None:
            entry["error"] = str(call.get("error"))
        calls.append(entry)
    return calls


def serialize_message(message: Any) -> dict[str, Any]:
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": _json_safe(message.content)}
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": _json_safe(message.content)}
    if isinstance(message, AIMessage):
        record: dict[str, Any] = {
            "role": "assistant",
            "content": _json_safe(message.content),
            "tool_calls": serialize_tool_calls(getattr(message, "tool_calls", None)),
        }
        invalid = serialize_tool_calls(getattr(message, "invalid_tool_calls", None))
        if invalid:
            record["invalid_tool_calls"] = invalid
        return record
    if isinstance(message, ToolMessage):
        record = {
            "role": "tool",
            "content": _json_safe(message.content),
            "tool_call_id": getattr(message, "tool_call_id", None),
        }
        name = getattr(message, "name", None)
        if name is not None:
            record["name"] = name
        return record
    if isinstance(message, dict):
        return {"role": str(message.get("role") or "unknown"), "content": _json_safe(message.get("content"))}
    name = type(message).__name__
    role = "assistant" if name == "AIMessage" else "unknown"
    return {"role": role, "content": _json_safe(getattr(message, "content", None))}


class TrajectoryRecorder:
    def __init__(
        self,
        directory: Path,
        *,
        trace_id: str | None,
        session_id: str | None,
        user_id: int | None,
    ):
        self.directory = directory
        self.trace_id = trace_id or "no-trace"
        self.session_id = session_id
        self.user_id = user_id
        self._seq = 0
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", self.trace_id)
        return self.directory / f"{safe}.jsonl"

    def record(self, kind: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            event: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "kind": kind,
                "trace_id": self.trace_id,
                "session_id": self.session_id,
                "user_id": self.user_id,
                "seq": self._seq,
            }
            event.update(payload)
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            except (OSError, TypeError, ValueError) as error:
                logger.warning("trajectory_capture_write_failed: %s", type(error).__name__)


def begin_turn(
    *,
    trace_id: str | None,
    session_id: str | None,
    user_id: int | None,
) -> Token | None:
    directory = os.getenv(TRAJECTORY_DIR_ENV, "").strip()
    if not directory:
        return None
    recorder = TrajectoryRecorder(
        Path(directory),
        trace_id=trace_id,
        session_id=session_id,
        user_id=user_id,
    )
    return current_trajectory.set(recorder)


def end_turn(token: Token | None) -> None:
    if token is not None:
        current_trajectory.reset(token)


def record_intent_call(
    *,
    system: str,
    user: str,
    content: Any,
    model_name: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    status: str = "completed",
) -> None:
    recorder = current_trajectory.get()
    if recorder is None:
        return
    recorder.record("intent_model_call", {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "response": {"role": "assistant", "content": _json_safe(content)},
        "model_name": model_name,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "status": status,
    })


def record_agent_model_call(
    *,
    step_name: str,
    repair: int,
    tools: list[dict[str, Any]],
    messages: list[Any],
    response: Any,
    model_name: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    status: str = "completed",
) -> None:
    recorder = current_trajectory.get()
    if recorder is None:
        return
    recorder.record("agent_model_call", {
        "step_name": step_name,
        "repair": repair,
        "tools": _json_safe(tools),
        "messages": [serialize_message(message) for message in messages],
        "response": serialize_message(response),
        "model_name": model_name,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "status": status,
    })
