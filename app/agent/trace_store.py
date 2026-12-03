"""Agent 执行全链路持久化追踪存储：独立短事务落库与脱敏截断读取。"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from typing import Any, Protocol

from starlette.concurrency import run_in_threadpool

from app.database import Database


TRACE_TTL_DAYS = 30
MAX_TRACE_JSON_BYTES = 16 * 1024

STATUS_LABELS = {
    "completed": "已完成",
    "failed": "失败",
    "timed_out": "超时",
    "rejected": "已拒绝",
    "skipped": "已跳过",
    "interrupted_or_unknown": "中断或结果未知",
}


class TraceWriteError(RuntimeError):
    """追踪写入失败时抛出，调用方必须停止后续模型与工具调用。"""

    def __init__(self, message: str = "追踪写入失败，已中止后续模型与工具调用。"):
        super().__init__(message)
        self.code = "trace_write_failed"
        self.message = message


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat()


def _truncate_text(value: str | None, limit: int = 1024) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _serialize_json(value: Any, *, max_bytes: int = MAX_TRACE_JSON_BYTES) -> str | None:
    if value is None:
        return None
    serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    encoded = serialized.encode("utf-8")
    if len(encoded) <= max_bytes:
        return serialized
    preview_chars = max(64, max_bytes // 3)
    while True:
        wrapper = json.dumps(
            {
                "truncated": True,
                "original_bytes": len(encoded),
                "preview": serialized[:preview_chars],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if len(wrapper.encode("utf-8")) <= max_bytes or preview_chars <= 16:
            return wrapper
        preview_chars //= 2


def _parse_json(raw: str | None) -> Any:
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return raw


def _display_status(raw_status: str) -> tuple[str, str]:
    status = "interrupted_or_unknown" if raw_status == "started" else raw_status
    return status, STATUS_LABELS.get(status, status)


def _assemble_trace_view(trace_row: dict[str, Any], step_rows: list[dict[str, Any]]) -> dict[str, Any]:
    children_by_parent: dict[str, list[str]] = {}
    for row in step_rows:
        parent_id = row.get("parent_step_id")
        if parent_id:
            children_by_parent.setdefault(parent_id, []).append(row["step_id"])

    steps = []
    for row in step_rows:
        step_status, step_label = _display_status(row["status"])
        steps.append({
            "step_id": row["step_id"],
            "parent_step_id": row["parent_step_id"],
            "children_step_ids": list(children_by_parent.get(row["step_id"], ())),
            "seq": int(row["seq"]),
            "kind": row["kind"],
            "agent_id": row["agent_id"],
            "name": row["name"],
            "status": step_status,
            "status_label": step_label,
            "attempt": int(row["attempt"]),
            "retries": int(row["retries"]),
            "error_code": row["error_code"],
            "error_message": row["error_message"],
            "input": _parse_json(row["input_json"]),
            "output": _parse_json(row["output_json"]),
            "metrics": _parse_json(row["metrics_json"]),
            "started_at": _iso_utc(row["started_at"]),
            "finished_at": _iso_utc(row["finished_at"]),
            "duration_ms": int(row["duration_ms"]) if row["duration_ms"] is not None else None,
        })

    trace_status, trace_label = _display_status(trace_row["status"])
    session_raw = trace_row["session_id"]
    if isinstance(session_raw, (bytes, bytearray)):
        session_id = bytes(session_raw).decode("utf-8", errors="replace")
    else:
        session_id = session_raw

    return {
        "trace_id": trace_row["trace_id"],
        "user_id": int(trace_row["user_id"]),
        "session_id": session_id,
        "orchestration": trace_row["orchestration"],
        "status": trace_status,
        "status_label": trace_label,
        "model": trace_row["model"],
        "error_code": trace_row["error_code"],
        "error_message": trace_row["error_message"],
        "summary": _parse_json(trace_row["summary_json"]),
        "started_at": _iso_utc(trace_row["started_at"]),
        "finished_at": _iso_utc(trace_row["finished_at"]),
        "duration_ms": int(trace_row["duration_ms"]) if trace_row["duration_ms"] is not None else None,
        "expires_at": _iso_utc(trace_row["expires_at"]),
        "steps": steps,
    }


async def _sql(operation, *args):
    task = asyncio.create_task(run_in_threadpool(operation, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise


class TraceStore(Protocol):
    async def create_trace(
        self,
        *,
        trace_id: str,
        user_id: int,
        session_id: str | None,
        orchestration: str,
        model: str | None,
        auth_epoch: int = 0,
    ) -> None: ...

    async def start_step(
        self,
        *,
        trace_id: str,
        step_id: str,
        parent_step_id: str | None,
        seq: int,
        kind: str,
        agent_id: str,
        name: str,
        attempt: int = 1,
        retries: int = 0,
        input_data: Any = None,
        metrics: dict[str, Any] | None = None,
    ) -> None: ...

    async def finish_step(
        self,
        *,
        trace_id: str,
        step_id: str,
        status: str,
        attempt: int | None = None,
        retries: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        output_data: Any = None,
        metrics: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> None: ...

    async def finish_trace(
        self,
        *,
        trace_id: str,
        status: str,
        session_id: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        summary: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> None: ...

    async def append_replay_event(
        self,
        *,
        trace_id: str,
        user_id: int,
        replay_trace_id: str,
        orchestration: str,
        session_id: str | None,
        auth_epoch: int | None = None,
    ) -> bool: ...

    async def get_trace(
        self,
        trace_id: str,
        *,
        user_id: int,
        auth_epoch: int | None = None,
    ) -> dict[str, Any] | None: ...


class InMemoryTraceStore:
    """单进程测试与本地无 DB 运行时的内存追踪存储。"""

    def __init__(self, *, ttl_days: int = TRACE_TTL_DAYS):
        self.ttl_days = ttl_days
        self._traces: dict[str, dict[str, Any]] = {}
        self._steps: dict[str, list[dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

    async def create_trace(
        self,
        *,
        trace_id: str,
        user_id: int,
        session_id: str | None,
        orchestration: str,
        model: str | None,
        auth_epoch: int = 0,
    ) -> None:
        async with self._lock:
            now = _utc_now()
            if trace_id in self._traces:
                raise TraceWriteError(f"追踪编号已存在：{trace_id}")
            self._traces[trace_id] = {
                "trace_id": trace_id,
                "user_id": user_id,
                "session_id": session_id,
                "auth_epoch": auth_epoch,
                "orchestration": orchestration,
                "status": "started",
                "model": model,
                "error_code": None,
                "error_message": None,
                "summary_json": None,
                "started_at": now,
                "finished_at": None,
                "duration_ms": None,
                "expires_at": now + timedelta(days=self.ttl_days),
            }
            self._steps[trace_id] = []

    async def start_step(
        self,
        *,
        trace_id: str,
        step_id: str,
        parent_step_id: str | None,
        seq: int,
        kind: str,
        agent_id: str,
        name: str,
        attempt: int = 1,
        retries: int = 0,
        input_data: Any = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        async with self._lock:
            if trace_id not in self._traces:
                raise TraceWriteError(f"追踪不存在：{trace_id}")
            steps = self._steps[trace_id]
            if any(row["step_id"] == step_id for row in steps):
                raise TraceWriteError(f"步骤编号已存在：{step_id}")
            steps.append({
                "trace_id": trace_id,
                "step_id": step_id,
                "parent_step_id": parent_step_id,
                "seq": seq,
                "kind": kind,
                "agent_id": agent_id,
                "name": name,
                "status": "started",
                "attempt": attempt,
                "retries": retries,
                "error_code": None,
                "error_message": None,
                "input_json": _serialize_json(input_data),
                "output_json": None,
                "metrics_json": _serialize_json(metrics),
                "started_at": _utc_now(),
                "finished_at": None,
                "duration_ms": None,
            })

    async def finish_step(
        self,
        *,
        trace_id: str,
        step_id: str,
        status: str,
        attempt: int | None = None,
        retries: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        output_data: Any = None,
        metrics: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> None:
        async with self._lock:
            steps = self._steps.get(trace_id)
            if steps is None:
                raise TraceWriteError(f"追踪不存在：{trace_id}")
            target = next((row for row in steps if row["step_id"] == step_id), None)
            if target is None:
                raise TraceWriteError(f"步骤不存在：{step_id}")
            now = _utc_now()
            computed_ms = (
                int((now - target["started_at"]).total_seconds() * 1000)
                if duration_ms is None
                else max(0, int(duration_ms))
            )
            target["status"] = status
            if attempt is not None:
                target["attempt"] = attempt
            if retries is not None:
                target["retries"] = retries
            target["error_code"] = error_code
            target["error_message"] = _truncate_text(error_message)
            if output_data is not None:
                target["output_json"] = _serialize_json(output_data)
            if metrics is not None:
                target["metrics_json"] = _serialize_json(metrics)
            target["finished_at"] = now
            target["duration_ms"] = computed_ms

    async def finish_trace(
        self,
        *,
        trace_id: str,
        status: str,
        session_id: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        summary: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> None:
        async with self._lock:
            row = self._traces.get(trace_id)
            if row is None:
                raise TraceWriteError(f"追踪不存在：{trace_id}")
            now = _utc_now()
            if session_id is not None and row["session_id"] is None:
                row["session_id"] = session_id
            row["status"] = status
            row["error_code"] = error_code
            row["error_message"] = _truncate_text(error_message)
            if summary is not None:
                row["summary_json"] = _serialize_json(summary)
            row["finished_at"] = now
            row["duration_ms"] = (
                int((now - row["started_at"]).total_seconds() * 1000)
                if duration_ms is None
                else max(0, int(duration_ms))
            )

    async def append_replay_event(
        self,
        *,
        trace_id: str,
        user_id: int,
        replay_trace_id: str,
        orchestration: str,
        session_id: str | None,
        auth_epoch: int | None = None,
    ) -> bool:
        async with self._lock:
            row = self._traces.get(trace_id)
            if row is None or row["user_id"] != user_id or row["expires_at"] <= _utc_now():
                return False
            if auth_epoch is not None and row["auth_epoch"] != auth_epoch:
                return False
            steps = self._steps[trace_id]
            next_seq = max((int(s["seq"]) for s in steps), default=0) + 1
            now = _utc_now()
            steps.append({
                "trace_id": trace_id,
                "step_id": f"replay-{next_seq}",
                "parent_step_id": None,
                "seq": next_seq,
                "kind": "replay",
                "agent_id": "session",
                "name": "idempotent_replay",
                "status": "completed",
                "attempt": 1,
                "retries": 0,
                "error_code": None,
                "error_message": None,
                "input_json": _serialize_json({
                    "replay_request_trace_id": replay_trace_id,
                    "orchestration": orchestration,
                    "session_id": session_id,
                }),
                "output_json": _serialize_json({
                    "replayed": True,
                    "original_trace_id": trace_id,
                }),
                "metrics_json": _serialize_json({
                    "model_calls": 0,
                    "tool_calls": 0,
                    "replayed": True,
                }),
                "started_at": now,
                "finished_at": now,
                "duration_ms": 0,
            })
            return True

    async def get_trace(
        self,
        trace_id: str,
        *,
        user_id: int,
        auth_epoch: int | None = None,
    ) -> dict[str, Any] | None:
        async with self._lock:
            row = self._traces.get(trace_id)
            if row is None or row["user_id"] != user_id or row["expires_at"] <= _utc_now():
                return None
            if auth_epoch is not None and row["auth_epoch"] != auth_epoch:
                return None
            steps = sorted(self._steps.get(trace_id, ()), key=lambda item: item["seq"])
            return _assemble_trace_view(row, steps)

    def prune_expired(self) -> int:
        now = _utc_now()
        expired = [tid for tid, row in self._traces.items() if row["expires_at"] <= now]
        for tid in expired:
            self._traces.pop(tid, None)
            self._steps.pop(tid, None)
        return len(expired)


class MySQLTraceStore:
    """使用独立短事务的 MySQL 追踪存储；每步提交后即使主请求超时或失败也可持久化追踪。"""

    def __init__(self, db: Database, *, ttl_days: int = TRACE_TTL_DAYS):
        self.db = db
        self.ttl_days = ttl_days

    def _create_trace_sync(
        self,
        trace_id: str,
        user_id: int,
        session_id: str | None,
        orchestration: str,
        model: str | None,
        auth_epoch: int,
    ) -> None:
        try:
            with self.db.transaction() as conn:
                self.db.execute(
                    "INSERT INTO tb_agent_trace "
                    "(trace_id, user_id, session_id, auth_epoch, orchestration, status, model, "
                    "started_at, expires_at) "
                    "VALUES (:trace_id, :user_id, "
                    "CASE WHEN :session_id IS NULL THEN NULL ELSE CAST(CONVERT(:session_id USING utf8mb4) AS BINARY) END, "
                    ":auth_epoch, :orchestration, 'started', :model, UTC_TIMESTAMP(6), "
                    "TIMESTAMPADD(DAY, :ttl_days, UTC_TIMESTAMP(6)))",
                    {
                        "trace_id": trace_id,
                        "user_id": user_id,
                        "session_id": session_id,
                        "auth_epoch": auth_epoch,
                        "orchestration": orchestration,
                        "model": _truncate_text(model, 128),
                        "ttl_days": self.ttl_days,
                    },
                    conn,
                )
        except Exception as error:
            raise TraceWriteError(f"写入追踪主记录失败：{error}") from error

    def _start_step_sync(
        self,
        trace_id: str,
        step_id: str,
        parent_step_id: str | None,
        seq: int,
        kind: str,
        agent_id: str,
        name: str,
        attempt: int,
        retries: int,
        input_json: str | None,
        metrics_json: str | None,
    ) -> None:
        try:
            with self.db.transaction() as conn:
                self.db.execute(
                    "INSERT INTO tb_agent_trace_step "
                    "(trace_id, step_id, parent_step_id, seq, kind, agent_id, name, status, "
                    "attempt, retries, input_json, metrics_json, started_at) "
                    "VALUES (:trace_id, :step_id, :parent_step_id, :seq, :kind, :agent_id, :name, 'started', "
                    ":attempt, :retries, :input_json, :metrics_json, UTC_TIMESTAMP(6))",
                    {
                        "trace_id": trace_id,
                        "step_id": step_id,
                        "parent_step_id": parent_step_id,
                        "seq": seq,
                        "kind": kind,
                        "agent_id": _truncate_text(agent_id, 64),
                        "name": _truncate_text(name, 128),
                        "attempt": attempt,
                        "retries": retries,
                        "input_json": input_json,
                        "metrics_json": metrics_json,
                    },
                    conn,
                )
        except Exception as error:
            raise TraceWriteError(f"写入追踪步骤失败：{error}") from error

    def _finish_step_sync(
        self,
        trace_id: str,
        step_id: str,
        status: str,
        attempt: int | None,
        retries: int | None,
        error_code: str | None,
        error_message: str | None,
        output_json: str | None,
        metrics_json: str | None,
        duration_ms: int | None,
    ) -> None:
        try:
            with self.db.transaction() as conn:
                res = self.db.execute(
                    "UPDATE tb_agent_trace_step SET "
                    "status=:status, "
                    "attempt=COALESCE(:attempt, attempt), "
                    "retries=COALESCE(:retries, retries), "
                    "error_code=:error_code, "
                    "error_message=:error_message, "
                    "output_json=COALESCE(:output_json, output_json), "
                    "metrics_json=COALESCE(:metrics_json, metrics_json), "
                    "finished_at=UTC_TIMESTAMP(6), "
                    "duration_ms=COALESCE(:duration_ms, CAST(GREATEST(0, TIMESTAMPDIFF(MICROSECOND, started_at, UTC_TIMESTAMP(6))) / 1000 AS UNSIGNED)) "
                    "WHERE trace_id=:trace_id AND step_id=:step_id",
                    {
                        "trace_id": trace_id,
                        "step_id": step_id,
                        "status": status,
                        "attempt": attempt,
                        "retries": retries,
                        "error_code": _truncate_text(error_code, 64),
                        "error_message": _truncate_text(error_message),
                        "output_json": output_json,
                        "metrics_json": metrics_json,
                        "duration_ms": max(0, int(duration_ms)) if duration_ms is not None else None,
                    },
                    conn,
                )
                if res == 0:
                    raise TraceWriteError(f"更新追踪步骤失败，未找到步骤：{step_id}")
        except TraceWriteError:
            raise
        except Exception as error:
            raise TraceWriteError(f"更新追踪步骤失败：{error}") from error

    def _finish_trace_sync(
        self,
        trace_id: str,
        status: str,
        session_id: str | None,
        error_code: str | None,
        error_message: str | None,
        summary_json: str | None,
        duration_ms: int | None,
    ) -> None:
        try:
            with self.db.transaction() as conn:
                res = self.db.execute(
                    "UPDATE tb_agent_trace SET "
                    "status=:status, "
                    "session_id=COALESCE(session_id, CASE WHEN :session_id IS NULL THEN NULL ELSE CAST(CONVERT(:session_id USING utf8mb4) AS BINARY) END), "
                    "error_code=:error_code, "
                    "error_message=:error_message, "
                    "summary_json=COALESCE(:summary_json, summary_json), "
                    "finished_at=UTC_TIMESTAMP(6), "
                    "duration_ms=COALESCE(:duration_ms, CAST(GREATEST(0, TIMESTAMPDIFF(MICROSECOND, started_at, UTC_TIMESTAMP(6))) / 1000 AS UNSIGNED)) "
                    "WHERE trace_id=:trace_id",
                    {
                        "trace_id": trace_id,
                        "status": status,
                        "session_id": session_id,
                        "error_code": _truncate_text(error_code, 64),
                        "error_message": _truncate_text(error_message),
                        "summary_json": summary_json,
                        "duration_ms": max(0, int(duration_ms)) if duration_ms is not None else None,
                    },
                    conn,
                )
                if res == 0:
                    raise TraceWriteError(f"更新追踪主记录失败，未找到追踪：{trace_id}")
        except TraceWriteError:
            raise
        except Exception as error:
            raise TraceWriteError(f"更新追踪主记录失败：{error}") from error

    def _append_replay_sync(
        self,
        trace_id: str,
        user_id: int,
        replay_trace_id: str,
        orchestration: str,
        session_id: str | None,
        auth_epoch: int | None,
    ) -> bool:
        try:
            with self.db.transaction() as conn:
                trace_row = self.db.one(
                    "SELECT trace_id, user_id, auth_epoch, expires_at > UTC_TIMESTAMP(6) AS active "
                    "FROM tb_agent_trace WHERE trace_id=:trace_id FOR UPDATE",
                    {"trace_id": trace_id},
                    conn,
                )
                if not trace_row or not trace_row["active"] or int(trace_row["user_id"]) != user_id:
                    return False
                if auth_epoch is not None and int(trace_row["auth_epoch"]) != auth_epoch:
                    return False
                seq_row = self.db.one(
                    "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM tb_agent_trace_step WHERE trace_id=:trace_id",
                    {"trace_id": trace_id},
                    conn,
                )
                next_seq = int(seq_row["max_seq"]) + 1
                self.db.execute(
                    "INSERT INTO tb_agent_trace_step "
                    "(trace_id, step_id, parent_step_id, seq, kind, agent_id, name, status, "
                    "attempt, retries, input_json, output_json, metrics_json, started_at, finished_at, duration_ms) "
                    "VALUES (:trace_id, :step_id, NULL, :seq, 'replay', 'session', 'idempotent_replay', 'completed', "
                    "1, 0, :input_json, :output_json, :metrics_json, UTC_TIMESTAMP(6), UTC_TIMESTAMP(6), 0)",
                    {
                        "trace_id": trace_id,
                        "step_id": f"replay-{next_seq}",
                        "seq": next_seq,
                        "input_json": _serialize_json({
                            "replay_request_trace_id": replay_trace_id,
                            "orchestration": orchestration,
                            "session_id": session_id,
                        }),
                        "output_json": _serialize_json({
                            "replayed": True,
                            "original_trace_id": trace_id,
                        }),
                        "metrics_json": _serialize_json({
                            "model_calls": 0,
                            "tool_calls": 0,
                            "replayed": True,
                        }),
                    },
                    conn,
                )
                return True
        except Exception as error:
            raise TraceWriteError(f"写入重放追踪事件失败：{error}") from error

    def _get_trace_sync(
        self,
        trace_id: str,
        user_id: int,
        auth_epoch: int | None,
    ) -> dict[str, Any] | None:
        trace_row = self.db.one(
            "SELECT trace_id, user_id, session_id, auth_epoch, orchestration, status, model, "
            "error_code, error_message, summary_json, started_at, finished_at, duration_ms, expires_at "
            "FROM tb_agent_trace "
            "WHERE trace_id=:trace_id AND user_id=:user_id AND expires_at > UTC_TIMESTAMP(6)",
            {"trace_id": trace_id, "user_id": user_id},
        )
        if not trace_row:
            return None
        if auth_epoch is not None and int(trace_row["auth_epoch"]) != auth_epoch:
            return None
        step_rows = self.db.rows(
            "SELECT step_id, parent_step_id, seq, kind, agent_id, name, status, attempt, retries, "
            "error_code, error_message, input_json, output_json, metrics_json, started_at, finished_at, duration_ms "
            "FROM tb_agent_trace_step WHERE trace_id=:trace_id ORDER BY seq ASC, id ASC",
            {"trace_id": trace_id},
        )
        return _assemble_trace_view(trace_row, step_rows)

    async def create_trace(
        self,
        *,
        trace_id: str,
        user_id: int,
        session_id: str | None,
        orchestration: str,
        model: str | None,
        auth_epoch: int = 0,
    ) -> None:
        await _sql(self._create_trace_sync, trace_id, user_id, session_id, orchestration, model, auth_epoch)

    async def start_step(
        self,
        *,
        trace_id: str,
        step_id: str,
        parent_step_id: str | None,
        seq: int,
        kind: str,
        agent_id: str,
        name: str,
        attempt: int = 1,
        retries: int = 0,
        input_data: Any = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        await _sql(
            self._start_step_sync,
            trace_id,
            step_id,
            parent_step_id,
            seq,
            kind,
            agent_id,
            name,
            attempt,
            retries,
            _serialize_json(input_data),
            _serialize_json(metrics),
        )

    async def finish_step(
        self,
        *,
        trace_id: str,
        step_id: str,
        status: str,
        attempt: int | None = None,
        retries: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        output_data: Any = None,
        metrics: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> None:
        await _sql(
            self._finish_step_sync,
            trace_id,
            step_id,
            status,
            attempt,
            retries,
            error_code,
            error_message,
            _serialize_json(output_data),
            _serialize_json(metrics),
            duration_ms,
        )

    async def finish_trace(
        self,
        *,
        trace_id: str,
        status: str,
        session_id: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        summary: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> None:
        await _sql(
            self._finish_trace_sync,
            trace_id,
            status,
            session_id,
            error_code,
            error_message,
            _serialize_json(summary),
            duration_ms,
        )

    async def append_replay_event(
        self,
        *,
        trace_id: str,
        user_id: int,
        replay_trace_id: str,
        orchestration: str,
        session_id: str | None,
        auth_epoch: int | None = None,
    ) -> bool:
        return await _sql(
            self._append_replay_sync,
            trace_id,
            user_id,
            replay_trace_id,
            orchestration,
            session_id,
            auth_epoch,
        )

    async def get_trace(
        self,
        trace_id: str,
        *,
        user_id: int,
        auth_epoch: int | None = None,
    ) -> dict[str, Any] | None:
        return await _sql(self._get_trace_sync, trace_id, user_id, auth_epoch)

    def prune_expired(self) -> int:
        with self.db.transaction() as conn:
            res = self.db.execute(
                "DELETE FROM tb_agent_trace WHERE expires_at <= UTC_TIMESTAMP(6)",
                {},
                conn,
            )
            return int(res or 0)
