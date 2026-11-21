"""MySQL 的轮次级存储及跨进程互斥。"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from hashlib import sha256

from sqlalchemy.exc import TimeoutError as PoolTimeout
from starlette.concurrency import run_in_threadpool

from app.agent.session import (
    SessionConflict, SessionLimitExceeded, SessionState, TurnKey, TurnResult,
)
from app.database import Database


SESSION = "user_id=:user AND session_id=CAST(CONVERT(:session USING utf8mb4) AS BINARY)"
EXPIRES = "TIMESTAMPADD(MICROSECOND, :ttl, UTC_TIMESTAMP(6))"


async def _sql(operation, *args):
    # A cancelled request must wait for its SQL worker before reusing or closing
    # the connection. The caller still receives cancellation after that worker.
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


class _MySQLTurn:
    def __init__(self, store, user_id, session_id):
        self.db = store.db
        self.lock_probe = store.lock_probe
        self.params = {"user": user_id, "session": session_id,
                       "ttl": round(store.ttl_seconds * 1_000_000)}
        lock_id = f"{self.db.engine.url.database}\0{user_id}\0{session_id}"
        self.lock_name = sha256(lock_id.encode("utf-8")).hexdigest()
        self.connection = None
        self.locked = False
        self.exists = False
        self.committed = False

    def _one(self, sql, **params):
        return self.db.one(sql, {**self.params, **params}, self.connection)

    def _execute(self, sql, **params):
        return self.db.execute(sql, {**self.params, **params}, self.connection)

    def lock(self):
        try:
            self.connection = self.db.engine.connect()
        except PoolTimeout:
            owner = self.lock_probe.one("SELECT IS_USED_LOCK(:name) AS owner", {"name": self.lock_name})
            if owner["owner"] is not None:
                raise SessionConflict("session_in_flight", "会话正在处理另一轮，请重试。") from None
            raise SessionLimitExceeded("session_capacity_exceeded", "会话容量已达上限。") from None
        try:
            row = self._one("SELECT GET_LOCK(:name, 0) AS acquired", name=self.lock_name)
        except Exception:
            self.connection.invalidate()
            raise
        if row["acquired"] is None:
            raise RuntimeError("无法取得 MySQL 会话锁")
        self.locked = row["acquired"] == 1
        return self.locked

    def open(self, auth_epoch):
        if not self.lock():
            raise SessionConflict("session_in_flight", "会话正在处理另一轮，请重试。")
        self.epoch = self._storage_epoch()
        if auth_epoch is not None and self.epoch != auth_epoch:
            raise SessionConflict("session_reset_in_progress", "示例库已重建，请重新登录后发起新轮次。")
        row = self._one(
            f"SELECT state_json, revision, expires_at <= UTC_TIMESTAMP(6) AS expired "
            f"FROM tb_agent_session WHERE {SESSION}"
        )
        if row and row["expired"]:
            self.delete_expired()
            row = None
        if row:
            self.exists = True
            self.revision = row["revision"]
            self.state = SessionState.model_validate_json(row["state_json"])
        else:
            self.revision = 0
            now = datetime.now(timezone.utc)
            self.state = SessionState(
                user_id=self.params["user"], session_id=self.params["session"],
                created_at=now, updated_at=now,
            )
        # Keep the named lock while releasing the transaction before tool calls.
        self.connection.commit()

    def _storage_epoch(self):
        row = self._one("SELECT epoch, resetting FROM tb_agent_storage WHERE id=1 LOCK IN SHARE MODE")
        if row["resetting"]:
            raise SessionConflict("session_reset_in_progress", "示例库正在重建，请重试。")
        return row["epoch"]

    def _check_storage_epoch(self):
        if self._storage_epoch() != self.epoch:
            raise SessionConflict("session_reset_in_progress", "示例库已重建，请重新登录后发起新轮次。")

    def delete_expired(self):
        self._execute(f"DELETE FROM tb_agent_session WHERE {SESSION} "
                      "AND expires_at <= UTC_TIMESTAMP(6)")

    def delete(self):
        self._check_storage_epoch()
        deleted = self._execute(f"DELETE FROM tb_agent_session WHERE {SESSION}")
        self.connection.commit()
        self.exists = False
        return bool(deleted)

    def _replay(self, key):
        self._check_storage_epoch()
        row = self._one(
            f"SELECT input_fingerprint, result_json FROM tb_agent_turn "
            f"WHERE {SESSION} AND key_digest=:digest",
            digest=key.digest,
        )
        self.connection.commit()
        if row is None:
            return None
        key.check(row["input_fingerprint"])
        return TurnResult.model_validate_json(row["result_json"])

    async def replay(self, key: TurnKey) -> TurnResult | None:
        return await _sql(self._replay, key)

    def _commit(self, state, result, key, reset):
        # SQLAlchemy may reconnect an invalidated connection after rollback.
        # A new MySQL connection must never publish a turn run under the old lock.
        owner = self._one("SELECT IS_USED_LOCK(:name) = CONNECTION_ID() AS owns_lock",
                          name=self.lock_name)
        if owner["owns_lock"] != 1:
            raise SessionConflict("session_in_flight", "会话锁已失效，请重试整轮。")
        self._check_storage_epoch()
        revision = self.revision + 1
        snapshot = state.model_dump_json()
        if self.exists:
            updated = self._execute(
                f"UPDATE tb_agent_session SET state_json=:state, revision=:revision, "
                f"expires_at={EXPIRES} WHERE {SESSION} AND revision=:previous",
                state=snapshot, revision=revision, previous=self.revision,
            )
            if updated != 1:
                raise SessionConflict("session_in_flight", "会话已更新，请重试整轮。")
        else:
            self._execute("INSERT INTO tb_agent_session "
                          "(user_id, session_id, revision, state_json, expires_at) "
                          "VALUES (:user, CAST(CONVERT(:session USING utf8mb4) AS BINARY), "
                          f":revision, :state, {EXPIRES})", state=snapshot, revision=revision)
        if reset:
            # Keep keyed receipts for retries until the session expires.
            self._execute(f"DELETE FROM tb_agent_turn WHERE {SESSION} AND key_digest IS NULL")
        self._execute(
            "INSERT INTO tb_agent_turn "
            "(user_id, session_id, revision, key_digest, input_fingerprint, result_json) "
            "VALUES (:user, CAST(CONVERT(:session USING utf8mb4) AS BINARY), "
            ":revision, :digest, :fingerprint, :result)",
            revision=revision, result=result.model_dump_json(),
            digest=key.digest if key else None, fingerprint=key.fingerprint if key else None,
        )
        self.connection.commit()
        self.committed = True

    async def commit(self, state: SessionState, result: TurnResult,
                     key: TurnKey | None, *, reset: bool):
        await _sql(self._commit, state, result, key, reset)

    def close(self):
        if self.connection is None:
            return
        try:
            self.connection.rollback()
            if self.locked and not self.connection.invalidated:
                if self.exists and not self.committed:
                    row = self._one("SELECT epoch, resetting FROM tb_agent_storage "
                                    "WHERE id=1 LOCK IN SHARE MODE")
                    if not row["resetting"] and row["epoch"] == self.epoch:
                        self._execute(f"UPDATE tb_agent_session SET expires_at={EXPIRES} WHERE {SESSION} "
                                      "AND IS_USED_LOCK(:name) = CONNECTION_ID()", name=self.lock_name)
                    self.connection.commit()
                self._one("SELECT RELEASE_LOCK(:name) AS released", name=self.lock_name)
        except Exception:
            # Never put a connection with a possibly held named lock back in the pool.
            self.connection.invalidate()
        finally:
            self.connection.close()


class MySQLSessionStore:
    """Use a dedicated pool so in-flight turns cannot starve the business APIs."""

    def __init__(self, db: Database, *, lock_probe: Database, max_turns: int = 20, ttl_seconds: float = 3600):
        if max_turns < 1 or ttl_seconds <= 0:
            raise ValueError("轮次和 TTL 参数必须为正数")
        self.db = db
        self.lock_probe = lock_probe
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds

    @asynccontextmanager
    async def acquire(self, user_id: int, session_id: str, *, auth_epoch: int | None = None):
        turn = _MySQLTurn(self, user_id, session_id)
        try:
            await _sql(turn.open, auth_epoch)
            yield turn
        finally:
            await _sql(turn.close)

    async def delete(self, user_id: int, session_id: str) -> bool:
        try:
            async with self.acquire(user_id, session_id) as turn:
                return await _sql(turn.delete)
        except SessionConflict:
            return False

    def prune_expired(self):
        rows = self.db.rows(
            "SELECT user_id, CONVERT(session_id USING utf8mb4) AS session_id FROM tb_agent_session "
            "WHERE expires_at <= UTC_TIMESTAMP(6) ORDER BY expires_at LIMIT 100"
        )
        for row in rows:
            turn = _MySQLTurn(self, row["user_id"], row["session_id"])
            try:
                if turn.lock():
                    turn.delete_expired()
                    turn.connection.commit()
            finally:
                turn.close()
