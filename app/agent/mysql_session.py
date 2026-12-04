"""MySQL 的轮次级存储及跨进程互斥。"""

import asyncio
import base64
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json

from sqlalchemy.exc import TimeoutError as PoolTimeout
from starlette.concurrency import run_in_threadpool

from app.agent.memory import (
    EPISODE_TTL_DAYS, PROFILE_TTL_DAYS, RECALL_CANDIDATES, Episode, MemoryItem,
    MemoryProfile, MemorySource, memory_vector,
)
from app.agent.session import (
    SessionConflict, SessionLimitExceeded, SessionState, TurnKey, TurnResult,
)
from app.database import Database


SESSION = "user_id=:user AND session_id=CAST(CONVERT(:session USING utf8mb4) AS BINARY)"
EXPIRES = "TIMESTAMPADD(MICROSECOND, :ttl, UTC_TIMESTAMP(6))"
ACTIVE_MEMORY = "user_id=:user AND expires_at > UTC_TIMESTAMP(6)"
MEMORY_COLUMNS = "id, kind, payload, source_json, updated_at, expires_at"


def _encode_session_cursor(expires_at: datetime, session_id: str) -> str:
    raw = json.dumps(
        [expires_at.astimezone(timezone.utc).isoformat(), session_id],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_session_cursor(cursor: str) -> tuple[datetime, str]:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        decoded = base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
        payload = json.loads(decoded.decode("utf-8"))
    except Exception as error:
        raise ValueError("会话分页游标无效。") from error
    if (
        not isinstance(payload, list)
        or len(payload) != 2
        or not isinstance(payload[0], str)
        or not isinstance(payload[1], str)
        or not (1 <= len(payload[1]) <= 64)
    ):
        raise ValueError("会话分页游标无效。")
    try:
        expires_at = datetime.fromisoformat(payload[0])
    except ValueError as error:
        raise ValueError("会话分页游标无效。") from error
    if expires_at.tzinfo is None:
        raise ValueError("会话分页游标无效。")
    return expires_at.astimezone(timezone.utc).replace(tzinfo=None), payload[1]


def _memory_item(row):
    is_profile = row["kind"] == "user_profile"
    return MemoryItem(
        id=row["id"], source=MemorySource.model_validate_json(row["source_json"]),
        profile=MemoryProfile.model_validate_json(row["payload"]) if is_profile else None,
        episode=None if is_profile else Episode.model_validate_json(row["payload"]),
        updated_at=row["updated_at"].replace(tzinfo=timezone.utc),
        expires_at=row["expires_at"].replace(tzinfo=timezone.utc),
    )


def _save_memory(db, connection, user_id, source_key, source, payload, vector, days):
    db.execute(
        "INSERT INTO tb_agent_memory "
        "(user_id, source_key, kind, source_json, payload, vector_json, updated_at, expires_at) "
        "VALUES (:user, :key, :kind, :source, :payload, :vector, UTC_TIMESTAMP(6), "
        "TIMESTAMPADD(DAY, :days, UTC_TIMESTAMP(6))) AS incoming "
        "ON DUPLICATE KEY UPDATE payload=incoming.payload, source_json=incoming.source_json, "
        "vector_json=incoming.vector_json, updated_at=incoming.updated_at, expires_at=incoming.expires_at",
        {
            "user": user_id, "key": source_key, "kind": source.kind, "source": source.model_dump_json(),
            "payload": payload.model_dump_json(), "vector": json.dumps(vector) if vector is not None else None,
            "days": days,
        }, connection,
    )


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
        self.max_replays = store.max_replays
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
        owner = self._one("SELECT IS_USED_LOCK(:name) = CONNECTION_ID() AS owns_lock",
                          name=self.lock_name)
        if owner["owns_lock"] != 1:
            raise SessionConflict("session_in_flight", "会话锁已失效，请重试。")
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
        if not row["result_json"]:
            raise SessionConflict(
                "idempotency_expired",
                "该幂等键的历史回执已超出保留上限，请更换幂等键后重试。",
            )
        return TurnResult.model_validate_json(row["result_json"])

    async def replay(self, key: TurnKey) -> TurnResult | None:
        return await _sql(self._replay, key)

    def _memory_context(self):
        try:
            profile = self._one(f"SELECT {MEMORY_COLUMNS} FROM tb_agent_memory "
                                f"WHERE {ACTIVE_MEMORY} AND kind='user_profile'")
            recent = self.db.rows(
                f"SELECT {MEMORY_COLUMNS}, vector_json FROM tb_agent_memory "
                f"WHERE {ACTIVE_MEMORY} AND kind='decision_turn' AND vector_json IS NOT NULL "
                "ORDER BY updated_at DESC, id DESC LIMIT :limit",
                {**self.params, "limit": RECALL_CANDIDATES}, self.connection,
            )
            self.connection.commit()
            return (_memory_item(profile) if profile else None,
                    [(_memory_item(row), json.loads(row["vector_json"])) for row in recent])
        except Exception:
            if self.connection is not None and self.connection.invalidated:
                raise SessionConflict("session_in_flight", "会话锁已失效，请重试整轮。") from None
            if self.connection is not None:
                try:
                    self.connection.rollback()
                except Exception:
                    self.connection.invalidate()
                    raise SessionConflict("session_in_flight", "会话锁已失效，请重试整轮。") from None
            raise

    async def memory_context(self):
        return await _sql(self._memory_context)

    def _check_recalled_memory(self, sources):
        for source in sorted(sources, key=lambda item: item.id):
            row = self._one(f"SELECT updated_at FROM tb_agent_memory WHERE {ACTIVE_MEMORY} "
                            "AND id=:memory_id LOCK IN SHARE MODE", memory_id=source.id)
            if row is None or row["updated_at"].replace(tzinfo=timezone.utc) != source.record_updated_at:
                raise SessionConflict("memory_changed", "本轮使用的长期记忆已变化，请重试。")

    def _commit(self, state, result, key, reset, episode):
        # SQLAlchemy may reconnect an invalidated connection after rollback.
        # A new MySQL connection must never publish a turn run under the old lock.
        owner = self._one("SELECT IS_USED_LOCK(:name) = CONNECTION_ID() AS owns_lock",
                          name=self.lock_name)
        if owner["owns_lock"] != 1:
            raise SessionConflict("session_in_flight", "会话锁已失效，请重试整轮。")
        self._check_storage_epoch()
        self._check_recalled_memory(result.memory)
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
        if key is not None:
            cutoff = self._one(
                f"SELECT revision FROM tb_agent_turn "
                f"WHERE {SESSION} AND key_digest IS NOT NULL AND result_json <> '' "
                "ORDER BY revision DESC LIMIT 1 OFFSET :keep",
                keep=self.max_replays,
            )
            if cutoff is not None:
                self._execute(
                    f"UPDATE tb_agent_turn SET result_json='' "
                    f"WHERE {SESSION} AND key_digest IS NOT NULL "
                    "AND revision <= :cutoff AND revision < :current",
                    cutoff=cutoff["revision"], current=revision,
                )
        if episode is not None:
            source = MemorySource(kind="decision_turn", session_id=state.session_id,
                                  turn_index=result.turn_index, revision=revision, occurred_at=state.updated_at)
            # A session ID may be reused after expiry. Include the turn time in the durable source key.
            source_key = sha256(f"{state.session_id}\0{revision}\0{state.updated_at.isoformat()}".encode()).hexdigest()
            _save_memory(self.db, self.connection, state.user_id, source_key, source, episode,
                         memory_vector(episode.category), EPISODE_TTL_DAYS)
        self.connection.commit()
        self.committed = True

    async def commit(self, state: SessionState, result: TurnResult,
                     key: TurnKey | None, *, reset: bool, episode: Episode | None = None):
        await _sql(self._commit, state, result, key, reset, episode)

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

    def __init__(
        self,
        db: Database,
        *,
        lock_probe: Database,
        max_turns: int = 20,
        max_replays: int = 100,
        ttl_seconds: float = 3600,
    ):
        if max_turns < 1 or max_replays < 1 or ttl_seconds <= 0:
            raise ValueError("轮次、回执保留数和 TTL 参数必须为正数")
        self.db = db
        self.lock_probe = lock_probe
        self.max_turns = max_turns
        self.max_replays = max_replays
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

    async def delete_session(self, user_id: int, auth_epoch: int, session_id: str) -> bool:
        async with self.acquire(user_id, session_id, auth_epoch=auth_epoch) as turn:
            if not turn.exists:
                return False
            return await _sql(turn.delete)

    def _check_epoch(self, connection, auth_epoch):
        row = self.db.one("SELECT epoch, resetting FROM tb_agent_storage WHERE id=1 LOCK IN SHARE MODE",
                          connection=connection)
        if row["resetting"] or row["epoch"] != auth_epoch:
            raise SessionConflict("session_reset_in_progress", "示例库已重建或正在重建，请重新登录。")

    def _user_rows(self, auth_epoch, sql, params):
        with self.db.transaction() as connection:
            self._check_epoch(connection, auth_epoch)
            return self.db.rows(sql, params, connection)

    async def list_memory(self, user_id, auth_epoch, before):
        rows = await _sql(
            self._user_rows, auth_epoch,
            f"SELECT {MEMORY_COLUMNS} FROM tb_agent_memory WHERE {ACTIVE_MEMORY} "
            "AND ((kind='user_profile' AND :before IS NULL) OR "
            "(kind='decision_turn' AND (:before IS NULL OR id < :before))) "
            "ORDER BY kind, id DESC LIMIT 52",
            {"user": user_id, "before": before},
        )
        page_size = 51 if rows and rows[0]["kind"] == "user_profile" else 50
        return {"items": [_memory_item(row) for row in rows[:page_size]],
                "next_before": rows[page_size - 1]["id"] if len(rows) > page_size else None}

    def _save_profile(self, user_id, auth_epoch, profile):
        source = MemorySource(kind="user_profile")
        key = sha256(source.kind.encode()).hexdigest()
        with self.db.transaction() as connection:
            self._check_epoch(connection, auth_epoch)
            _save_memory(self.db, connection, user_id, key, source, profile, None, PROFILE_TTL_DAYS)
            row = self.db.one(f"SELECT {MEMORY_COLUMNS} FROM tb_agent_memory "
                              "WHERE user_id=:user AND source_key=:key",
                              {"user": user_id, "key": key}, connection)
        return _memory_item(row)

    async def save_profile(self, user_id, auth_epoch, profile):
        return await _sql(self._save_profile, user_id, auth_epoch, profile)

    def _delete_memory(self, user_id, auth_epoch, memory_id):
        with self.db.transaction() as connection:
            self._check_epoch(connection, auth_epoch)
            return bool(self.db.execute(
                f"DELETE FROM tb_agent_memory WHERE {ACTIVE_MEMORY} AND id=:id",
                {"user": user_id, "id": memory_id}, connection,
            ))

    async def delete_memory(self, user_id, auth_epoch, memory_id):
        return await _sql(self._delete_memory, user_id, auth_epoch, memory_id)

    def _clear_memory(self, user_id, auth_epoch, kind):
        with self.db.transaction() as connection:
            self._check_epoch(connection, auth_epoch)
            if kind is None:
                return self.db.execute(
                    f"DELETE FROM tb_agent_memory WHERE {ACTIVE_MEMORY}",
                    {"user": user_id}, connection,
                )
            return self.db.execute(
                f"DELETE FROM tb_agent_memory WHERE {ACTIVE_MEMORY} AND kind=:kind",
                {"user": user_id, "kind": kind}, connection,
            )

    async def clear_memory(self, user_id, auth_epoch, kind=None):
        return await _sql(self._clear_memory, user_id, auth_epoch, kind)

    async def list_sessions(self, user_id, auth_epoch, offset=0, cursor=None):
        if cursor is not None:
            cursor_expires, cursor_session = _decode_session_cursor(cursor)
            sql = (
                "SELECT state_json, expires_at FROM tb_agent_session "
                "WHERE user_id=:user AND expires_at > UTC_TIMESTAMP(6) "
                "AND (expires_at < :cursor_expires "
                "OR (expires_at = :cursor_expires "
                "AND session_id > CAST(CONVERT(:cursor_session USING utf8mb4) AS BINARY))) "
                "ORDER BY expires_at DESC, session_id ASC LIMIT 21"
            )
            params = {
                "user": user_id,
                "cursor_expires": cursor_expires,
                "cursor_session": cursor_session,
            }
        else:
            sql = (
                "SELECT state_json, expires_at FROM tb_agent_session "
                "WHERE user_id=:user AND expires_at > UTC_TIMESTAMP(6) "
                "ORDER BY expires_at DESC, session_id ASC LIMIT 21 OFFSET :offset"
            )
            params = {"user": user_id, "offset": offset}
        rows = await _sql(self._user_rows, auth_epoch, sql, params)
        items = []
        for row in rows[:20]:
            state = SessionState.model_validate_json(row["state_json"])
            items.append({
                "session_id": state.session_id,
                "updated_at": state.updated_at,
                "expires_at": row["expires_at"].replace(tzinfo=timezone.utc),
                "turn_count": len(state.turns),
                "preference_text": state.conditions.preference_text,
            })
        has_more = len(rows) > 20
        next_cursor = (
            _encode_session_cursor(items[-1]["expires_at"], items[-1]["session_id"])
            if has_more else None
        )
        return {
            "items": items,
            "next_cursor": next_cursor,
            "next_offset": offset + 20 if has_more and cursor is None else None,
        }

    async def session_result(self, user_id, auth_epoch, session_id):
        rows = await _sql(
            self._user_rows, auth_epoch,
            "SELECT t.revision, t.result_json, s.revision AS latest_revision, s.state_json, s.expires_at "
            "FROM tb_agent_session s JOIN tb_agent_turn t USING(user_id, session_id) "
            f"WHERE {SESSION} AND s.expires_at > UTC_TIMESTAMP(6) "
            "AND t.revision BETWEEN s.revision - JSON_LENGTH(s.state_json, '$.turns') + 1 AND s.revision "
            "ORDER BY t.revision",
            {"user": user_id, "session": session_id},
        )
        if not rows:
            return None
        row = rows[-1]
        state = SessionState.model_validate_json(row["state_json"])
        result = TurnResult.model_validate_json(row["result_json"])
        first_revision = row["latest_revision"] - len(state.turns) + 1
        receipts = {item["revision"]: item["result_json"] for item in rows}
        history = []
        for offset, record in enumerate(state.turns):
            revision = first_revision + offset
            receipt = receipts.get(revision)
            reply = result if revision == row["latest_revision"] else (
                TurnResult.model_validate_json(receipt) if receipt else None
            )
            history.append({"turn_index": record.turn_index, "user_text": record.user_text, "result": reply})
        return {"result": result, "history": history,
                "conditions": state.conditions, "expires_at": row["expires_at"].replace(tzinfo=timezone.utc),
                "turn_limit": self.max_turns}

    def prune_expired(self):
        self.db.execute("DELETE FROM tb_agent_memory WHERE expires_at <= UTC_TIMESTAMP(6) "
                        "ORDER BY expires_at LIMIT 100")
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
