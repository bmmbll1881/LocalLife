"""Agent 会话恢复评测：真实 Uvicorn TCP、真实 MySQL、带前缀的 Windows Redis。

每个用例创建独立的临时数据库和 `locallife:acceptance:` Redis 命名空间，
不读取或写入原业务数据，也不发送任何真实模型请求（结构化条件 + 禁用模型）。
用例返回可聚合的数值指标；断言失败由评测运行器记为失败。
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import httpx2
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.pool import NullPool

from app.config import ROOT, settings as original_settings
from app.database import Database
from app.migrations import AGENT_VERSION, upgrade
from tests.redis_namespace import NamespacedRedis, RawRedis


DATASET_VERSION = "1.0.0"
FIXTURE_FILES = ("scripts/agent_recovery_server.py",)
TURN = "/api/agent/turn"
MODES = ("pipeline", "supervisor")
BASE = {"people": 2, "preference_text": "美食", "budget_per_person_fen": 10000}
BUSINESS_TABLES = ("tb_user", "tb_follow", "tb_shop", "tb_shop_type", "tb_blog", "tb_voucher")
NO_MODEL = {"tokens": 0, "cost": 0}


class RecoveryFailure(AssertionError):
    """用例失败；消息不包含凭据或业务数据。"""


def _source_url():
    url = make_url(original_settings.database_url)
    if not url.database or not re.fullmatch(r"[A-Za-z0-9_]+", url.database):
        raise RecoveryFailure("业务数据库名称不可用于隔离复制")
    return url


def _session_clause() -> str:
    return "session_id=CAST(CONVERT(%s USING utf8mb4) AS BINARY)"


@dataclass
class Server:
    folder: Path
    engine: Engine
    prefix: str
    base_url: str = ""
    process: subprocess.Popen | None = None
    starts: int = 0
    real_model: bool = False
    redis_port: int | None = None
    server_pid: int | None = None

    @property
    def log_path(self):
        return self.folder / "server.log"

    def start(self):
        self.folder.mkdir(exist_ok=True)
        for marker in ("ready", "stop"):
            (self.folder / marker).unlink(missing_ok=True)
        env = os.environ.copy()
        env.update({
            "DATABASE_URL": self.engine.url.render_as_string(hide_password=False),
            "IMAGE_UPLOAD_DIR": str(self.folder / "images"),
            "APP_ENV": "development",
            "INITIALIZE_REDIS": "false",
            "LOCALLIFE_RECOVERY_REAL_MODEL": "1" if self.real_model else "0",
            "LOCALLIFE_RECOVERY_PREFIX": self.prefix,
            "LOCALLIFE_RECOVERY_CONTROL": str(self.folder),
            "PYTHONIOENCODING": "utf-8",
        })
        if not self.real_model:
            env.update({"LOCALLIFE_AGENT_MODEL": "", "LOCALLIFE_AGENT_API_KEY": ""})
        if self.redis_port is not None:
            env.update({"REDIS_HOST": "127.0.0.1", "REDIS_PORT": str(self.redis_port),
                        "REDIS_DATABASE": "0", "REDIS_PASSWORD": "", "LOCALLIFE_RECOVERY_RESTORED": "1"})
        if os.environ.get("LOCALLIFE_RECOVERY_REAL_YOUJU") != "1":
            env["LOCALLIFE_RAG_MCP_COMMAND"] = ""
        with self.log_path.open("ab") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "scripts.agent_recovery_server"],
                cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
            )
        self.starts += 1
        with httpx2.Client(timeout=1.0, trust_env=False) as client:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                code = self.process.poll()
                if code is not None:
                    raise RecoveryFailure(f"Uvicorn exited during startup (exit {code})")
                try:
                    port, self.server_pid = map(int, (self.folder / "ready").read_text(encoding="ascii").split())
                    self.base_url = f"http://127.0.0.1:{port}"
                    if client.get(self.base_url + "/api/health").status_code == 200:
                        return
                except (FileNotFoundError, httpx2.HTTPError):
                    pass
                time.sleep(0.05)
        raise RecoveryFailure("Uvicorn health check timed out after 30 seconds")

    def stop(self, *, abrupt=False):
        if self.process is None:
            return
        if self.process.poll() is not None:
            raise RecoveryFailure("Uvicorn exited before the requested shutdown")
        if abrupt:
            self.process.kill()
        else:
            (self.folder / "stop").touch()
        try:
            code = self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)
            raise RecoveryFailure("Uvicorn shutdown timed out") from None
        self.process = None
        if not abrupt and code != 0:
            raise RecoveryFailure(f"Uvicorn graceful shutdown failed (exit {code})")

    def restart(self):
        self.stop()
        self.start()

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=10)


def _redis_client(client, *args):
    return client(
        *args, host=original_settings.redis_host, port=original_settings.redis_port,
        password=original_settings.redis_password, db=original_settings.redis_database,
        decode_responses=True, socket_connect_timeout=5, socket_timeout=5,
    )


def _seed(target_url, prefix):
    # Database resolves DATABASE_URL at construction, then retains its engine.
    previous = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = target_url.render_as_string(hide_password=False)
    try:
        bootstrap = Database(hide_parameters=True)
    finally:
        if previous is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = previous
    namespaced = _redis_client(NamespacedRedis, prefix)
    try:
        upgrade(bootstrap, namespaced)
        bootstrap.execute(
            "INSERT INTO tb_shop_type(id,name,icon,sort) VALUES "
            "(1,'美食','types/ms.png',1),(2,'休闲','types/spa.png',2)"
        )
        bootstrap.execute(
            "INSERT INTO tb_shop(id,name,type_id,images,area,address,x,y,avg_price,"
            "sold,comments,score,open_hours,create_time,update_time) VALUES "
            "(1,'美食小馆',1,'/imgs/a.png','测试区','测试路 1 号',120.0,30.0,60,10,2,4.5,"
            "'10:00-22:00',NOW(),NOW()),"
            "(2,'美食烧烤',1,'/imgs/b.png','测试区','测试路 2 号',120.1,30.1,120,8,1,4.0,"
            "'10:00-22:00',NOW(),NOW()),"
            "(3,'美食展馆',1,'/imgs/c.png','测试区','测试路 3 号',120.2,30.2,NULL,5,0,3.5,"
            "'10:00-22:00',NOW(),NOW()),"
            "(4,'休闲茶室',2,'/imgs/d.png','测试区','测试路 4 号',120.3,30.3,50,6,1,4.2,"
            "'10:00-22:00',NOW(),NOW())"
        )
        bootstrap.execute(
            "INSERT INTO tb_user(id,phone,nick_name) VALUES (10,'13900000010','fixture')"
        )
        bootstrap.execute(
            "INSERT INTO tb_blog(id,shop_id,user_id,title,images,content,comments) "
            "VALUES (101,1,10,'Fixture review','','Quiet tables and quick service.',0)"
        )
        bootstrap.execute(
            "INSERT INTO tb_voucher(id,shop_id,title,rules,pay_value,actual_value,begin_time,end_time) "
            "VALUES (201,1,'Fixture voucher','Fixture terms',4000,5000,"
            "DATE_SUB(NOW(), INTERVAL 1 DAY),DATE_ADD(NOW(), INTERVAL 1 DAY))"
        )
        row = bootstrap.one(
            "SELECT COUNT(*) AS n FROM tb_schema_version WHERE version=:version",
            {"version": AGENT_VERSION},
        )
        if row["n"] != 1:
            raise RecoveryFailure("Isolated schema migration was not recorded")
    finally:
        namespaced.close()
        bootstrap.engine.dispose()


def _drop_database(admin, name):
    with admin.begin() as conn:
        conn.exec_driver_sql("SET SESSION lock_wait_timeout=5")
        conn.exec_driver_sql(f"DROP DATABASE `{name}`")
        exists = conn.exec_driver_sql(
            "SELECT 1 FROM information_schema.schemata WHERE schema_name=%s", (name,)
        ).scalar()
        if exists:
            raise RecoveryFailure("Temporary MySQL database still exists after cleanup")


def _clear_namespace(raw, prefix, owner):
    if raw.get(prefix + "owner") != owner:
        raise RecoveryFailure("Temporary Redis namespace ownership could not be verified")
    keys = list(raw.scan_iter(match=prefix + "*", count=500))
    if keys:
        raw.delete(*keys)
    if next(raw.scan_iter(match=prefix + "*", count=500), None) is not None:
        raise RecoveryFailure("Temporary Redis keys still exist after cleanup")


@contextmanager
def isolated_environment(*, real_model=False):
    suffix = uuid.uuid4().hex
    name = f"locallife_recov_{suffix}"
    prefix = f"locallife:acceptance:recovery_{suffix}:"
    source = _source_url()
    if name == source.database:
        raise RecoveryFailure("Temporary database name equals source database name")
    target_url = source.set(database=name)
    with ExitStack() as cleanup:
        folder = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix="locallife-recovery-")))
        admin = create_engine(source.set(database=None), hide_parameters=True, poolclass=NullPool)
        cleanup.callback(admin.dispose)
        raw = _redis_client(RawRedis)
        cleanup.callback(raw.close)
        raw.ping()
        if next(raw.scan_iter(match=prefix + "*", count=500), None) is not None:
            raise RecoveryFailure("Random Redis namespace is already occupied")
        owner = uuid.uuid4().hex
        if not raw.set(prefix + "owner", owner, nx=True):
            raise RecoveryFailure("Could not claim the random Redis namespace")
        cleanup.callback(_clear_namespace, raw, prefix, owner)
        with admin.begin() as conn:
            conn.exec_driver_sql("SET SESSION lock_wait_timeout=5")
            conn.exec_driver_sql(
                f"CREATE DATABASE `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
            cleanup.callback(_drop_database, admin, name)
            for table in BUSINESS_TABLES:
                conn.exec_driver_sql(f"CREATE TABLE `{name}`.`{table}` LIKE `{source.database}`.`{table}`")
        _seed(target_url, prefix)
        engine = create_engine(target_url, hide_parameters=True, poolclass=NullPool)
        cleanup.callback(engine.dispose)
        server = Server(folder / "primary", engine, prefix, real_model=real_model)
        cleanup.callback(server.close)
        yield server


# -- HTTP helpers -------------------------------------------------------


def _login(client, phone: str) -> tuple[str, int]:
    code_response = client.post("/api/user/code", params={"phone": phone})
    if code_response.status_code != 200:
        raise RecoveryFailure("验证码接口失败")
    code = code_response.json()["data"]["code"]
    login = client.post("/api/user/login", json={"phone": phone, "code": code})
    if login.status_code != 200:
        raise RecoveryFailure("登录接口失败")
    token = login.json()["data"]
    if not isinstance(token, str) or not token:
        raise RecoveryFailure("登录未返回 Token")
    me = client.get("/api/user/me", headers={"Authorization": token})
    if me.status_code != 200:
        raise RecoveryFailure("身份校验失败")
    return token, int(me.json()["data"]["id"])


def _turn(client, token: str, body: dict, *, key: str | None = None):
    headers = {"Authorization": token}
    if key is not None:
        headers["Idempotency-Key"] = key
    return client.post(TURN, json=body, headers=headers)


def _data(response) -> dict:
    if response.status_code != 200:
        raise RecoveryFailure(f"轮次未成功（HTTP {response.status_code}）")
    body = response.json()
    if body.get("success") is not True:
        raise RecoveryFailure("轮次响应缺少成功标记")
    return body["data"]


def _client(environment: Server, timeout: float = 30.0):
    return httpx2.Client(base_url=environment.base_url, timeout=httpx2.Timeout(timeout), trust_env=False)


# -- storage and trace evidence ----------------------------------------


def _session_row(environment: Server, user_id: int, session_id: str):
    with environment.engine.connect() as conn:
        row = conn.exec_driver_sql(
            f"SELECT revision, state_json, expires_at FROM tb_agent_session "
            f"WHERE user_id=%s AND {_session_clause()}",
            (user_id, session_id),
        ).first()
    return None if row is None else dict(row._mapping)


def _turn_rows(environment: Server, user_id: int, session_id: str):
    with environment.engine.connect() as conn:
        rows = conn.exec_driver_sql(
            f"SELECT revision, key_digest, input_fingerprint, result_json FROM tb_agent_turn "
            f"WHERE user_id=%s AND {_session_clause()} ORDER BY revision",
            (user_id, session_id),
        ).all()
    return [dict(row._mapping) for row in rows]


def _trace_events(environment: Server) -> list[dict]:
    events = []
    for line in environment.log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        index = line.find("{")
        if index < 0:
            continue
        try:
            event = json.loads(line[index:])
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _turn_events(environment: Server):
    return [item for item in _trace_events(environment) if item.get("event") == "agent_turn"]


def _tool_attempts(environment: Server):
    return sum(item.get("event") == "recovery_tool_attempt" for item in _trace_events(environment))


def _assert_snapshot(environment: Server, user_id: int, session_id: str,
                     response: dict, *, revision: int, turns: int):
    row = _session_row(environment, user_id, session_id)
    if row is None or row["revision"] != revision:
        raise RecoveryFailure("会话快照版本不符合预期")
    snapshot = json.loads(row["state_json"])
    if snapshot.get("session_id") != session_id or snapshot.get("user_id") != user_id:
        raise RecoveryFailure("会话快照身份不一致")
    if snapshot["conditions"] != response["conditions"]:
        raise RecoveryFailure("Session snapshot conditions differ from the HTTP response")
    if len(snapshot.get("turns", [])) != turns:
        raise RecoveryFailure("会话快照轮次数不一致")
    if snapshot["turns"][-1]["turn_index"] != response["turn_index"]:
        raise RecoveryFailure("会话快照轮次索引不一致")
    rows = _turn_rows(environment, user_id, session_id)
    if len(rows) != turns or [item["revision"] for item in rows] != list(range(1, turns + 1)):
        raise RecoveryFailure("轮次表版本未单调递增")
    stored = json.loads(rows[-1]["result_json"])
    if stored != response:
        raise RecoveryFailure("轮次快照与 HTTP 响应不一致")
    return snapshot


# -- in-flight helpers --------------------------------------------------


@contextmanager
def _block_evidence_query(engine):
    # Dispose the non-pooled connection to release the lock even if the case fails.
    with engine.connect() as conn:
        conn.exec_driver_sql("LOCK TABLES tb_blog WRITE")
        try:
            yield
        finally:
            conn.exec_driver_sql("UNLOCK TABLES")


def _wait_for_evidence_query(engine, turn, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and turn.thread.is_alive():
        with engine.connect() as conn:
            waiting = conn.exec_driver_sql(
                "SELECT COUNT(*) FROM information_schema.PROCESSLIST "
                "WHERE DB=DATABASE() AND INFO LIKE %s AND STATE LIKE %s",
                ("%tb_blog%", "%metadata lock%"),
            ).scalar()
        if waiting:
            return
        time.sleep(0.05)
    raise RecoveryFailure("Did not observe an evidence tool waiting on the isolated MySQL table")


class _TurnThread:
    def __init__(self, environment: Server, token: str, body: dict, key: str | None = None):
        self.environment = environment
        self.token, self.body, self.key = token, body, key
        self.response = None
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            client = _client(self.environment, timeout=60.0)
            try:
                self.response = _turn(client, self.token, self.body, key=self.key)
            finally:
                client.close()
        except Exception as error:  # 被杀进程会断开 TCP，这里保留异常类型给用例判断
            self.error = error

    def start(self):
        self.thread.start()
        return self

    def join(self, timeout: float = 20.0):
        self.thread.join(timeout=timeout)
        if self.thread.is_alive():
            raise RecoveryFailure("阻塞轮次未在超时内结束")


# -- scenarios ----------------------------------------------------------


def _success_snapshot(mode: str):
    with isolated_environment() as environment:
        environment.start()
        with _client(environment) as client:
            token, user_id = _login(client, "13900000001")
            session_id = "recovery-success"
            started = time.perf_counter()
            response = _turn(client, token, {
                "session_id": session_id, "orchestration": mode, "conditions": BASE,
            })
            elapsed = time.perf_counter() - started
            data = _data(response)
        if data["turn_index"] != 1 or data["decision"]["status"] != "completed":
            raise RecoveryFailure("成功轮次状态不符合预期")
        if data["decision"]["tool_calls"] < 3 or data["decision"]["errors"]:
            raise RecoveryFailure("成功轮次未执行足够的真实工具")
        candidates = data["decision"]["candidates"]
        if not candidates:
            raise RecoveryFailure("成功轮次缺少候选快照")
        for candidate in candidates:
            source = candidate["budget_match"]["source"]
            if source.get("reference") != f"shop:{candidate['shop_id']}":
                raise RecoveryFailure("候选快照缺少业务来源")
        evidence = [item for page in data["decision"]["evidence"] for item in page["items"]]
        voucher_items = [item for page in data["decision"]["vouchers"] for item in page["items"]]
        if not any(item["source_id"] == 101 and item["source_reference"] == "blog:101" for item in evidence):
            raise RecoveryFailure("Decision snapshot is missing the seeded blog source")
        if not any(item["voucher_id"] == 201 and item["source"]["id"] == 201 for item in voucher_items):
            raise RecoveryFailure("Decision snapshot is missing the seeded voucher source")
        _assert_snapshot(environment, user_id, session_id, data, revision=1, turns=1)
        return {
            "tool_calls": data["decision"]["tool_calls"],
            "turn_seconds": round(elapsed, 6),
            "server_starts": environment.starts,
            "session_rows": 1,
            "turn_rows": 1,
            **NO_MODEL,
        }


def _restart_continuation(mode: str):
    with isolated_environment() as environment:
        environment.start()
        with _client(environment) as client:
            token, user_id = _login(client, "13900000002")
            session_id = "recovery-restart"
            first = _data(_turn(client, token, {
                "session_id": session_id, "orchestration": mode, "conditions": BASE,
            }))
        _assert_snapshot(environment, user_id, session_id, first, revision=1, turns=1)

        environment.restart()

        with _client(environment) as client:
            second = _data(_turn(client, token, {
                "session_id": session_id, "orchestration": mode,
                "conditions": {"people": 3},
            }))
        if second["turn_index"] != 2 or second["conditions"]["preference_text"] != BASE["preference_text"]:
            raise RecoveryFailure("重启后未从 MySQL 恢复条件")
        if second["conditions"]["people"] != 3 or second["decision"]["status"] != "completed":
            raise RecoveryFailure("重启后新条件未合并")
        _assert_snapshot(environment, user_id, session_id, second, revision=2, turns=2)
        return {
            "tool_calls": first["decision"]["tool_calls"] + second["decision"]["tool_calls"],
            "server_starts": environment.starts,
            "restarts": 1,
            "session_rows": 1,
            "turn_rows": 2,
            **NO_MODEL,
        }


def _kill_in_flight(environment: Server, token: str, body: dict, key: str) -> int:
    before = _tool_attempts(environment)
    with _block_evidence_query(environment.engine):
        turn = _TurnThread(environment, token, body, key=key).start()
        _wait_for_evidence_query(environment.engine, turn)
        environment.stop(abrupt=True)
        turn.join()
        if not isinstance(turn.error, httpx2.NetworkError | httpx2.RemoteProtocolError):
            raise RecoveryFailure("Killing Uvicorn did not disconnect the in-flight HTTP request")
    attempted = _tool_attempts(environment) - before
    if attempted < 1:
        raise RecoveryFailure("Killed turn did not record any tool attempts")
    return attempted


def _crash_retry(mode: str, *, with_baseline: bool):
    with isolated_environment() as environment:
        environment.start()
        session_id = "recovery-inflight"
        body = {"session_id": session_id, "orchestration": mode, "conditions": BASE}
        baseline_tools = 0
        with _client(environment) as client:
            token, user_id = _login(client, "13900000003")
            if with_baseline:
                first = _data(_turn(client, token, body, key="baseline-key"))
                _assert_snapshot(environment, user_id, session_id, first, revision=1, turns=1)
                baseline_tools = first["decision"]["tool_calls"]
                body = body | {"conditions": {"people": 3}}
        session_before = _session_row(environment, user_id, session_id)
        turns_before = _turn_rows(environment, user_id, session_id)
        attempted = _kill_in_flight(environment, token, body, "inflight-key")

        if (_session_row(environment, user_id, session_id) != session_before
                or _turn_rows(environment, user_id, session_id) != turns_before):
            raise RecoveryFailure("The in-flight crash changed committed session or turn data")

        environment.start()
        with _client(environment) as client:
            retry = _data(_turn(client, token, body, key="inflight-key"))
        revision = 2 if with_baseline else 1
        _assert_snapshot(environment, user_id, session_id, retry, revision=revision, turns=revision)
        if retry["turn_index"] != revision or retry["decision"]["status"] != "completed":
            raise RecoveryFailure("The retried turn did not complete at the expected revision")
        if with_baseline and (retry["conditions"]["people"] != 3
                              or retry["conditions"]["preference_text"] != BASE["preference_text"]):
            raise RecoveryFailure("The retry did not merge the committed baseline and new conditions")
        if _turn_rows(environment, user_id, session_id)[:len(turns_before)] != turns_before:
            raise RecoveryFailure("Retry changed the committed baseline turn")
        return {
            "tool_calls": baseline_tools + retry["decision"]["tool_calls"],
            "killed_turn_tool_attempts": attempted,
            "server_starts": environment.starts,
            "killed_requests": 1,
            "partial_rows": 0,
            "turn_rows": revision,
            **NO_MODEL,
        }


def _inflight_kill_no_partial(mode: str):
    return _crash_retry(mode, with_baseline=False)


def _whole_round_retry(mode: str):
    return _crash_retry(mode, with_baseline=True)


def _other_user_same_session(mode: str):
    with isolated_environment() as environment:
        environment.start()
        with _client(environment) as client:
            first_token, first_id = _login(client, "13900000005")
            other_token, other_id = _login(client, "13900000006")
            session_id = "recovery-shared"
            first = _data(_turn(client, first_token, {
                "session_id": session_id, "orchestration": mode, "conditions": BASE,
            }))
            other = _data(_turn(client, other_token, {
                "session_id": session_id, "orchestration": mode,
                "conditions": {"people": 4},
            }))
            resumed = _data(_turn(client, first_token, {
                "session_id": session_id, "orchestration": mode,
                "conditions": {"people": 3},
            }))
        if first_id == other_id or other["turn_index"] != 1 or other["conditions"]["preference_text"] is not None:
            raise RecoveryFailure("The second user did not have an independent session")
        if other["bill_amount_fen"] is not None or other["decision"]["tool_calls"] != 0:
            raise RecoveryFailure("The second user inherited data from the first user's session")
        if resumed["turn_index"] != 2 or resumed["conditions"]["preference_text"] != BASE["preference_text"]:
            raise RecoveryFailure("The first user's session was not recovered independently")
        _assert_snapshot(environment, first_id, session_id, resumed, revision=2, turns=2)
        _assert_snapshot(environment, other_id, session_id, other, revision=1, turns=1)
        return {
            "tool_calls": first["decision"]["tool_calls"] + resumed["decision"]["tool_calls"],
            "session_users": 2,
            "turn_rows": 3,
            **NO_MODEL,
        }


def _concurrent_same_session_conflict(mode: str):
    with isolated_environment() as environment:
        environment.start()
        with _client(environment) as client:
            token, user_id = _login(client, "13900000007")
            session_id = "recovery-conflict"
            first = _data(_turn(client, token, {
                "session_id": session_id, "orchestration": mode, "conditions": BASE,
            }))
        peer = Server(environment.folder.parent / "peer", environment.engine, environment.prefix)
        with ExitStack() as cleanup:
            cleanup.callback(peer.close)
            peer.start()
            with _block_evidence_query(environment.engine):
                blocked = _TurnThread(environment, token, {
                    "session_id": session_id, "orchestration": mode,
                    "conditions": {"people": 3},
                }).start()
                cleanup.callback(blocked.join)
                _wait_for_evidence_query(environment.engine, blocked)
                with _client(peer, timeout=3) as client:
                    conflict = _turn(client, token, {
                        "session_id": session_id, "orchestration": mode,
                        "conditions": {"people": 4},
                    })
                if conflict.status_code != 409:
                    raise RecoveryFailure(f"Concurrent request returned HTTP {conflict.status_code}, expected 409")
                if _session_row(environment, user_id, session_id)["revision"] != 1:
                    raise RecoveryFailure("Conflicting request changed the active session")
                if not any("session_in_flight" in event["error_codes"] for event in _turn_events(peer)):
                    raise RecoveryFailure("The second process did not report session_in_flight")
                if _tool_attempts(peer):
                    raise RecoveryFailure("The conflicting second process attempted a tool")
            blocked.join()
            if blocked.response is None:
                raise RecoveryFailure(f"Active request failed ({type(blocked.error).__name__})")
            complete = _data(blocked.response)
        if complete["turn_index"] != 2:
            raise RecoveryFailure("占用结束后轮次未继续")
        _assert_snapshot(environment, user_id, session_id, complete, revision=2, turns=2)
        return {
            "tool_calls": first["decision"]["tool_calls"] + complete["decision"]["tool_calls"],
            "conflicts": 1,
            "server_starts": environment.starts + peer.starts,
            "turn_rows": 2,
            **NO_MODEL,
        }


def _idempotent_replay_zero_tools(mode: str):
    with isolated_environment() as environment:
        environment.start()
        with _client(environment) as client:
            token, user_id = _login(client, "13900000008")
            session_id = "recovery-replay"
            body = {"session_id": session_id, "orchestration": mode, "conditions": BASE}
            first_response = _turn(client, token, body, key="replay-key")
            first = _data(first_response)
        environment.restart()
        attempts_before = _tool_attempts(environment)
        traces_before = len(_turn_events(environment))
        with _client(environment) as client:
            second = _turn(client, token, body, key="replay-key")
            _data(second)
        if second.content != first_response.content:
            raise RecoveryFailure("Stored idempotent replay did not return the original HTTP body")
        traces = _turn_events(environment)[traces_before:]
        if len(traces) != 1 or traces[0]["tools"] or traces[0]["dropped_tool_events"]:
            raise RecoveryFailure("Idempotent replay did not produce a single zero-tools trace")
        delta = _tool_attempts(environment) - attempts_before
        if delta:
            raise RecoveryFailure("Idempotent replay attempted a tool")
        _assert_snapshot(environment, user_id, session_id, first, revision=1, turns=1)
        return {
            "tool_calls": first["decision"]["tool_calls"],
            "replay_tool_delta": delta,
            "replayed_turns": 1,
            "turn_rows": 1,
            **NO_MODEL,
        }


def _idempotency_key_reuse_conflict(mode: str):
    with isolated_environment() as environment:
        environment.start()
        with _client(environment) as client:
            token, user_id = _login(client, "13900000009")
            session_id = "recovery-key-conflict"
            first = _data(_turn(client, token, {
                "session_id": session_id, "orchestration": mode, "conditions": BASE,
            }, key="reuse-key"))
            conflict = _turn(client, token, {
                "session_id": session_id, "orchestration": mode,
                "conditions": BASE | {"people": 5},
            }, key="reuse-key")
            if conflict.status_code != 409:
                raise RecoveryFailure(f"幂等键复用未返回 409（HTTP {conflict.status_code}）")
            if "幂等键" not in conflict.text:
                raise RecoveryFailure("幂等键复用响应不是键冲突")
            events = _turn_events(environment)
            if not any("idempotency_conflict" in item.get("error_codes", []) for item in events):
                raise RecoveryFailure("追踪日志未记录 idempotency_conflict")
        _assert_snapshot(environment, user_id, session_id, first, revision=1, turns=1)
        return {
            "tool_calls": first["decision"]["tool_calls"],
            "conflicts": 1,
            "turn_rows": 1,
            **NO_MODEL,
        }


CASES = (
    ("success_snapshot", _success_snapshot),
    ("restart_continuation", _restart_continuation),
    ("inflight_kill_no_partial", _inflight_kill_no_partial),
    ("whole_round_retry", _whole_round_retry),
    ("other_user_same_session", _other_user_same_session),
    ("concurrent_same_session_conflict", _concurrent_same_session_conflict),
    ("idempotent_replay_zero_tools", _idempotent_replay_zero_tools),
    ("idempotency_key_reuse_conflict", _idempotency_key_reuse_conflict),
)


def get_cases(suite):
    if suite != "recovery":
        return []
    return [(f"{name}.{mode}", lambda fn=fn, mode=mode: fn(mode))
            for name, fn in CASES for mode in MODES]
