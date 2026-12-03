"""Isolated MySQL, namespaced Redis, and Uvicorn launcher for live smoke checks."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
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


TURN = "/api/agent/turn"
BASE = {"people": 2, "preference_text": "美食", "budget_per_person_fen": 10000}
BUSINESS_TABLES = ("tb_user", "tb_follow", "tb_shop", "tb_shop_type", "tb_blog", "tb_voucher")


class IsolatedEnvError(AssertionError):
    """环境隔离或校验失败；消息不包含凭据或业务数据。"""


def _source_url():
    url = make_url(original_settings.database_url)
    if not url.database or not re.fullmatch(r"[A-Za-z0-9_]+", url.database):
        raise IsolatedEnvError("业务数据库名称不可用于隔离复制")
    return url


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
                [sys.executable, "-m", "scripts.isolated_server"],
                cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
            )
        self.starts += 1
        with httpx2.Client(timeout=1.0, trust_env=False) as client:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                code = self.process.poll()
                if code is not None:
                    raise IsolatedEnvError(f"Uvicorn exited during startup (exit {code})")
                try:
                    port, self.server_pid = map(int, (self.folder / "ready").read_text(encoding="ascii").split())
                    self.base_url = f"http://127.0.0.1:{port}"
                    if client.get(self.base_url + "/api/health").status_code == 200:
                        return
                except (FileNotFoundError, httpx2.HTTPError):
                    pass
                time.sleep(0.05)
        raise IsolatedEnvError("Uvicorn health check timed out after 30 seconds")

    def stop(self, *, abrupt=False):
        if self.process is None:
            return
        if self.process.poll() is not None:
            raise IsolatedEnvError("Uvicorn exited before the requested shutdown")
        if abrupt:
            self.process.kill()
        else:
            (self.folder / "stop").touch()
        try:
            code = self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)
            raise IsolatedEnvError("Uvicorn shutdown timed out") from None
        self.process = None
        if not abrupt and code != 0:
            raise IsolatedEnvError(f"Uvicorn graceful shutdown failed (exit {code})")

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
            raise IsolatedEnvError("Isolated schema migration was not recorded")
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
            raise IsolatedEnvError("Temporary MySQL database still exists after cleanup")


def _clear_namespace(raw, prefix, owner):
    if raw.get(prefix + "owner") != owner:
        raise IsolatedEnvError("Temporary Redis namespace ownership could not be verified")
    keys = list(raw.scan_iter(match=prefix + "*", count=500))
    if keys:
        raw.delete(*keys)
    if next(raw.scan_iter(match=prefix + "*", count=500), None) is not None:
        raise IsolatedEnvError("Temporary Redis keys still exist after cleanup")


@contextmanager
def isolated_environment(*, real_model=False):
    suffix = uuid.uuid4().hex
    name = f"locallife_recov_{suffix}"
    prefix = f"locallife:acceptance:recovery_{suffix}:"
    source = _source_url()
    if name == source.database:
        raise IsolatedEnvError("Temporary database name equals source database name")
    target_url = source.set(database=name)
    with ExitStack() as cleanup:
        folder = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix="locallife-isolated-")))
        admin = create_engine(source.set(database=None), hide_parameters=True, poolclass=NullPool)
        cleanup.callback(admin.dispose)
        raw = _redis_client(RawRedis)
        cleanup.callback(raw.close)
        raw.ping()
        if next(raw.scan_iter(match=prefix + "*", count=500), None) is not None:
            raise IsolatedEnvError("Random Redis namespace is already occupied")
        owner = uuid.uuid4().hex
        if not raw.set(prefix + "owner", owner, nx=True):
            raise IsolatedEnvError("Could not claim the random Redis namespace")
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


def _login(client, phone: str) -> tuple[str, int]:
    code_response = client.post("/api/user/code", params={"phone": phone})
    if code_response.status_code != 200:
        raise IsolatedEnvError("验证码接口失败")
    code = code_response.json()["data"]["code"]
    login = client.post("/api/user/login", json={"phone": phone, "code": code})
    if login.status_code != 200:
        raise IsolatedEnvError("登录接口失败")
    token = login.json()["data"]
    if not isinstance(token, str) or not token:
        raise IsolatedEnvError("登录未返回 Token")
    me = client.get("/api/user/me", headers={"Authorization": token})
    if me.status_code != 200:
        raise IsolatedEnvError("身份校验失败")
    return token, int(me.json()["data"]["id"])


def _turn(client, token: str, body: dict, *, key: str | None = None):
    headers = {"Authorization": token}
    if key is not None:
        headers["Idempotency-Key"] = key
    return client.post(TURN, json=body, headers=headers)


def _data(response) -> dict:
    if response.status_code != 200:
        raise IsolatedEnvError(f"轮次未成功（HTTP {response.status_code}）")
    body = response.json()
    if body.get("success") is not True:
        raise IsolatedEnvError("轮次响应缺少成功标记")
    return body["data"]


def _client(environment: Server, timeout: float = 30.0):
    return httpx2.Client(base_url=environment.base_url, timeout=httpx2.Timeout(timeout), trust_env=False)
