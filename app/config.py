from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import os

from dotenv import load_dotenv
from sqlalchemy import URL

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _json_object(name: str) -> dict[str, str]:
    """只接受字符串键值对象，避免把配置误解析成其他结构。"""
    raw = os.getenv(name, "").strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        raise ValueError(f"{name} 必须是 JSON 对象") from None
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not isinstance(item, str)
        for key, item in value.items()
    ):
        raise ValueError(f"{name} 必须是字符串到字符串的 JSON 对象")
    return value


def _json_argv(name: str) -> tuple[str, ...]:
    """命令行必须是 JSON 字符串数组，避免 shell 拼接。"""
    raw = os.getenv(name, "").strip()
    if not raw:
        return ()
    try:
        value = json.loads(raw)
    except ValueError:
        raise ValueError(f"{name} 必须是 JSON 数组") from None
    if not isinstance(value, list) or not value or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ValueError(f"{name} 必须是非空的 JSON 字符串数组")
    return tuple(value)


def _rag_shop_scopes(name: str) -> dict[int, tuple[str, str | None, frozenset[str]]]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return {}
    try:
        entries = json.loads(raw)
        scopes = {}
        for key, item in entries.items():
            shop_id = int(key)
            label = item["name"]
            documents = item["document_ids"]
            question = item.get("question")
            if (shop_id < 1 or str(shop_id) != key or not isinstance(label, str) or not label.strip()
                    or not isinstance(documents, list) or not documents
                    or (question is not None and (not isinstance(question, str) or not question.strip()
                                                  or len(question) > 500))
                    or any(not isinstance(doc, str) or not doc.strip() for doc in documents)):
                raise ValueError
            scopes[shop_id] = (label.strip(), question, frozenset(documents))
        return scopes
    except (ValueError, TypeError, AttributeError, KeyError):
        raise ValueError(f"{name} 必须按商铺 ID 配置名称与允许引用的文档 ID") from None


def _rag_timeout() -> float:
    seconds = float(os.getenv("LOCALLIFE_RAG_MCP_TIMEOUT_SECONDS", "6"))
    if not math.isfinite(seconds) or not 0 < seconds <= 30:
        raise ValueError("LOCALLIFE_RAG_MCP_TIMEOUT_SECONDS 必须在 (0, 30] 内")
    return seconds


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "development")
    db_host: str = os.getenv("DB_HOST", "127.0.0.1")
    db_port: int = int(os.getenv("DB_PORT", "3306"))
    db_name: str = os.getenv("DB_NAME", "locallife")
    db_username: str = os.getenv("DB_USERNAME", "root")
    db_password: str = os.getenv("DB_PASSWORD", "")
    redis_host: str = os.getenv("REDIS_HOST", "127.0.0.1")
    redis_port: int = int(os.getenv("REDIS_PORT", "56379"))
    redis_password: str | None = os.getenv("REDIS_PASSWORD") or None
    redis_database: int = int(os.getenv("REDIS_DATABASE", "0"))
    initialize_redis: bool = os.getenv("INITIALIZE_REDIS", "false").lower() == "true"
    image_upload_dir: Path = Path(os.getenv("IMAGE_UPLOAD_DIR", str(ROOT / "frontend" / "imgs")))
    max_upload_bytes: int = 10 * 1024 * 1024
    # Youju 可追溯 RAG 的 stdio MCP 服务。未配置时证据链路退回业务笔记。
    rag_mcp_command: str = os.getenv("LOCALLIFE_RAG_MCP_COMMAND", "").strip()
    rag_mcp_args: tuple[str, ...] = _json_argv("LOCALLIFE_RAG_MCP_ARGS")
    rag_mcp_env: dict[str, str] = field(default_factory=lambda: _json_object("LOCALLIFE_RAG_MCP_ENV"), repr=False)
    rag_mcp_cwd: str = os.getenv("LOCALLIFE_RAG_MCP_CWD", "").strip()
    rag_mcp_knowledge_base: str = os.getenv("LOCALLIFE_RAG_MCP_KNOWLEDGE_BASE", "").strip()
    rag_mcp_shop_scopes: dict[int, tuple[str, str | None, frozenset[str]]] = field(
        default_factory=lambda: _rag_shop_scopes("LOCALLIFE_RAG_MCP_SHOP_SCOPES")
    )
    rag_mcp_timeout_seconds: float = field(default_factory=_rag_timeout)
    # 灰度发布决定本轮启用的编排模式；客户端不再按请求选择模式。
    agent_orchestration: str = os.getenv("LOCALLIFE_AGENT_ORCHESTRATION", "single_agent").strip()

    def __post_init__(self):
        if self.agent_orchestration not in ("single_agent", "multi_agent"):
            raise ValueError("LOCALLIFE_AGENT_ORCHESTRATION 只能是 single_agent 或 multi_agent")
        directory = self.image_upload_dir
        if not directory.is_absolute():
            directory = ROOT / directory
        object.__setattr__(self, "image_upload_dir", directory.resolve())

    @property
    def database_url(self):
        return os.getenv("DATABASE_URL") or URL.create(
            "mysql+pymysql", username=self.db_username, password=self.db_password,
            host=self.db_host, port=self.db_port, database=self.db_name,
            query={"charset": "utf8mb4"},
        )


settings = Settings()
