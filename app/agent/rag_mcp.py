"""Youju stdio MCP 客户端：进程内单例、JSON-RPC 2.0、固定工具调用。

只用标准输入输出传输，不经过 shell，也不把上游诊断写进 LocalLife 日志或响应。
子进程环境由配置显式给出，不继承 LocalLife 的密钥变量。
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import time


log = logging.getLogger("locallife.agent.rag")

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "locallife-agent", "version": "1.0.0"}
MAX_MESSAGE = 1_000_000
DEFAULT_ALLOWED_TOOLS = frozenset({"query_knowledge", "get_query_run"})
#: 只继承运行 Python 子进程必需的非敏感变量。
ENV_ALLOWLIST = (
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP",
    "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "LANG", "LC_ALL", "PYTHONIOENCODING", "PYTHONUTF8",
    "VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH",
)


class McpTransportError(RuntimeError):
    """进程无法启动、管道中断或协议消息无法解析。"""


class McpTimeout(RuntimeError):
    """在给定截止时间内没有拿到响应。"""


class McpToolError(RuntimeError):
    """服务端把工具调用标记为失败。"""


def child_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    """构造子进程环境：白名单继承加显式配置，避免泄漏业务密钥。"""
    env = {name: os.environ[name] for name in ENV_ALLOWLIST if name in os.environ}
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    env.update(extra or {})
    return env


class StdioMcpClient:
    """一个子进程对应一条支持请求编号多路复用的 MCP 会话。"""

    def __init__(
        self,
        command: str,
        args: tuple[str, ...] = (),
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout: float = 12.0,
        allowed_tools: frozenset[str] = DEFAULT_ALLOWED_TOOLS,
    ):
        if not command:
            raise ValueError("MCP 命令不能为空")
        if timeout <= 0:
            raise ValueError("MCP 超时必须为正数")
        self.command = command
        self.args = tuple(args)
        self.env = child_environment(env)
        self.cwd = cwd or None
        self.timeout = timeout
        self.allowed_tools = frozenset(allowed_tools)
        self._process: asyncio.subprocess.Process | None = None
        self._io_lock = asyncio.Lock()
        self._queue_lock = asyncio.Lock()
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict]] = {}
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None

    # ------------------------------------------------------------ 生命周期

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    @asynccontextmanager
    async def acquire(self, *, wait_timeout: float | None = None):
        """串行排队等待使用共享 MCP 会话；排队阶段不占用单次调用超时。"""
        if wait_timeout is not None and wait_timeout <= 0:
            raise McpTimeout("知识库检索超时")
        if wait_timeout is None:
            await self._queue_lock.acquire()
        else:
            try:
                async with asyncio.timeout(wait_timeout):
                    await self._queue_lock.acquire()
            except TimeoutError:
                raise McpTimeout("知识库检索超时") from None
        try:
            yield
        finally:
            self._queue_lock.release()

    def _fail_pending(self, error: BaseException) -> None:
        pending = list(self._pending.items())
        self._pending.clear()
        for _, future in pending:
            if not future.done():
                future.set_exception(error)

    async def _start(self, *, timeout: float) -> None:
        if self.running and self._reader_task is not None and not self._reader_task.done():
            return
        await self._shutdown(force=True)
        started = time.monotonic()
        try:
            self._process = await asyncio.create_subprocess_exec(
                self.command, *self.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self.env,
                cwd=self.cwd,
                limit=MAX_MESSAGE + 1,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
        except (OSError, ValueError) as error:
            raise McpTransportError("无法启动知识库 MCP 服务") from error
        process = self._process
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        self._reader_task = asyncio.create_task(self._reader_loop(process))
        self._next_id = 0
        try:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError
            self._next_id += 1
            request_id = self._next_id
            future: asyncio.Future[dict] = asyncio.get_running_loop().create_future()
            self._pending[request_id] = future
            await self._send_unlocked({
                "jsonrpc": "2.0", "id": request_id, "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": dict(CLIENT_INFO),
                },
            })
            async with asyncio.timeout(remaining):
                result = await future
        except TimeoutError:
            self._pending.pop(request_id, None)
            await self._shutdown(force=True, expected_process=process)
            raise McpTimeout("知识库检索超时") from None
        except BaseException:
            self._pending.pop(request_id, None)
            await self._shutdown(force=True, expected_process=process)
            raise
        if not isinstance(result, dict) or "protocolVersion" not in result:
            await self._shutdown(force=True, expected_process=process)
            raise McpTransportError("MCP 初始化响应不符合协议")
        await self._send_unlocked({"jsonrpc": "2.0", "method": "notifications/initialized"})

    async def _drain_stderr(self) -> None:
        """必须持续读取，否则子进程写满管道会被阻塞。内容不写日志。"""
        stream = self._process.stderr if self._process else None
        if stream is None:
            return
        try:
            while await stream.read(4096):
                pass
        except (asyncio.CancelledError, OSError):
            return

    async def _shutdown(self, *, force: bool = False, expected_process=None) -> None:
        if expected_process is not None and self._process is not expected_process:
            return
        process, self._process = self._process, None
        reader, self._reader_task = self._reader_task, None
        stderr, self._stderr_task = self._stderr_task, None
        self._fail_pending(McpTransportError("MCP 会话已关闭"))
        for task in (reader, stderr):
            if task is not None:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        if process is None:
            return
        try:
            if process.stdin and not process.stdin.is_closing():
                process.stdin.close()
        except (OSError, RuntimeError):
            pass
        if process.returncode is None:
            if not force:
                try:
                    await asyncio.wait_for(process.wait(), timeout=1.0)
                    return
                except (TimeoutError, asyncio.TimeoutError):
                    pass
            try:
                process.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.wait(), timeout=0.5)
            except (TimeoutError, asyncio.TimeoutError):
                pass

    async def close(self) -> None:
        async with self._io_lock:
            await self._shutdown(force=False)

    # ------------------------------------------------------------ 报文

    async def _send_unlocked(self, message: dict) -> None:
        process = self._process
        if process is None or process.stdin is None or process.returncode is not None:
            raise McpTransportError("MCP 会话未运行")
        payload = json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"
        try:
            process.stdin.write(payload.encode("utf-8"))
            await process.stdin.drain()
        except (OSError, RuntimeError, ConnectionError) as error:
            raise McpTransportError("无法写入 MCP 服务") from error

    async def _reader_loop(self, process: asyncio.subprocess.Process) -> None:
        stdout = process.stdout
        if stdout is None:
            return
        try:
            while True:
                try:
                    line = await stdout.readline()
                except (OSError, ValueError):
                    self._fail_pending(McpTransportError("无法读取 MCP 响应"))
                    return
                if not line:
                    self._fail_pending(McpTransportError("MCP 服务已关闭标准输出"))
                    return
                if len(line) > MAX_MESSAGE:
                    self._fail_pending(McpTransportError("MCP 响应超出大小上限"))
                    return
                text = line.decode("utf-8", "replace").strip()
                if not text:
                    continue
                try:
                    message = json.loads(text)
                except ValueError:
                    # stdout 只应承载协议消息；非协议行直接丢弃，不当作数据。
                    log.debug("discarded non-protocol MCP stdout line")
                    continue
                if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                    continue
                if "method" in message:
                    if "id" in message:
                        try:
                            async with self._io_lock:
                                if self._process is process:
                                    await self._send_unlocked({
                                        "jsonrpc": "2.0", "id": message["id"],
                                        "error": {"code": -32601, "message": "method not supported"},
                                    })
                        except McpTransportError:
                            pass
                    continue
                reply_id = message.get("id")
                if type(reply_id) is not int:
                    continue
                future = self._pending.pop(reply_id, None)
                if future is None or future.done():
                    continue
                if "error" in message:
                    error = message["error"]
                    code = error.get("code") if isinstance(error, dict) else None
                    future.set_exception(
                        McpToolError(f"MCP 错误 {code}" if type(code) is int else "MCP 工具错误")
                    )
                else:
                    result = message.get("result")
                    future.set_result(result if isinstance(result, dict) else {})
        except asyncio.CancelledError:
            return

    # ------------------------------------------------------------ 调用

    async def call_tool(self, name: str, arguments: dict, *, timeout: float | None = None) -> dict:
        """调用允许列表内的 MCP 工具；单次超时或工具错误不销毁共享子进程。"""
        if name not in self.allowed_tools:
            raise McpToolError("不允许调用该 MCP 工具")
        effective_timeout = self.timeout if timeout is None else timeout
        if effective_timeout <= 0:
            raise McpTimeout("知识库检索超时")
        started = time.monotonic()
        request_id: int | None = None
        process: asyncio.subprocess.Process | None = None
        try:
            async with asyncio.timeout(effective_timeout):
                async with self._io_lock:
                    remaining = effective_timeout - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError
                    await self._start(timeout=remaining)
                    process = self._process
                    self._next_id += 1
                    request_id = self._next_id
                    future: asyncio.Future[dict] = asyncio.get_running_loop().create_future()
                    self._pending[request_id] = future
                    try:
                        await self._send_unlocked({
                            "jsonrpc": "2.0", "id": request_id,
                            "method": "tools/call", "params": {"name": name, "arguments": arguments},
                        })
                    except Exception:
                        self._pending.pop(request_id, None)
                        await self._shutdown(force=True, expected_process=process)
                        raise
                result = await future
        except TimeoutError:
            if request_id is not None:
                self._pending.pop(request_id, None)
            raise McpTimeout("知识库检索超时") from None
        except asyncio.CancelledError:
            if request_id is not None:
                self._pending.pop(request_id, None)
            raise
        except McpTransportError:
            if process is not None:
                async with self._io_lock:
                    await self._shutdown(force=True, expected_process=process)
            raise
        return self._structured(result)

    @staticmethod
    def _structured(result: dict) -> dict:
        if result.get("isError") is True:
            raise McpToolError("知识库工具返回失败")
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        for item in result.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                try:
                    parsed = json.loads(item.get("text") or "")
                except ValueError:
                    continue
                if isinstance(parsed, dict):
                    return parsed
        raise McpTransportError("知识库工具没有返回结构化结果")


def stdio_client_from_settings(settings) -> StdioMcpClient | None:
    """按配置构造客户端；缺少命令时返回 None，调用方必须降级。"""
    if not settings.rag_mcp_command:
        return None
    return StdioMcpClient(
        settings.rag_mcp_command,
        settings.rag_mcp_args,
        env=dict(settings.rag_mcp_env),
        cwd=settings.rag_mcp_cwd or None,
        timeout=settings.rag_mcp_timeout_seconds,
        allowed_tools=DEFAULT_ALLOWED_TOOLS,
    )


__all__ = [
    "DEFAULT_ALLOWED_TOOLS", "McpTimeout", "McpToolError", "McpTransportError", "StdioMcpClient",
    "stdio_client_from_settings", "child_environment",
]
