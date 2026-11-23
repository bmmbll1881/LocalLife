"""Youju stdio MCP 客户端：进程内单例、JSON-RPC 2.0、固定工具调用。

只用标准输入输出传输，不经过 shell，也不把上游诊断写进 LocalLife 日志或响应。
子进程环境由配置显式给出，不继承 LocalLife 的密钥变量。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os


log = logging.getLogger("locallife.agent.rag")

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "locallife-agent", "version": "1.0.0"}
MAX_MESSAGE = 1_000_000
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
    """一个子进程对应一条 MCP 会话；调用被串行化，异常后整条会话重建。"""

    def __init__(
        self,
        command: str,
        args: tuple[str, ...] = (),
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout: float = 12.0,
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
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._next_id = 0
        self._stderr_task: asyncio.Task | None = None

    # ------------------------------------------------------------ 生命周期

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def _start(self) -> None:
        if self.running:
            return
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
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        self._next_id = 0
        try:
            result = await self._request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": dict(CLIENT_INFO),
            })
        except Exception:
            await self._shutdown()
            raise
        if not isinstance(result, dict) or "protocolVersion" not in result:
            await self._shutdown()
            raise McpTransportError("MCP 初始化响应不符合协议")
        await self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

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

    async def _shutdown(self) -> None:
        process, self._process = self._process, None
        task, self._stderr_task = self._stderr_task, None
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
            try:
                await asyncio.wait_for(process.wait(), timeout=3)
            except (TimeoutError, asyncio.TimeoutError):
                process.kill()
                try:
                    await asyncio.wait_for(process.wait(), timeout=3)
                except (TimeoutError, asyncio.TimeoutError):
                    pass

    async def close(self) -> None:
        async with self._lock:
            await self._shutdown()

    # ------------------------------------------------------------ 报文

    async def _send(self, message: dict) -> None:
        process = self._process
        if process is None or process.stdin is None or process.returncode is not None:
            raise McpTransportError("MCP 会话未运行")
        payload = json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"
        try:
            process.stdin.write(payload.encode("utf-8"))
            await process.stdin.drain()
        except (OSError, RuntimeError, ConnectionError) as error:
            raise McpTransportError("无法写入 MCP 服务") from error

    async def _read_response(self, request_id: int) -> dict:
        process = self._process
        if process is None or process.stdout is None:
            raise McpTransportError("MCP 会话未运行")
        while True:
            try:
                line = await process.stdout.readline()
            except (OSError, ValueError) as error:
                raise McpTransportError("无法读取 MCP 响应") from error
            if not line:
                raise McpTransportError("MCP 服务已关闭标准输出")
            if len(line) > MAX_MESSAGE:
                raise McpTransportError("MCP 响应超出大小上限")
            text = line.decode("utf-8", "replace").strip()
            if not text:
                continue
            try:
                message = json.loads(text)
            except ValueError:
                # stdout 只应承载协议消息；非协议行直接丢弃，不当作数据。
                log.debug("discarded non-protocol MCP stdout line")
                continue
            if not isinstance(message, dict):
                continue
            if message.get("jsonrpc") != "2.0":
                continue
            if "method" in message:
                if "id" in message:
                    await self._send({"jsonrpc": "2.0", "id": message["id"],
                                      "error": {"code": -32601, "message": "method not supported"}})
                continue
            reply = message
            if reply.get("id") != request_id:
                continue
            if "error" in reply:
                error = reply["error"]
                code = error.get("code") if isinstance(error, dict) else None
                raise McpToolError(f"MCP 错误 {code}" if type(code) is int else "MCP 工具错误")
            result = reply.get("result")
            return result if isinstance(result, dict) else {}

    async def _request(self, method: str, params: dict) -> dict:
        self._next_id += 1
        request_id = self._next_id
        await self._send({
            "jsonrpc": "2.0", "id": request_id, "method": method, "params": params,
        })
        return await self._read_response(request_id)

    # ------------------------------------------------------------ 调用

    async def call_tool(self, name: str, arguments: dict) -> dict:
        """串行调用一个工具；任何失败都会重建会话，避免复用半死进程。"""
        async with self._lock:
            try:
                await self._start()
                result = await asyncio.wait_for(
                    self._request("tools/call", {"name": name, "arguments": arguments}),
                    timeout=self.timeout,
                )
            except (TimeoutError, asyncio.TimeoutError):
                await self._shutdown()
                raise McpTimeout("知识库检索超时") from None
            except McpToolError:
                await self._shutdown()
                raise
            except BaseException:
                await self._shutdown()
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
    )


__all__ = [
    "McpTimeout", "McpToolError", "McpTransportError", "StdioMcpClient",
    "stdio_client_from_settings", "child_environment",
]
