"""Run the production ASGI app with isolated storage for local smoke checks."""

import asyncio
import logging
import os
from pathlib import Path
import re

import redis
from sqlalchemy.engine import make_url
import uvicorn

from tests.redis_namespace import NamespacedRedis


async def serve(application, control: Path):
    server = uvicorn.Server(uvicorn.Config(
        application, host="127.0.0.1", port=0, access_log=False,
        log_level="critical", timeout_graceful_shutdown=10,
    ))
    task = asyncio.create_task(server.serve())
    while not server.started and not task.done():
        await asyncio.sleep(0.02)
    if server.started:
        port = server.servers[0].sockets[0].getsockname()[1]
        ready = control / "ready.tmp"
        ready.write_text(f"{port}\n{os.getpid()}", encoding="ascii")
        ready.replace(control / "ready")
        while not task.done() and not (control / "stop").exists():
            await asyncio.sleep(0.02)
        server.should_exit = True
    await task
    if not server.started:
        raise RuntimeError("uvicorn_startup_failed")


def main():
    prefix = os.environ.get("LOCALLIFE_RECOVERY_PREFIX", "")
    match = re.fullmatch(r"locallife:acceptance:recovery_([a-f0-9]{32}):", prefix)
    url = make_url(os.environ["DATABASE_URL"])
    restored = (os.environ.get("LOCALLIFE_RECOVERY_RESTORED") == "1" and
                re.fullmatch(r"locallife_restore_[a-f0-9]{32}", url.database or ""))
    if not match or not (restored or url.database == f"locallife_recov_{match[1]}"):
        raise RuntimeError("unsafe_recovery_storage")
    control = Path(os.environ["LOCALLIFE_RECOVERY_CONTROL"])
    if not control.is_dir():
        raise RuntimeError("missing_recovery_control")

    redis.Redis = lambda **kwargs: NamespacedRedis(prefix, **kwargs)
    import app.main as application
    from app.agent import tool_agent
    from app.agent.llm import ModelNotConfigured
    from app.agent.run_context import AgentContext

    def disabled(**_kwargs):
        raise ModelNotConfigured("Isolated check disables model requests")

    real_model = os.environ.get("LOCALLIFE_RECOVERY_REAL_MODEL") == "1"
    if not real_model:
        application.build_chat_model = disabled
    logging.getLogger().setLevel(logging.CRITICAL)
    trace_log = logging.getLogger("locallife.agent.turn")
    trace_log.setLevel(logging.INFO)

    class ObservedContext(AgentContext):
        async def _invoke_tool(self, name, /, **arguments):
            trace_log.info('{"event":"isolated_tool_attempt"}')
            return await super()._invoke_tool(name, **arguments)

    tool_agent.AgentContext = ObservedContext
    asyncio.run(serve(application.app, control))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Isolated server failed ({type(error).__name__})", flush=True)
        raise SystemExit(1) from None
