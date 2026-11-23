"""Run the production ASGI app with isolated storage and no model."""

import asyncio
import logging
import os
from pathlib import Path
import re

from langchain_core.messages import AIMessage
import redis
from sqlalchemy.engine import make_url
import uvicorn

from tests.redis_namespace import NamespacedRedis


FAULT_MODES = ("invalid", "error")


class PlannerFaultModel:
    """Deterministic model substitute that fails only when planning is attempted."""

    def __init__(self, mode: str):
        self.mode = mode

    async def ainvoke(self, _messages, **_kwargs):
        logging.getLogger("locallife.agent.turn").info(
            '{"event":"recovery_planner_fault","mode":"%s"}' % self.mode
        )
        if self.mode == "error":
            raise RuntimeError("Recovery planner failure injection")
        return AIMessage(content='{"first":"verification"}')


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
    from app.agent import graph, supervisor
    from app.agent.run_context import AgentContext
    from app.agent.llm import ModelNotConfigured
    from app.agent.run_context import RunBudget

    def disabled(**_kwargs):
        raise ModelNotConfigured("Recovery evaluation disables model requests")

    fault = os.environ.get("LOCALLIFE_RECOVERY_PLANNER_FAULT", "").strip()
    real_model = os.environ.get("LOCALLIFE_RECOVERY_REAL_MODEL") == "1"
    if fault and fault not in FAULT_MODES:
        raise RuntimeError("unknown_planner_fault")
    if fault and real_model:
        raise RuntimeError("planner_fault_requires_disabled_model")
    if not real_model:
        application.build_chat_model = (
            (lambda **_kwargs: PlannerFaultModel(fault)) if fault else disabled
        )
    logging.getLogger().setLevel(logging.CRITICAL)
    trace_log = logging.getLogger("locallife.agent.turn")
    trace_log.setLevel(logging.INFO)

    class ObservedContext(AgentContext):
        async def _invoke_tool(self, name, /, **arguments):
            trace_log.info('{"event":"recovery_tool_attempt"}')
            return await super()._invoke_tool(name, **arguments)

    graph.AgentContext = supervisor.AgentContext = ObservedContext
    capacity_fault = os.environ.get("LOCALLIFE_CAPACITY_FAULT")
    if capacity_fault == "slow_intent":
        import app.agent_api as agent_api

        class SlowIntentModel:
            async def ainvoke(self, *_args, **_kwargs):
                await asyncio.sleep(10)

        run_turn = agent_api.run_turn

        async def short_budget_turn(*args, **kwargs):
            return await run_turn(*args, **kwargs, budget=RunBudget(max_seconds=0.3))

        application.build_chat_model = lambda **_kwargs: SlowIntentModel()
        agent_api.run_turn = short_budget_turn
    elif capacity_fault == "hold_turns":
        from app.agent import session

        original = session.run_supervisor

        async def hold_session_lock(*args, **kwargs):
            await asyncio.sleep(2)
            return await original(*args, **kwargs)

        session.run_supervisor = hold_session_lock
    asyncio.run(serve(application.app, control))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Recovery server failed ({type(error).__name__})", flush=True)
        raise SystemExit(1) from None
