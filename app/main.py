from contextlib import AsyncExitStack, asynccontextmanager
import logging
from uuid import uuid4

import httpx2
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.agent.knowledge import service_from_settings
from app.agent.llm import ModelNotConfigured, build_chat_model, count_model_attempt
from app.agent.trace import TRACE_HEADER
from app.agent_api import router as agent_router
from app.api import router
from app.config import ROOT, settings
from app.schemas import fail
from app.services import BusinessError, Service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx2").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    svc = Service()
    app.state.service = svc
    try:
        await run_in_threadpool(svc.start)
        async with AsyncExitStack() as stack:
            app.state.agent_sessions = svc.agent_sessions
            app.state.agent_traces = getattr(svc, "agent_traces", None)
            app.state.agent_orchestration = settings.agent_orchestration
            app.state.agent_knowledge = service_from_settings(settings)
            stack.push_async_callback(app.state.agent_knowledge.close)
            async def agent_business_app(scope, receive, send):
                internal_scope = {**scope, "locallife.agent.internal": True}
                await app(internal_scope, receive, send)

            transport = httpx2.ASGITransport(
                app=agent_business_app, raise_app_exceptions=False,
            )
            app.state.agent_http = await stack.enter_async_context(
                httpx2.AsyncClient(transport=transport, base_url="http://locallife.internal")
            )
            model_http = stack.enter_context(httpx2.Client())
            model_async_http = await stack.enter_async_context(
                httpx2.AsyncClient(event_hooks={"request": [count_model_attempt]})
            )
            try:
                app.state.agent_model = build_chat_model(
                    http_client=model_http, http_async_client=model_async_http
                )
            except ModelNotConfigured:
                app.state.agent_model = None
            yield
    finally:
        await run_in_threadpool(svc.close)


app = FastAPI(title="LocalLife", version="1.0.0", lifespan=lifespan,
              description="LocalLife 本地生活平台 API")


def _agent_error_response(
    request: Request,
    payload: dict,
    *,
    status_code: int,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    out_headers = dict(headers) if headers else {}
    if request.url.path.startswith("/api/agent"):
        trace_id = out_headers.get(TRACE_HEADER) or out_headers.get(TRACE_HEADER.lower())
        if not trace_id:
            trace_id = uuid4().hex
            out_headers[TRACE_HEADER] = trace_id
        payload = {**payload, "traceId": trace_id}
    return JSONResponse(payload, status_code=status_code, headers=out_headers or None)


@app.exception_handler(BusinessError)
async def business_error(request: Request, error: BusinessError):
    return JSONResponse(fail(str(error)))


@app.exception_handler(HTTPException)
async def http_error(request: Request, error: HTTPException):
    return _agent_error_response(
        request, fail(str(error.detail)), status_code=error.status_code, headers=error.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError):
    messages = [".".join(str(item) for item in entry["loc"]) + ": " + entry["msg"] for entry in error.errors()]
    return _agent_error_response(request, fail("参数错误：" + "; ".join(messages)), status_code=422)


@app.exception_handler(Exception)
async def server_error(request: Request, error: Exception):
    if request.scope.get("locallife.agent.internal"):
        log.warning("Agent 内部业务请求失败")
    else:
        log.exception("请求处理失败: %s", request.url.path, exc_info=error)
    return _agent_error_response(request, fail("服务器异常，请查看后端日志"), status_code=500)


@app.get("/api/health", tags=["系统"])
def health(request: Request):
    svc = request.app.state.service
    svc.redis.ping()
    svc.db.one("SELECT 1 AS ready")
    return {"success": True, "data": {"name": "LocalLife", "framework": "FastAPI"}}


app.include_router(router)
app.include_router(agent_router)

# Prevent unknown API requests from falling through to HTML/static assets.
@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"], include_in_schema=False)
def missing_api(path: str):
    raise HTTPException(404, "接口不存在")


settings.image_upload_dir.resolve().mkdir(parents=True, exist_ok=True)
app.mount("/imgs", StaticFiles(directory=settings.image_upload_dir.resolve()), name="images")
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
