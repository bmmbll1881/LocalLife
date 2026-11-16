from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.api import router
from app.config import ROOT, settings
from app.schemas import fail
from app.services import BusinessError, Service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    svc = Service()
    app.state.service = svc
    try:
        await run_in_threadpool(svc.start)
        yield
    finally:
        await run_in_threadpool(svc.close)


app = FastAPI(title="LocalLife", version="1.0.0", lifespan=lifespan,
              description="LocalLife 本地生活平台 API")


@app.exception_handler(BusinessError)
async def business_error(request: Request, error: BusinessError):
    return JSONResponse(fail(str(error)))


@app.exception_handler(HTTPException)
async def http_error(request: Request, error: HTTPException):
    return JSONResponse(fail(str(error.detail)), status_code=error.status_code, headers=error.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError):
    messages = [".".join(str(item) for item in entry["loc"]) + ": " + entry["msg"] for entry in error.errors()]
    return JSONResponse(fail("参数错误：" + "; ".join(messages)), status_code=422)


@app.exception_handler(Exception)
async def server_error(request: Request, error: Exception):
    log.exception("请求处理失败: %s", request.url.path, exc_info=error)
    return JSONResponse(fail("服务器异常，请查看后端日志"), status_code=500)


@app.get("/api/health", tags=["系统"])
def health(request: Request):
    svc = request.app.state.service
    svc.redis.ping()
    svc.db.one("SELECT 1 AS ready")
    return {"success": True, "data": {"name": "LocalLife", "framework": "FastAPI"}}


app.include_router(router)

# Prevent unknown API requests from falling through to HTML/static assets.
@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"], include_in_schema=False)
def missing_api(path: str):
    raise HTTPException(404, "接口不存在")


settings.image_upload_dir.resolve().mkdir(parents=True, exist_ok=True)
app.mount("/imgs", StaticFiles(directory=settings.image_upload_dir.resolve()), name="images")
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
