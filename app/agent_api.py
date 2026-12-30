import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request, Response

from app.agent.business_client import BusinessAPIClient
from app.agent.intent import IntentError
from app.agent.llm import ModelNotConfigured, ModelUnavailableError, ModelUsage, current_model_usage
from app.agent.memory import MemoryProfile
from app.agent.run_context import RunLimitExceeded
from app.agent.schemas import AgentModel
from app.agent.session import (
    SessionConflict, SessionLimitExceeded, TurnInput, TurnRequest, TurnResult, run_turn,
)
from app.agent.trace import TRACE_HEADER, TurnTrace
from app.agent.trace_store import TraceWriteError
from app.agent.trajectory import begin_turn, end_turn
from app.config import settings
from app.security import authorization_token, required_user


router = APIRouter(prefix="/api/agent", tags=["Agent"])


class TurnResponse(AgentModel):
    success: Literal[True] = True
    data: TurnResult


async def _account_data(request, user, operation, *args):
    try:
        store = request.app.state.agent_sessions
        return await getattr(store, operation)(user["id"], request.state.auth_epoch, *args)
    except SessionConflict as error:
        raise HTTPException(
            409, error.message, headers={"X-LocalLife-Agent-Error": error.code},
        ) from None


@router.get("/memory")
async def list_memory(request: Request, before: Annotated[int | None, Query(gt=0, le=2**64 - 1)] = None,
                      user=Depends(required_user)):
    return {"success": True, "data": await _account_data(request, user, "list_memory", before)}


@router.put("/memory/profile")
async def save_profile(profile: MemoryProfile, request: Request, user=Depends(required_user)):
    return {"success": True, "data": await _account_data(request, user, "save_profile", profile)}


@router.delete("/memory")
async def clear_memory(
    request: Request,
    kind: Annotated[Literal["user_profile", "decision_turn"] | None, Query()] = None,
    user=Depends(required_user),
):
    deleted = await _account_data(request, user, "clear_memory", kind)
    return {"success": True, "data": {"deleted": deleted}}


@router.delete("/memory/{memory_id}", status_code=204)
async def delete_memory(memory_id: Annotated[int, Path(gt=0, le=2**64 - 1)], request: Request,
                        user=Depends(required_user)):
    if not await _account_data(request, user, "delete_memory", memory_id):
        raise HTTPException(404, "记忆不存在或已过期。")
    return Response(status_code=204)


@router.get("/sessions")
async def list_sessions(
    request: Request,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
    cursor: Annotated[str | None, Query(min_length=1, max_length=512)] = None,
    user=Depends(required_user),
):
    if cursor is not None and offset != 0:
        raise HTTPException(422, "offset 与 cursor 不能同时使用。")
    try:
        data = await _account_data(request, user, "list_sessions", offset, cursor)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    return {"success": True, "data": data}


@router.get("/sessions/detail")
async def session_detail(request: Request, session_id: Annotated[str, Query(min_length=1, max_length=64)],
                         user=Depends(required_user)):
    data = await _account_data(request, user, "session_result", session_id)
    if data is None:
        raise HTTPException(404, "会话不存在或已过期。")
    return {"success": True, "data": data}


@router.delete("/sessions/detail", status_code=204)
async def delete_session(
    request: Request,
    session_id: Annotated[str, Query(min_length=1, max_length=64)],
    user=Depends(required_user),
):
    if not await _account_data(request, user, "delete_session", session_id):
        raise HTTPException(404, "会话不存在或已过期。")
    return Response(status_code=204)


@router.get("/orchestration")
async def get_orchestration(request: Request):
    state = request.app.state
    mode = getattr(state, "agent_orchestration", None) or settings.agent_orchestration
    return {"success": True, "data": {
        "orchestration": mode,
        "model_configured": getattr(state, "agent_model", None) is not None,
    }}


@router.get("/traces/{trace_id}")
async def get_trace_detail(
    trace_id: Annotated[str, Path(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")],
    request: Request,
    user=Depends(required_user),
):
    store = getattr(request.app.state, "agent_traces", None)
    if store is None:
        raise HTTPException(404, "追踪记录不存在或已过期。")
    data = await store.get_trace(
        trace_id,
        user_id=user["id"],
        auth_epoch=getattr(request.state, "auth_epoch", None),
    )
    if data is None:
        raise HTTPException(404, "追踪记录不存在或已过期。")
    return {"success": True, "data": data}


async def _finish_failed_trace(
    trace: TurnTrace,
    *,
    status: str = "failed",
    error_code: str,
    error_message: str,
) -> None:
    try:
        await trace.finish_persistent(
            status=status,
            error_code=error_code,
            error_message=error_message,
        )
    except TraceWriteError:
        pass


@router.post("/turn", response_model=TurnResponse)
async def turn(
    body: TurnInput,
    request: Request,
    response: Response,
    user=Depends(required_user),
    idempotency_key: Annotated[
        str | None, Header(min_length=1, max_length=128, pattern=r"^[!-~]+$")
    ] = None,
):
    state = request.app.state
    model = state.agent_model
    model_name = (
        getattr(model, "model_name", None) or getattr(model, "model", None)
        if model is not None
        else None
    )
    orchestration = getattr(state, "agent_orchestration", None) or settings.agent_orchestration
    trace = TurnTrace(
        orchestration,
        store=getattr(state, "agent_traces", None),
        user_id=user["id"],
        session_id=body.session_id,
        model_name=model_name,
        auth_epoch=getattr(request.state, "auth_epoch", 0) or 0,
    )
    headers = {TRACE_HEADER: trace.trace_id}
    status = "failed"
    errors = ()
    usage = ModelUsage()
    context_token = current_model_usage.set(usage)
    trajectory_token = begin_turn(
        trace_id=trace.trace_id,
        session_id=body.session_id,
        user_id=user["id"],
    )
    try:
        turn_request = TurnRequest(
            user_id=user["id"], orchestration=orchestration, **body.model_dump(),
        )
        client = BusinessAPIClient(state.agent_http, token=authorization_token(request),
                                   knowledge=getattr(state, "agent_knowledge", None))
        result = await run_turn(
            state.agent_sessions, client, turn_request, model=model, trace=trace,
            idempotency_key=idempotency_key,
            auth_epoch=request.state.auth_epoch,
        )
        effective_trace_id = result.trace_id or trace.trace_id
        trace.trace_id = effective_trace_id
        output = TurnResponse(data=result)
        errors = tuple(error.get("code") for error in result.decision.get("errors", []))
        status = result.decision["status"]
        response_headers = {TRACE_HEADER: effective_trace_id} | usage.headers()
        if status == "failed" and "auth_error" in errors:
            response_headers["X-LocalLife-Agent-Error"] = "auth_error"
        response.headers.update(response_headers)
        return output
    except TraceWriteError as error:
        errors = ("trace_write_failed",)
        raise HTTPException(
            500,
            error.message,
            headers=headers | usage.headers() | {"X-LocalLife-Agent-Error": "trace_write_failed"},
        ) from None
    except SessionConflict as error:
        errors = (error.code,)
        await _finish_failed_trace(trace, error_code=error.code, error_message=error.message)
        raise HTTPException(
            409, error.message, headers=headers | {"X-LocalLife-Agent-Error": error.code},
        ) from None
    except SessionLimitExceeded as error:
        limited = error.code == "max_turns_exceeded"
        errors = ("max_turns_exceeded" if limited else "session_capacity",)
        await _finish_failed_trace(trace, error_code=errors[0], error_message=error.message)
        raise HTTPException(
            409 if limited else 503,
            error.message,
            headers=headers | {"X-LocalLife-Agent-Error": errors[0]},
        ) from None
    except (ModelNotConfigured, ModelUnavailableError) as error:
        errors = ("model_unavailable",)
        message = (
            "Agent 模型暂不可用，请检查模型配置后重试。"
            if isinstance(error, ModelNotConfigured)
            else str(error)
        )
        await _finish_failed_trace(trace, error_code="model_unavailable", error_message=message)
        raise HTTPException(
            503, message, headers=headers | usage.headers() | {"X-LocalLife-Agent-Error": "model_unavailable"},
        ) from None
    except IntentError as error:
        errors = ("intent_error",)
        await _finish_failed_trace(trace, error_code="intent_error", error_message=str(error))
        raise HTTPException(
            502, "没能理解这条消息，请换个说法再试。",
            headers=headers | usage.headers() | {"X-LocalLife-Agent-Error": "intent_error"},
        ) from None
    except RunLimitExceeded as error:
        errors = (error.code,)
        await _finish_failed_trace(trace, error_code=error.code, error_message=error.message)
        raise HTTPException(
            504, error.message,
            headers=headers | usage.headers() | {"X-LocalLife-Agent-Error": error.code},
        ) from None
    except asyncio.CancelledError:
        status = "cancelled"
        errors = ("cancelled",)
        await _finish_failed_trace(trace, status="cancelled", error_code="cancelled", error_message="请求已取消。")
        raise
    except Exception:
        errors = ("internal_error",)
        await _finish_failed_trace(trace, error_code="internal_error", error_message="服务器异常，请提供追踪编号。")
        raise HTTPException(500, "服务器异常，请提供追踪编号。", headers=headers | usage.headers()) from None
    finally:
        end_turn(trajectory_token)
        current_model_usage.reset(context_token)
        trace.finish(status, errors)
