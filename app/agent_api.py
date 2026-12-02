import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request, Response

from app.agent.business_client import BusinessAPIClient
from app.agent.intent import IntentError
from app.agent.llm import ModelNotConfigured, ModelUsage, current_model_usage
from app.agent.memory import MemoryProfile
from app.agent.run_context import RunLimitExceeded
from app.agent.schemas import AgentModel
from app.agent.session import (
    SessionConflict, SessionLimitExceeded, TurnInput, TurnRequest, TurnResult, run_turn,
)
from app.agent.trace import TRACE_HEADER, TurnTrace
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
    trace = TurnTrace(body.orchestration)
    headers = {TRACE_HEADER: trace.trace_id}
    state = request.app.state
    status = "failed"
    errors = ()
    usage = ModelUsage()
    context_token = current_model_usage.set(usage)
    try:
        turn_request = TurnRequest(user_id=user["id"], **body.model_dump())
        client = BusinessAPIClient(state.agent_http, token=authorization_token(request),
                                   knowledge=getattr(state, "agent_knowledge", None))
        result = await run_turn(
            state.agent_sessions, client, turn_request, model=state.agent_model, trace=trace,
            idempotency_key=idempotency_key,
            auth_epoch=request.state.auth_epoch,
        )
        output = TurnResponse(data=result)
        errors = tuple(error.get("code") for error in result.decision.get("errors", []))
        status = result.decision["status"]
        response_headers = headers | usage.headers()
        if status == "failed" and "auth_error" in errors:
            response_headers["X-LocalLife-Agent-Error"] = "auth_error"
        response.headers.update(response_headers)
        return output
    except SessionConflict as error:
        errors = (error.code,)
        raise HTTPException(
            409, error.message, headers=headers | {"X-LocalLife-Agent-Error": error.code},
        ) from None
    except SessionLimitExceeded as error:
        limited = error.code == "max_turns_exceeded"
        errors = ("max_turns_exceeded" if limited else "session_capacity",)
        raise HTTPException(
            409 if limited else 503,
            error.message,
            headers=headers | {"X-LocalLife-Agent-Error": errors[0]},
        ) from None
    except ModelNotConfigured:
        errors = ("model_unavailable",)
        message = (
            "模型规划暂不可用。请取消勾选「启用模型规划（实验）」后重新提交。"
            if body.orchestration == "model_planner" else "文本模式暂不可用，请使用结构化条件。"
        )
        raise HTTPException(
            503, message, headers=headers | {"X-LocalLife-Agent-Error": "model_unavailable"},
        ) from None
    except IntentError:
        errors = ("intent_error",)
        raise HTTPException(502, "本轮需求提取失败，请重试或使用结构化条件。", headers=headers | usage.headers()) from None
    except RunLimitExceeded as error:
        errors = (error.code,)
        raise HTTPException(
            504, error.message,
            headers=headers | usage.headers() | {"X-LocalLife-Agent-Error": error.code},
        ) from None
    except asyncio.CancelledError:
        status = "cancelled"
        errors = ("cancelled",)
        raise
    except Exception:
        errors = ("internal_error",)
        raise HTTPException(500, "服务器异常，请提供追踪编号。", headers=headers | usage.headers()) from None
    finally:
        current_model_usage.reset(context_token)
        trace.finish(status, errors)
