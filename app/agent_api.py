from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request

from app.agent.business_client import BusinessAPIClient
from app.agent.intent import IntentError
from app.agent.llm import ModelNotConfigured
from app.agent.run_context import RunLimitExceeded
from app.agent.schemas import AgentModel
from app.agent.session import SessionLimitExceeded, TurnInput, TurnRequest, TurnResult, run_turn
from app.security import authorization_token, required_user


router = APIRouter(prefix="/api/agent", tags=["Agent"])


class TurnResponse(AgentModel):
    success: Literal[True] = True
    data: TurnResult


@router.post("/turn", response_model=TurnResponse)
async def turn(body: TurnInput, request: Request, user=Depends(required_user)):
    state = request.app.state
    turn_request = TurnRequest(user_id=user["id"], **body.model_dump())
    client = BusinessAPIClient(state.agent_http, token=authorization_token(request))
    try:
        result = await run_turn(
            state.agent_sessions, client, turn_request, model=state.agent_model
        )
    except SessionLimitExceeded as error:
        status = 409 if error.code == "max_turns_exceeded" else 503
        raise HTTPException(status, error.message) from error
    except ModelNotConfigured as error:
        raise HTTPException(503, "文本模式暂不可用，请使用结构化条件。") from error
    except IntentError as error:
        raise HTTPException(502, "本轮需求提取失败，请重试或使用结构化条件。") from error
    except RunLimitExceeded as error:
        raise HTTPException(504, error.message) from error
    return TurnResponse(data=result)
