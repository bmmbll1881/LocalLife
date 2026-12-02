"""Constrained ordering of independent experts.

Hard invariant: planner models only receive structured counts and booleans, and
never consume raw user note or knowledge excerpt text.
"""

import asyncio
import json
from typing import Literal

from langchain_core.language_models import BaseChatModel
from app.agent.llm import complete_json
from app.agent.schemas import AgentModel
from app.agent.tasks import AgentRole


class ExpertPriority(AgentModel):
    first: Literal["evidence", "voucher"]


class ModelPlanner:
    """Orders independent experts without exposing untrusted evidence excerpts to the model."""

    def __init__(self, model: BaseChatModel):
        self.model = model

    async def prioritize(self, state, context) -> AgentRole:
        request = state["request"]
        features = {
            "candidate_count": len(state["candidates"]),
            "has_budget": request["budget_per_person_fen"] is not None,
            "has_bill": state["bill_amount_fen"] is not None,
            "conditions_confirmed": state["conditions_confirmed"],
        }
        response = await asyncio.wait_for(
            complete_json(
                self.model,
                system=(
                    'Choose the first independent expert. Return JSON with one field '
                    '"first", either "evidence" (reviews) or "voucher" (offer and cost). '
                    'Prioritize voucher when a confirmed bill needs evaluation, evidence otherwise.'
                ),
                user=json.dumps(features),
                schema=ExpertPriority,
            ),
            timeout=min(8.0, context.check_time()),
        )
        return AgentRole(response.first)
