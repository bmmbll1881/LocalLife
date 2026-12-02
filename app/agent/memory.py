"""User-owned preferences and grounded decision episodes."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import blake2s
import math
import unicodedata
from typing import Literal

from pydantic import Field, model_validator

from app.agent.schemas import AgentModel, DecisionRequest


PROFILE_TTL_DAYS = 180
EPISODE_TTL_DAYS = 30
RECALL_CANDIDATES = 100


class MemoryProfile(AgentModel):
    budget_per_person_fen: int | None = Field(default=None, strict=True, ge=0, le=1_000_000_000)
    radius_m: int | None = Field(default=None, strict=True, ge=1, le=50_000)
    category: str | None = Field(default=None, min_length=1, max_length=80)
    dietary_preferences: str | None = Field(default=None, min_length=1, max_length=240)

    @model_validator(mode="after")
    def validate_preferences(self):
        values = self.model_dump(exclude_none=True)
        if not values or any(isinstance(value, str) and not value.strip() for value in values.values()):
            raise ValueError("请填写明确的长期偏好。")
        return self


class Episode(AgentModel):
    category: str
    people: int | None
    budget_per_person_fen: int | None
    radius_m: int | None
    changed_fields: list[str]
    # Outcomes are decision metadata. No model output, business note, or claim is copied.
    suggestion_count: int

    @classmethod
    def from_conditions(cls, conditions: DecisionRequest, previous: DecisionRequest, suggestion_count: int):
        category = conditions.search_keyword if conditions.search_keyword is not None else conditions.preference_text
        fields = ("preference_text", "search_keyword", "people", "budget_per_person_fen", "radius_m")
        changed = [key for key in fields if getattr(conditions, key) != getattr(previous, key)]
        if not category or not category.strip() or not changed:
            return None
        return cls(
            category=category[:100], people=conditions.people,
            budget_per_person_fen=conditions.budget_per_person_fen,
            radius_m=conditions.radius_m, changed_fields=changed, suggestion_count=suggestion_count,
        )


class MemorySource(AgentModel):
    kind: Literal["user_profile", "decision_turn"]
    session_id: str | None = None
    turn_index: int | None = None
    revision: int | None = None
    occurred_at: datetime | None = None


class MemoryItem(AgentModel):
    id: int
    profile: MemoryProfile | None = None
    episode: Episode | None = None
    source: MemorySource
    updated_at: datetime
    expires_at: datetime


class MemoryUse(AgentModel):
    id: int
    source: MemorySource
    fields: list[str]
    dietary_preferences: str | None = None
    record_updated_at: datetime | None = Field(default=None, exclude_if=lambda value: value is None)


def memory_vector(value: str) -> dict[str, int]:
    """Build a local character bigram/trigram vector without sending user data away."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = "".join(char for char in normalized if char.isalnum())
    if len(normalized) <= 1:
        return {normalized: 1} if normalized else {}
    grams = (
        normalized[index:index + length]
        for length in (2, 3)
        for index in range(len(normalized) - length + 1)
    )
    return dict(Counter(blake2s(gram.encode(), digest_size=8).hexdigest() for gram in grams))


def recall_episode(query: str, candidates, *, now: datetime):
    query_vector = memory_vector(query)
    query_length = math.sqrt(sum(value * value for value in query_vector.values()))
    if not query_length:
        return None
    ranked = []
    for item, vector in candidates:
        length = math.sqrt(sum(value * value for value in vector.values()))
        if not length:
            continue
        relevance = sum(value * vector.get(key, 0) for key, value in query_vector.items()) / (query_length * length)
        if relevance < 0.65:
            continue
        age_days = max(0, (now - item.updated_at).total_seconds()) / 86_400
        score = relevance * 0.9 + 0.1 * math.exp(-age_days / 14)
        ranked.append((score, item.updated_at, item.id, item))
    best = max(ranked, default=None)
    return best[-1] if best else None


def apply_memory(
    conditions: DecisionRequest,
    profile: MemoryItem | None,
    candidates,
    *,
    skip_fields: frozenset[str] = frozenset(),
):
    updates = {}
    used = []
    if profile is not None:
        preference = profile.profile
        fields = {}
        for key in ("budget_per_person_fen", "radius_m"):
            value = getattr(preference, key)
            if getattr(conditions, key) is None and key not in skip_fields and value is not None:
                fields[key] = value
        if conditions.preference_text is None and preference.category:
            fields.update(preference_text=preference.category, search_keyword=preference.category)
        updates.update(fields)
        if fields or preference.dietary_preferences:
            used.append(MemoryUse(id=profile.id, source=profile.source, fields=list(fields),
                                  dietary_preferences=preference.dietary_preferences,
                                  record_updated_at=profile.updated_at))

    # An empty extracted keyword is an explicit request for clarification in the graph.
    query = conditions.search_keyword
    if query is None:
        query = conditions.preference_text or updates.get("search_keyword")
    match = recall_episode(query, candidates, now=datetime.now(timezone.utc)) if query else None
    if match is not None:
        fields = {}
        for key in ("people", "budget_per_person_fen", "radius_m"):
            value = getattr(match.episode, key)
            if getattr(conditions, key) is None and key not in updates and key not in skip_fields and value is not None:
                fields[key] = value
        updates.update(fields)
        if fields:
            used.append(MemoryUse(id=match.id, source=match.source, fields=list(fields),
                                  record_updated_at=match.updated_at))

    if not updates:
        return conditions, used
    return DecisionRequest.model_validate(conditions.model_dump() | updates), used
