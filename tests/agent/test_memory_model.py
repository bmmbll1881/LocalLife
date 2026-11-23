"""Pure tests for memory extraction boundaries and vector ranking."""

from datetime import datetime, timedelta, timezone

from app.agent.memory import (
    Episode, MemoryItem, MemoryProfile, MemorySource, apply_memory, memory_vector, recall_episode,
)
from app.agent.schemas import DecisionRequest


def _episode_item(identifier, category, age_days):
    now = datetime.now(timezone.utc)
    return MemoryItem(
        id=identifier, source=MemorySource(kind="decision_turn"),
        episode=Episode(category=category, people=2, budget_per_person_fen=6000,
                        radius_m=None, suggestion_count=1, changed_fields=["people"]),
        updated_at=now - timedelta(days=age_days), expires_at=now + timedelta(days=1),
    ), memory_vector(category)


def test_explicit_conditions_override_profile_and_stay_separate_from_recalled_values():
    profile = MemoryItem(
        id=10, profile=MemoryProfile(category="粤式早茶", budget_per_person_fen=8000),
        source=MemorySource(kind="user_profile"), updated_at=datetime.now(timezone.utc),
        expires_at=datetime.now(timezone.utc) + timedelta(days=10),
    )
    conditions = DecisionRequest(preference_text="粤式早茶", budget_per_person_fen=0)
    result, used = apply_memory(conditions, profile, [_episode_item(2, "粤式早茶", 3)])

    assert result.budget_per_person_fen == 0
    assert result.people == 2
    assert [item.id for item in used] == [2]
    assert used[0].fields == ["people"]


def test_recall_observes_query_and_recency_and_requires_grounded_changed_episode():
    candidates = [_episode_item(1, "粤式早茶", 20), _episode_item(2, "粤式早茶", 1),
                  _episode_item(3, "宠物医院", 0)]
    assert recall_episode("粤式早茶", candidates, now=datetime.now(timezone.utc)).id == 2
    assert recall_episode("羽毛球", candidates, now=datetime.now(timezone.utc)) is None

    base = DecisionRequest(preference_text="粤式早茶", people=2, budget_per_person_fen=6000)
    assert Episode.from_conditions(base, base, 1) is None
    next_conditions = base.model_copy(update={"radius_m": 900})
    summary = Episode.from_conditions(next_conditions, base, 1)
    assert summary.changed_fields == ["radius_m"]
