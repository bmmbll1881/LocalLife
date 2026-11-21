"""Real storage check for the live evaluation suite's structured HTTP scenario."""

import json

import pytest

from app.agent import llm
from scripts.agent_eval_cases import MODES, budget_turns


@pytest.fixture
def model_disabled(monkeypatch):
    def disable(**kwargs):
        raise llm.ModelNotConfigured

    # The isolated storage fixture reloads app.main, so patch the imported definition first.
    from app import main

    original = main.build_chat_model
    with monkeypatch.context() as model_patch:
        model_patch.setattr(llm, "build_chat_model", disable)
        try:
            yield
        finally:
            # The reloaded module retains its imported reference.
            if main.build_chat_model is disable:
                main.build_chat_model = original


@pytest.mark.parametrize("mode", MODES)
def test_live_budget(model_disabled, ctx, tmp_path, mode):
    actor = ctx.register()
    shop_ids = tuple(ctx.shop(actor, name=f"美食评测{index}", avgPrice=price)
                     for index, price in enumerate((60, 120, None), 1))
    note_id = ctx.blog(actor, shop_ids[0])
    voucher_id = ctx.voucher(actor, shop_ids[0])
    result = budget_turns(ctx.client, mode, {"Authorization": actor.token}, shop_ids, "美食",
                          note_id=note_id, voucher_id=voucher_id)
    (tmp_path / "agent-eval-metrics.json").write_text(json.dumps(result), encoding="utf-8")
