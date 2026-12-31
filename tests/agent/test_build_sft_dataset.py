"""Unit tests for dual-lane SFT dataset construction."""

from __future__ import annotations

import json

from scripts.build_sft_dataset import (
    compress_old_observations,
    is_turn_training_eligible,
    normalize_message,
    process_trajectories,
)


def _make_clean_turn(
    case_id: str = "c1",
    *,
    bucket: str = "category_search",
    rejects: dict | None = None,
    training_eligible: bool = True,
    tool_content_size: int = 20,
) -> dict:
    obs_a = json.dumps({"shops": [{"shop_id": 1, "note": "x" * tool_content_size}]})
    obs_b = json.dumps({"shops": [{"shop_id": 1, "vouchers": ["y" * tool_content_size]}]})
    obs_c = json.dumps({"shops": [{"shop_id": 1, "evidence": ["z" * tool_content_size]}]})
    return {
        "case_id": case_id,
        "bucket": bucket,
        "trace_id": f"trace-{case_id}",
        "turn_index": 1,
        "attempt": 1,
        "http_status": 200,
        "case_passed": True,
        "training_eligible": training_eligible,
        "decision": {"status": "completed"},
        "trace_failures": {
            "rejects_by_code": rejects or {},
            "verify_failed": 0,
            "voucher_snapshot_missing": 0,
            "other_error_codes": {},
        },
        "capture": {
            "intent_model_calls": [
                {
                    "status": "completed",
                    "messages": [
                        {"role": "system", "content": "sys intent"},
                        {"role": "user", "content": '{"text": "find food"}'},
                    ],
                    "response": {"role": "assistant", "content": '{"search_keyword": "food"}'},
                }
            ],
            "agent_model_calls": [
                {
                    "status": "completed",
                    "tools": [
                        {"name": "find_shops", "description": "search", "parameters": {"type": "object", "properties": {}}}
                    ],
                    "messages": [
                        {"role": "system", "content": "sys agent"},
                        {"role": "user", "content": '{"conditions": {}}'},
                    ],
                    "response": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "t1", "name": "find_shops", "args": {}}],
                    },
                },
                {
                    "status": "completed",
                    "tools": [
                        {"name": "find_shops", "description": "search", "parameters": {"type": "object", "properties": {}}}
                    ],
                    "messages": [
                        {"role": "system", "content": "sys agent"},
                        {"role": "user", "content": '{"conditions": {}}'},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "name": "find_shops", "args": {}}]},
                        {"role": "tool", "name": "find_shops", "tool_call_id": "t1", "content": obs_a},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "name": "list_shop_vouchers", "args": '{"shop_ids": [1]}'}]},
                        {"role": "tool", "name": "list_shop_vouchers", "tool_call_id": "t2", "content": obs_b},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "t3", "name": "get_shop_evidence", "args": {"shop_ids": [1]}}]},
                        {"role": "tool", "name": "get_shop_evidence", "tool_call_id": "t3", "content": obs_c},
                    ],
                    "response": {
                        "role": "assistant",
                        "content": '{"recommendations": [{"shop_id": 1, "reason": "ok"}], "excluded": []}',
                        "tool_calls": [],
                    },
                },
            ],
        },
    }


def test_normalize_tool_call_args_is_dict():
    msg = normalize_message({
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "name": "find_shops", "args": '{"type_id": 100}'}],
    })
    assert isinstance(msg["tool_calls"][0]["function"]["arguments"], dict)
    assert msg["tool_calls"][0]["function"]["arguments"] == {"type_id": 100}


def test_filters_ineligible_and_dedupes():
    clean = _make_clean_turn("c1")
    dup = _make_clean_turn("c2")  # identical messages
    noisy = _make_clean_turn("c3", rejects={"invalid_input": 1})
    flagged = _make_clean_turn("c4", training_eligible=False)
    assert is_turn_training_eligible(clean)
    assert not is_turn_training_eligible(noisy)
    assert not is_turn_training_eligible(flagged)

    intent_train, agent_train, eval_only, summary = process_trajectories([clean, dup, noisy, flagged])
    assert len(intent_train) == 1
    assert len(agent_train) == 1
    assert len(eval_only) == 0
    assert summary["skipped_ineligible"] == 2
    assert summary["deduped"] == 2  # both lanes of dup
    assert agent_train[0]["sample_weight"] == 1.0
    assert agent_train[0]["tools"][0]["type"] == "function"
    # Arguments inside packed history must all be dicts
    for m in agent_train[0]["messages"]:
        for tc in m.get("tool_calls") or []:
            assert isinstance(tc["function"]["arguments"], dict)


def test_compresses_old_tool_observations_and_marks_weight():
    long_turn = _make_clean_turn("long", tool_content_size=500)

    def char_len_counter(sample: dict) -> int:
        return len(json.dumps(sample["messages"], ensure_ascii=False))

    intent_train, agent_train, eval_only, summary = process_trajectories(
        [long_turn],
        max_tokens=1500,
        compressed_weight=0.5,
        token_counter=char_len_counter,
        keep_recent_tools=1,
    )
    assert len(intent_train) == 1
    assert len(agent_train) == 1
    assert len(eval_only) == 0
    assert summary["compressed"] == 1
    sample = agent_train[0]
    assert sample["compressed"] is True
    assert sample["sample_weight"] == 0.5
    # Original assistant actions must remain intact
    assistant_msgs = [m for m in sample["messages"] if m["role"] == "assistant"]
    assert len(assistant_msgs) == 4
    assert assistant_msgs[-1]["content"].startswith('{"recommendations"')
    # Old tool obs compressed, most recent kept
    tool_msgs = [m for m in sample["messages"] if m["role"] == "tool"]
    assert json.loads(tool_msgs[0]["content"])["compressed"] is True
    assert "evidence" in tool_msgs[-1]["content"]


def test_still_too_long_after_compression_is_eval_only():
    huge_turn = _make_clean_turn("huge", tool_content_size=2000)

    def char_len_counter(sample: dict) -> int:
        return len(json.dumps(sample["messages"], ensure_ascii=False))

    _, agent_train, eval_only, summary = process_trajectories(
        [huge_turn],
        max_tokens=600,
        token_counter=char_len_counter,
        keep_recent_tools=1,
    )
    assert len(agent_train) == 0
    assert len(eval_only) == 1
    assert eval_only[0]["eval_only"] is True
    assert eval_only[0]["training_eligible"] is False
    assert summary["eval_only_too_long"] == 1


def test_compress_old_observations_keeps_recent():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "name": "a", "tool_call_id": "1", "content": json.dumps({"shops": [1, 2, 3], "pad": "x" * 200})},
        {"role": "tool", "name": "b", "tool_call_id": "2", "content": json.dumps({"items": [1, 2], "pad": "y" * 200})},
    ]
    out, count = compress_old_observations(msgs, keep_recent_tools=1)
    assert count == 1
    assert json.loads(out[1]["content"])["shop_count"] == 3
    assert "pad" in out[2]["content"]
