"""scripts/measure_real_speed.py の、会話の切り出しと集計を確かめる。"""

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "measure_real_speed", Path(__file__).resolve().parents[1] / "scripts" / "measure_real_speed.py"
)
real_speed = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(real_speed)


def _conversation(lengths: list[int]) -> list[dict]:
    """prompt_tokens が lengths の順に並ぶ、最小の mini-SWE-agent の会話を作る。"""
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for i, n in enumerate(lengths):
        response = {"usage": {"prompt_tokens": n}}
        messages.append({"role": "assistant", "content": str(i), "tool_calls": None, "extra": {"response": response}})
        messages.append({"role": "tool", "content": "out", "tool_call_id": "x", "extra": {}})
    return messages


def test_replay_turns_starts_near_target_and_drops_metadata():
    turns = real_speed.replay_turns(_conversation([1000, 2100, 2500, 3000, 3600]), 2000)
    assert [len(t) for t in turns] == [4, 6, 8, 10]
    assert turns[0][2] == {"role": "assistant", "content": "0"}


@pytest.mark.parametrize("lengths", [[1000, 5000, 6000, 7000, 8000], [2100, 2500, 1500, 1800], [2100, 2200]])
def test_replay_turns_rejects_unusable_conversations(lengths):
    # 目安の長さが無い、途中で文脈が縮む、続きの要求が足りない
    assert real_speed.replay_turns(_conversation(lengths), 2000) is None


def test_summarize_uses_total_tokens_over_total_time():
    def result(turn, prompt_n, predicted_n, predicted_ms):
        timings = {
            "prompt_n": prompt_n,
            "prompt_ms": 1000,
            "predicted_n": predicted_n,
            "predicted_ms": predicted_ms,
            "predicted_per_second": predicted_n / predicted_ms * 1000,
            "draft_n": 10,
            "draft_n_accepted": 4,
        }
        return {"target": 2000, "turn": turn, "wall_s": 1.0, "timings": timings}

    summary = real_speed.summarize([result(0, 900, 100, 1000), result(1, 100, 300, 9000)])
    assert summary["decode_tps"] == 40.0
    assert summary["decode_tps_median"] == pytest.approx(66.67)
    assert summary["prompt_tps"] == 500.0
    assert summary["cached_turn_prompt_n"] == 100
    assert summary["accept_rate"] == 0.4
    # 入力 2 秒 + 500 トークン×2 要求 ÷ 40 tok/s
    assert summary["nominal_total_s"] == 27.0


def test_parse_pairs_reads_yaml_values():
    assert real_speed._parse_pairs(["model-draft=null", "ubatch-size=1024", "spec-type=none"]) == {
        "model-draft": None,
        "ubatch-size": 1024,
        "spec-type": "none",
    }
