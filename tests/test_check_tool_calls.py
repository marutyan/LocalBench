"""ツール呼び出しの検査スクリプトが、正しい呼び出しを通し、壊れた呼び出しを正しい分類で落とすことを確かめる。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

# scripts/ はパッケージではないので、ファイルから読み込む
_SPEC = importlib.util.spec_from_file_location(
    "check_tool_calls", Path(__file__).resolve().parents[1] / "scripts" / "check_tool_calls.py"
)
ctc = importlib.util.module_from_spec(_SPEC)
sys.modules["check_tool_calls"] = ctc
_SPEC.loader.exec_module(ctc)

WRITE = ctc.Call("write_file", {"path": "src/a/parser_10.py", "content": 'x = "あ"\n\nprint(x)', "overwrite": True})
SHELL = ctc.Call("run_shell", {"command": "ls -la 'src dir'", "timeout_ms": 5000, "cwd": None})
TICKET = ctc.Call(
    "create_ticket",
    {
        "title": "設定を読み直す処理",
        "priority": "high",
        "labels": ["cache", "tensor"],
        "detail": {"assignee": None, "estimate_hours": 2.5, "links": [{"url": "https://example.com/a", "line": 3}]},
    },
)


def _kinds(call: Any, **changes: Any) -> set[str]:
    """正しい引数の一部を変えて判定し、出た分類を返す。値が ... の項目は取り除く。"""
    args = {k: v for k, v in {**call.args, **changes}.items() if v is not ...}
    return {kind for kind, _ in ctc.judge_call(call, json.dumps(args, ensure_ascii=False))}


@pytest.mark.parametrize("call", [WRITE, SHELL, TICKET])
def test_correct_calls_pass(call: Any) -> None:
    assert _kinds(call) == set()


def test_surrounding_newline_is_not_an_error() -> None:
    assert _kinds(WRITE, content=WRITE.args["content"] + "\n") == set()


@pytest.mark.parametrize(
    ("call", "changes", "kind"),
    [
        # Issue #35393 で報告された2つの壊れ方
        (WRITE, {"content": '"x"'}, "placeholder"),
        (WRITE, {"path": 'src/a/parser_1="x"'}, "placeholder"),
        (WRITE, {"content": "x"}, "placeholder"),
        (WRITE, {"path": "src/a/par"}, "truncated"),
        (WRITE, {"content": ""}, "truncated"),
        (WRITE, {"content": "<|message|><atem:function_calls>"}, "markup"),
        (WRITE, {"content": "すみません、できません"}, "garbage"),
        (WRITE, {"content": 'x = "あ"\n\nprint(y)'}, "near"),
        (WRITE, {"path": ...}, "schema"),
        (WRITE, {"overwrite": "true"}, "schema"),
        (WRITE, {"mode": "w"}, "schema"),
        (SHELL, {"timeout_ms": 500}, "value"),
        (SHELL, {"timeout_ms": None}, "schema"),
        # Issue #35590 の、null が文字列になる不具合
        (SHELL, {"cwd": "null"}, "null_string"),
        (TICKET, {"priority": "urgent"}, "schema"),
        (TICKET, {"labels": ["cache"]}, "value"),
        (TICKET, {"detail": {**TICKET.args["detail"], "links": [{"url": "https://example.com/a"}]}}, "schema"),
        (TICKET, {"detail": json.dumps(TICKET.args["detail"])}, "schema"),
    ],
)
def test_wrong_calls_are_classified(call: Any, changes: dict[str, Any], kind: str) -> None:
    assert kind in _kinds(call, **changes)


def test_null_string_is_not_counted_as_broken() -> None:
    assert _kinds(SHELL, cwd="null") == {"null_string"}
    assert "null_string" not in ctc.BROKEN_KINDS


def test_broken_json_is_detected() -> None:
    assert ctc.judge_call(WRITE, '{"path": "src/a')[0][0] == "bad_json"


def test_reply_level_findings() -> None:
    good = [(c.name, json.dumps(c.args)) for c in (SHELL, WRITE)]

    def kinds(**reply: Any) -> list[str]:
        return [kind for kind, _ in ctc.judge_reply((SHELL, WRITE), ctc.Reply(**reply))]

    assert kinds(calls=good) == []
    assert kinds(calls=good[::-1], text="実行します") == []
    assert kinds(calls=good[:1]) == ["no_call"]
    assert kinds(calls=[], finish="length") == ["length"]
    assert kinds(calls=[*good, good[0]]) == ["extra_call"]
    assert kinds(calls=[*good, ("search", "{}")]) == ["wrong_tool"]
    assert kinds(calls=good, text="<atem:invoke name=") == ["markup"]


def test_sessions_are_reproducible_and_match_schemas() -> None:
    assert ctc.make_session(1, 2, 20) == ctc.make_session(1, 2, 20)
    assert ctc.make_session(1, 2, 20) != ctc.make_session(1, 3, 20)
    for index in range(50):
        for turn in ctc.make_session(1, index, 5):
            for call in turn.expected:
                assert ctc.judge_call(call, json.dumps(call.args)) == []


def test_streams_are_joined_for_each_api() -> None:
    raw = json.dumps(SHELL.args)
    chat = [
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": SHELL.name, "arguments": ""}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": raw[:9]}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": raw[9:]}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    item = {"type": "function_call", "name": SHELL.name, "arguments": raw}
    responses = [
        {"type": "response.output_item.done", "item": item},
        {"type": "response.completed", "response": {"status": "completed"}},
    ]
    messages = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "name": SHELL.name}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": raw[:9]}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": raw[9:]}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
    ]
    for api, events in (("chat", chat), ("responses", responses), ("messages", messages)):
        assert ctc.parse_events(api, events).calls == [(SHELL.name, raw)]
        with pytest.raises(ctc.ServerError):
            ctc.parse_events(api, events[:-1])
    with pytest.raises(ctc.ServerError):
        ctc.parse_events("chat", [{"error": {"code": 500, "message": "peg-native"}}])


def test_statistics() -> None:
    # 各200回で基準が0回なら、6回で差があると言え、5回では言えない
    assert ctc.fisher_p(0, 200, 6, 200) < 0.05 < ctc.fisher_p(0, 200, 5, 200)
    # Issue #35393 の表（8回中2回と5回中0回）は、それだけでは差があると言えない
    assert ctc.fisher_p(0, 5, 2, 8) > 0.4
    assert ctc.upper_bound(0, 200) == pytest.approx(1 - 0.05 ** (1 / 200))
    assert ctc.upper_bound(200, 200) == 1.0
