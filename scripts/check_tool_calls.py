"""推論サーバへ正解が一意に決まるツール呼び出しを何度も頼み、壊れた引数がどのくらい出るかを数える。

llama.cpp の Issue #35393（投機的デコードのときだけ引数がまれに "x" などへ壊れる）を手元の構成で確かめるために使う。
1会話は5往復で、読む・書く・置換・シェルと検索の同時呼び出し・入れ子の引数を順に頼む。値は乱数で作るが、
シードが同じなら条件が違っても同じ課題になる。間違った呼び出しは正しいものに直してから次へ進むので、
1回の間違いが後の往復へ広がらず、1リクエストを1標本として数えられる。

例（emma で実行する。サーバは起動済みとする）:
  python3 scripts/check_tool_calls.py run --base-url http://127.0.0.1:8080 --label new-d15 --out outputs/toolargs/run1
  python3 scripts/check_tool_calls.py compare outputs/toolargs/run1/new-none.jsonl outputs/toolargs/run1/new-d15.jsonl

統計の見方（測る前に決めたもの。各条件120会話＝600リクエスト）:
  主な指標は BROKEN_KINDS が1つでも出たリクエストの割合。2条件の差は Fisher の正確検定（両側、有意水準5%）で見る。
  下書きなしが 0、1、2、3、4 回のとき、比べる条件が 6、8、10、12、13 回以上なら差があると言える。
  差を拾える確率は、下書きなしが0%で、比べる条件の真の割合が 1.25% なら76%、2% なら98%。
  600回中0回で言えるのは、真の割合が0.5%未満（片側95%）まで。「起きない」とは言えない。
  何らかの異常が出た割合（any）も検定に出すが、普通の写し間違いを含むので参考にとどめる。
  途中で止めた場合は、全条件で終わっている会話だけを比べる。結果を見て止める時点を選ばない。
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

# 呼び出しとして使えない壊れ方。主な指標にする
BROKEN_KINDS = ("http_error", "bad_json", "schema", "placeholder", "markup", "truncated", "garbage", "damaged")
# 指示と違うが、モデルの普通の間違いや既知の別の不具合（null_string は #35590）でも起こるもの。別に数える
DIFFERS_KINDS = ("value", "near", "null_string", "no_call", "wrong_tool", "extra_call", "length")

# 似ている度合いがこの値を下回る文字列は、写し間違いではなく無関係な値とみなす
_GARBAGE_RATIO = 0.5
# 長い文字列の一部だけが大きく壊れた場合を、写し間違いと分ける基準（文字数）。
# _ANCHOR 文字以上続けて一致する部分を正しい部分とみなし、その間の食い違いが _DAMAGE_RUN 文字以上なら破損とする。
# 30文字以上の行が丸ごと抜けた場合も破損に入る
_ANCHOR = 8
_DAMAGE_RUN = 30
# Issue で報告された壊れ方。値の全体が x だけのものと、途中で切れて ="x" が続くもの
_PLACEHOLDER = re.compile(r"\W*x\W*|.*=\W*x\W*", re.DOTALL)
# Muse Glimmer の書式の記号。引数や本文に出ていれば、解析が呼び出しの区切りを取り違えている
_MARKUP = re.compile(r"<\|(?:start|message|eom|eot)\|>|</?atem:")


def _object(**properties: Any) -> dict[str, Any]:
    """全ての項目を必須にした object のスキーマを作る。省略の余地をなくし、正しい値を1つに決めるため。"""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_STR, _INT, _BOOL = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
_NULL_STR, _NULL_INT = {"type": ["string", "null"]}, {"type": ["integer", "null"]}

# コーディングエージェントが使うものに似せたツール。名前から説明と引数のスキーマを引く
TOOLS: dict[str, tuple[str, dict[str, Any]]] = {
    "read_file": ("Read a file.", _object(path=_STR, offset=_INT, limit=_NULL_INT)),
    "write_file": ("Write content to a file.", _object(path=_STR, content=_STR, overwrite=_BOOL)),
    "replace_text": (
        "Replace old_string with new_string in a file.",
        _object(path=_STR, old_string=_STR, new_string=_STR, count=_INT),
    ),
    "run_shell": ("Run a shell command.", _object(command=_STR, timeout_ms=_INT, cwd=_NULL_STR)),
    "search": ("Search files.", _object(pattern=_STR, path=_NULL_STR, max_results=_INT, case_sensitive=_BOOL)),
    "create_ticket": (
        "Create a ticket.",
        _object(
            title=_STR,
            priority={"type": "string", "enum": ["low", "medium", "high"]},
            labels={"type": "array", "items": _STR},
            detail=_object(
                assignee=_NULL_STR,
                estimate_hours={"type": "number"},
                links={"type": "array", "items": _object(url=_STR, line=_INT)},
            ),
        ),
    ),
}


# ツール呼び出し1件。期待する呼び出しと、履歴に入れる呼び出しの両方に使う
@dataclass(frozen=True)
class Call:
    name: str
    args: dict[str, Any]


# 1往復分の課題。頼む文、正しい呼び出し、その後に返す実行結果を持つ
@dataclass(frozen=True)
class Turn:
    prompt: str
    expected: tuple[Call, ...]
    results: tuple[str, ...]


# API の形式の違いを除いた応答。calls は (名前, 引数の JSON 文字列) の並び
@dataclass
class Reply:
    text: str = ""
    reasoning: str = ""
    calls: list[tuple[str, str]] = field(default_factory=list)
    finish: str | None = None
    output_tokens: int | None = None


# サーバが返したエラー。HTTP の失敗と、ストリームの途中で届いたエラーの両方を表す
class ServerError(Exception):
    pass


# ---- 判定 ----


def schema_errors(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """TOOLS で使う範囲の JSON Schema に合わない箇所を返す。"""
    types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    actual = {
        type(None): {"null"},
        bool: {"boolean"},
        int: {"integer", "number"},
        float: {"number"},
        str: {"string"},
        list: {"array"},
        dict: {"object"},
    }[type(value)]
    if not actual & set(types):
        return [f"{path}: 型が {types} でない"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path}: enum に無い"]
    errors: list[str] = []
    if isinstance(value, dict):
        errors += [f"{path}.{key}: 欠けている" for key in schema["required"] if key not in value]
        errors += [f"{path}.{key}: 余分" for key in value if key not in schema["properties"]]
        for key, sub in schema["properties"].items():
            if key in value:
                errors += schema_errors(value[key], sub, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            errors += schema_errors(item, schema["items"], f"{path}[{i}]")
    return errors


def longest_mismatch(matcher: difflib.SequenceMatcher) -> int:
    """正しく写せた部分にはさまれた、欠落・重複・置換の区間のうち最長の文字数を返す。"""
    longest = want_end = got_end = 0
    for block in matcher.get_matching_blocks():
        # 最後の1つは長さ0で、両方の文字列の終わりを指す
        if block.size >= _ANCHOR or block.size == 0:
            longest = max(longest, block.a - want_end, block.b - got_end)
            want_end, got_end = block.a + block.size, block.b + block.size
    return longest


def classify_text(want: str, got: str) -> str | None:
    """期待と違う文字列の違い方を分類する。前後の改行だけの違いは、囲みの写し方で変わるので同じとみなす。"""
    want, got = want.strip("\r\n"), got.strip("\r\n")
    if want == got:
        return None
    if _PLACEHOLDER.fullmatch(got) and not _PLACEHOLDER.fullmatch(want):
        return "placeholder"
    if _MARKUP.search(got) and not _MARKUP.search(want):
        return "markup"
    if want.startswith(got.rstrip()):
        return "truncated"
    matcher = difflib.SequenceMatcher(None, want, got, autojunk=False)
    if matcher.ratio() < _GARBAGE_RATIO:
        return "garbage"
    return "damaged" if longest_mismatch(matcher) >= _DAMAGE_RUN else "near"


def compare_values(want: Any, got: Any, path: str = "$") -> list[tuple[str, str]]:
    """期待した値と実際の値を葉まで比べ、(分類, 場所) を返す。"""
    if isinstance(want, dict) and isinstance(got, dict):
        return [f for key in want if key in got for f in compare_values(want[key], got[key], f"{path}.{key}")]
    if isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            return [("value", path)]
        pairs = zip(want, got, strict=True)
        return [f for i, (w, g) in enumerate(pairs) for f in compare_values(w, g, f"{path}[{i}]")]
    if want is None and isinstance(got, str) and got.strip().lower() in ("null", "none"):
        return [("null_string", path)]
    if isinstance(want, str) and isinstance(got, str):
        kind = classify_text(want, got)
        return [(kind, path)] if kind else []
    # 文字列を期待しない場所に x だけが入った場合も、報告された壊れ方として数える
    if isinstance(got, str) and _PLACEHOLDER.fullmatch(got):
        return [("placeholder", path)]
    return [] if want == got else [("value", path)]


def judge_call(expected: Call, raw_args: str) -> list[tuple[str, str]]:
    """1件の呼び出しの引数を、JSON、スキーマ、値の順に確かめる。"""
    try:
        args = json.loads(raw_args)
    except ValueError:
        return [("bad_json", raw_args[:200])]
    errors = schema_errors(args, TOOLS[expected.name][1])
    return [("schema", e) for e in errors] + compare_values(expected.args, args)


def judge_reply(expected: tuple[Call, ...], reply: Reply) -> list[tuple[str, str]]:
    """1往復の応答全体を判定する。1往復の中でツール名は重ならないので、名前で対応づける。"""
    findings: list[tuple[str, str]] = []
    if _MARKUP.search(reply.text):
        findings.append(("markup", "本文"))
    remaining = {call.name: call for call in expected}
    for name, raw_args in reply.calls:
        if name in remaining:
            findings += judge_call(remaining.pop(name), raw_args)
        else:
            findings.append(("extra_call" if name in {c.name for c in expected} else "wrong_tool", name))
    if remaining:
        # 出力の上限で切れたのか、呼び出しをやめたのかを分ける
        findings.append(("length" if reply.finish == "length" else "no_call", ",".join(remaining)))
    return findings


# ---- 課題 ----

_WORDS = "parser cache layout tensor window mirror ledger socket planner bucket cursor anchor filter merger".split()
_JA = [
    "設定を読み直す",
    "空の行を飛ばす",
    "上限を超えたら止める",
    "引用符「」を残す",
    "結果を並べ替える",
    "例外を記録する",
]


def _code(rng: random.Random, lines: int) -> str:
    """引用符、バックスラッシュ、日本語、数値が混じった Python 風の文字列を作る。"""
    out = []
    for i in range(lines):
        a, b = rng.sample(_WORDS, 2)
        n = rng.randrange(10, 99999)
        out.append(
            rng.choice(
                [
                    f"def {a}_{b}_{n}(value: str) -> int:",
                    f"    # {rng.choice(_JA)}（{n}）",
                    f"    {a} = \"{b}-{n}\" + '\\t' + value.replace(\"\\n\", ' ')",
                    f'    if len({a}) > {n} and {b} != "it\'s {n}":',
                    f'        return {{\'{a}\': [{n}, None, "{b}"], "{rng.choice(_JA)}": {n / 100}}}',
                    f'    print(f"{a}={{{b}!r}}", {n})',
                    "" if i else f"import {a}",
                ]
            )
        )
    return "\n".join(out).strip("\n")


def _path(rng: random.Random, suffix: str = ".py") -> str:
    return "/".join(["src", *rng.sample(_WORDS, 2), f"{rng.choice(_WORDS)}_{rng.randrange(1000, 9999)}{suffix}"])


def _block(tag: str, text: str) -> str:
    return f"[{tag} ここから]\n{text}\n[{tag} ここまで]"


def make_session(seed: int, index: int, context_lines: int) -> list[Turn]:
    """1会話（5往復、6呼び出し）の課題を作る。同じ seed と index からは必ず同じ課題ができる。"""
    rng = random.Random(f"{seed}-{index}")
    read = Call(
        "read_file",
        {"path": _path(rng), "offset": rng.randrange(1, 5000), "limit": rng.choice([None, rng.randrange(50, 900)])},
    )
    write = Call(
        "write_file",
        {"path": _path(rng), "content": _code(rng, rng.randrange(12, 28)), "overwrite": rng.random() < 0.5},
    )
    replace = Call(
        "replace_text",
        {
            "path": _path(rng),
            "old_string": _code(rng, 4),
            "new_string": _code(rng, 6),
            "count": rng.randrange(1, 40),
        },
    )
    a, b, c = rng.sample(_WORDS, 3)
    n = rng.randrange(1000, 9999)
    shell = Call(
        "run_shell",
        {
            "command": f"cd {a} && grep -rn \"{b}['\\\"]{n}\" --include='*.py' . | awk -F: '{{print $1\":\"$2}}'"
            f' | sort -u > /tmp/{c}_{n}.txt; echo "完了: $?"',
            "timeout_ms": rng.randrange(1000, 600000),
            "cwd": rng.choice([None, f"/work/{b}/{c}"]),
        },
    )
    search = Call(
        "search",
        {
            "pattern": f"{c}\\.({a}|{b})_{n}\\(",
            "path": rng.choice([None, f"src/{a}"]),
            "max_results": rng.randrange(10, 500),
            "case_sensitive": rng.random() < 0.5,
        },
    )
    ticket = Call(
        "create_ticket",
        {
            "title": f'{rng.choice(_JA)}処理が "{a}" で失敗する #{n}',
            "priority": rng.choice(["low", "medium", "high"]),
            "labels": rng.sample(_WORDS, rng.randrange(1, 4)),
            "detail": {
                "assignee": rng.choice([None, f"{b}-team"]),
                "estimate_hours": rng.randrange(1, 40) + 0.5,
                "links": [
                    {
                        "url": f"https://example.com/{w}/{rng.randrange(100, 999)}?q={c}&l=ja",
                        "line": rng.randrange(1, 900),
                    }
                    for w in rng.sample(_WORDS, 2)
                ],
            },
        },
    )

    def show(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)

    return [
        Turn(
            f"read_file で {read.args['path']} を読んで。offset は {read.args['offset']}、"
            f"limit は {show(read.args['limit'])}（JSON の値）にする。",
            (read,),
            # 注意の窓（2048トークン）を超える長さにし、窓の外へ押し出しながら生成させる
            (_code(rng, context_lines),),
        ),
        Turn(
            f"write_file で {write.args['path']} に次の内容を一字一句そのまま書いて。"
            f"overwrite は {show(write.args['overwrite'])}。\n{_block('content', write.args['content'])}",
            (write,),
            ("ok",),
        ),
        Turn(
            f"replace_text で {replace.args['path']} を直して。count は {replace.args['count']}。"
            "文字列は一字一句そのまま渡す。\n"
            f"{_block('old_string', replace.args['old_string'])}\n{_block('new_string', replace.args['new_string'])}",
            (replace,),
            (f"{replace.args['count']} replaced",),
        ),
        Turn(
            "run_shell と search を1回の返答で両方呼んで（順番に待たない）。\n"
            f"run_shell: timeout_ms は {shell.args['timeout_ms']}、cwd は {show(shell.args['cwd'])}（JSON の値）、"
            f"command は次の1行。\n{shell.args['command']}\n"
            f"search: path は {show(search.args['path'])}（JSON の値）、max_results は {search.args['max_results']}、"
            f"case_sensitive は {show(search.args['case_sensitive'])}、pattern は次の1行。\n{search.args['pattern']}",
            (shell, search),
            ("完了: 0", "no matches"),
        ),
        Turn(
            f"create_ticket を次の値で呼んで。\n{json.dumps(ticket.args, ensure_ascii=False, indent=2)}",
            (ticket,),
            ("created",),
        ),
    ]


# ---- 3つの API の形式 ----

_SYSTEM = (
    "You are a coding agent. Call exactly the requested tools with exactly the given values. "
    "Pass every parameter. Do not call any other tool and do not repeat a call."
)
_PATHS = {"chat": "/v1/chat/completions", "responses": "/v1/responses", "messages": "/v1/messages"}


def history_items(api: str, turn: Turn, reply: Reply | None, turn_id: str) -> list[dict[str, Any]]:
    """1往復分の履歴を API の形式で作る。reply が None なら、返答の前までを返す。"""
    if api == "messages":
        items: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": turn.prompt}]}]
    else:
        items = [{"role": "user", "content": turn.prompt}]
    if reply is None:
        return items
    calls = [(f"{turn_id}{i}", c.name, c.args) for i, c in enumerate(turn.expected)]
    results = [(call_id, text) for (call_id, _, _), text in zip(calls, turn.results, strict=True)]
    if api == "chat":
        tool_calls = [
            {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}}
            for i, n, a in calls
        ]
        assistant = {"role": "assistant", "content": reply.text, "tool_calls": tool_calls}
        if reply.reasoning:
            assistant["reasoning_content"] = reply.reasoning
        return [*items, assistant, *({"role": "tool", "tool_call_id": i, "content": t} for i, t in results)]
    if api == "responses":
        items += [
            {"type": "function_call", "call_id": i, "name": n, "arguments": json.dumps(a, ensure_ascii=False)}
            for i, n, a in calls
        ]
        return items + [{"type": "function_call_output", "call_id": i, "output": t} for i, t in results]
    items.append(
        {"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in calls]}
    )
    blocks = [{"type": "tool_result", "tool_use_id": i, "content": t} for i, t in results]
    return [*items, {"role": "user", "content": blocks}]


def build_body(api: str, history: list[dict[str, Any]], opts: argparse.Namespace, seed: int) -> dict[str, Any]:
    """API ごとのリクエスト本文を作る。"""
    body: dict[str, Any] = {"model": "local", "temperature": opts.temperature}
    if api == "chat":
        tools = [
            {"type": "function", "function": {"name": n, "description": d, "parameters": s}}
            for n, (d, s) in TOOLS.items()
        ]
        messages = [{"role": "system", "content": _SYSTEM}, *history]
        extra = {"reasoning_effort": opts.effort, "max_tokens": opts.max_tokens, "seed": seed}
        return {**body, **extra, "messages": messages, "tools": tools, "parallel_tool_calls": True}
    if api == "responses":
        tools = [{"type": "function", "name": n, "description": d, "parameters": s} for n, (d, s) in TOOLS.items()]
        extra = {"reasoning": {"effort": opts.effort}, "max_output_tokens": opts.max_tokens, "seed": seed}
        return {**body, **extra, "instructions": _SYSTEM, "input": history, "tools": tools, "parallel_tool_calls": True}
    tools = [{"name": n, "description": d, "input_schema": s} for n, (d, s) in TOOLS.items()]
    extra = {"output_config": {"effort": opts.effort}, "max_tokens": opts.max_tokens}
    return {**body, **extra, "system": _SYSTEM, "messages": history, "tools": tools}


def parse_body(api: str, data: dict[str, Any]) -> Reply:
    """ストリームでない応答を Reply にする。"""
    usage = data.get("usage") or {}
    if api == "chat":
        choice = data["choices"][0]
        message = choice["message"]
        return Reply(
            message.get("content") or "",
            message.get("reasoning_content") or "",
            [(c["function"]["name"], c["function"]["arguments"]) for c in message.get("tool_calls") or []],
            choice.get("finish_reason"),
            usage.get("completion_tokens"),
        )
    if api == "responses":
        finish = "length" if data.get("status") == "incomplete" else data.get("status")
        return _parse_items(data["output"], finish, usage)
    reply = Reply(finish=_messages_finish(data.get("stop_reason")), output_tokens=usage.get("output_tokens"))
    for block in data["content"]:
        if block["type"] == "text":
            reply.text += block["text"]
        elif block["type"] == "tool_use":
            reply.calls.append((block["name"], json.dumps(block["input"], ensure_ascii=False)))
    return reply


def _messages_finish(stop_reason: str | None) -> str | None:
    return "length" if stop_reason == "max_tokens" else stop_reason


def _parse_items(items: list[dict[str, Any]], finish: str | None, usage: dict[str, Any]) -> Reply:
    """/v1/responses の output の並びを Reply にする。"""
    reply = Reply(finish=finish, output_tokens=usage.get("output_tokens"))
    for item in items:
        if item["type"] == "message":
            reply.text += "".join(part.get("text", "") for part in item["content"])
        elif item["type"] == "function_call":
            reply.calls.append((item["name"], item["arguments"]))
    return reply


def parse_events(api: str, events: list[dict[str, Any]]) -> Reply:
    """ストリームのイベントを、各クライアントと同じように差分からつなぎ合わせて Reply にする。"""
    for event in events:
        if event.get("error") or event.get("type") in ("error", "response.failed"):
            raise ServerError(json.dumps(event, ensure_ascii=False)[:500])
    if api == "responses":
        # Codex は output_item.done で届いた項目を使う
        items = [e["item"] for e in events if e.get("type") == "response.output_item.done"]
        last = events[-1].get("response", {}) if events else {}
        if last.get("status") not in ("completed", "incomplete"):
            raise ServerError("ストリームが最後の応答の前に終わった")
        return _parse_items(items, "length" if last["status"] == "incomplete" else "completed", last.get("usage") or {})
    reply = Reply()
    calls: dict[int, list[str]] = {}
    for event in events:
        if api == "chat":
            usage = event.get("usage") or {}
            reply.output_tokens = usage.get("completion_tokens", reply.output_tokens)
            for choice in event.get("choices") or []:
                reply.finish = choice.get("finish_reason") or reply.finish
                delta = choice.get("delta") or {}
                reply.text += delta.get("content") or ""
                reply.reasoning += delta.get("reasoning_content") or ""
                for part in delta.get("tool_calls") or []:
                    function = part.get("function") or {}
                    slot = calls.setdefault(part["index"], ["", ""])
                    slot[0] += function.get("name") or ""
                    slot[1] += function.get("arguments") or ""
        elif event["type"] == "content_block_start" and event["content_block"]["type"] == "tool_use":
            calls[event["index"]] = [event["content_block"]["name"], ""]
        elif event["type"] == "content_block_delta":
            reply.text += event["delta"].get("text", "")
            if event["delta"]["type"] == "input_json_delta":
                calls[event["index"]][1] += event["delta"]["partial_json"]
        elif event["type"] == "message_delta":
            reply.finish = _messages_finish(event["delta"].get("stop_reason"))
            reply.output_tokens = (event.get("usage") or {}).get("output_tokens")
    if reply.finish is None:
        raise ServerError("ストリームが終了理由を返さずに終わった")
    reply.calls = [(name, args) for _, (name, args) in sorted(calls.items())]
    return reply


def ask(client: httpx.Client, api: str, body: dict[str, Any], stream: bool) -> Reply:
    """1回問い合わせる。サーバ側の失敗は ServerError にそろえる。"""
    try:
        if not stream:
            response = client.post(_PATHS[api], json=body)
            if response.status_code != 200:
                raise ServerError(f"HTTP {response.status_code}: {response.text[:500]}")
            return parse_body(api, response.json())
        body = {**body, "stream": True}
        if api == "chat":
            body["stream_options"] = {"include_usage": True}
        events = []
        with client.stream("POST", _PATHS[api], json=body) as response:
            if response.status_code != 200:
                raise ServerError(f"HTTP {response.status_code}: {response.read().decode(errors='replace')[:500]}")
            for line in response.iter_lines():
                if line.startswith("data:") and line[5:].strip() != "[DONE]":
                    events.append(json.loads(line[5:]))
        return parse_events(api, events)
    except httpx.TransportError as exc:
        raise ServerError(f"通信の失敗: {exc!r}") from exc


# ---- 実行と集計 ----


def run_session(client: httpx.Client, opts: argparse.Namespace, session: int) -> list[dict[str, Any]]:
    """1会話を流し、1リクエスト1件の記録を返す。"""
    # 実際のクライアントはストリームを使うが、ストリームでない経路も同じ数だけ確かめる
    stream = session % 2 == 1
    history: list[dict[str, Any]] = []
    records = []
    for number, turn in enumerate(make_session(opts.seed, session, opts.context_lines)):
        seed = opts.seed * 1_000_000 + session * 10 + number
        record: dict[str, Any] = {"api": opts.api, "session": session, "turn": number, "stream": stream}
        body = build_body(opts.api, history + history_items(opts.api, turn, None, ""), opts, seed)
        started = time.monotonic()
        try:
            reply = ask(client, opts.api, body, stream)
            findings = judge_reply(turn.expected, reply)
            record |= {"finish": reply.finish, "output_tokens": reply.output_tokens}
        except ServerError as exc:
            reply, findings = Reply(), [("http_error", str(exc))]
        record |= {"seconds": round(time.monotonic() - started, 2), "findings": findings}
        if findings:
            # 後から人が判定を確かめられるよう、異常があったときだけ実物を残す
            record |= {"text": reply.text, "calls": reply.calls, "expected": [c.args for c in turn.expected]}
        records.append(record)
        # 間違った呼び出しは正しいものに置き換え、その考えも残さない
        kept = Reply() if findings else reply
        history += history_items(opts.api, turn, kept, f"call_{session}_{number}_")
    return records


def run(opts: argparse.Namespace) -> None:
    """指定した範囲の会話を順に流し、<out>/<label>.jsonl へ足す。記録済みの会話は飛ばすので、中断後に続けられる。"""
    opts.out.mkdir(parents=True, exist_ok=True)
    path = opts.out / f"{opts.label}.jsonl"
    done = {r["session"] for r in load(path)} if path.exists() else set()
    with httpx.Client(base_url=opts.base_url, timeout=opts.timeout) as client:
        for session in range(opts.first_session, opts.first_session + opts.sessions):
            if session in done:
                continue
            records = run_session(client, opts, session)
            # 途中の会話を残さないよう、1会話が終わってからまとめて書く
            with path.open("a", encoding="utf-8") as sink:
                sink.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
            try:
                healthy = client.get("/health").status_code == 200
            except httpx.TransportError:
                healthy = False
            if not healthy:
                raise SystemExit("サーバが応答しなくなったので止める")
    print(json.dumps(summarize(load(path)), ensure_ascii=False))


def probe_no_tools(opts: argparse.Namespace) -> None:
    """ツールを渡さないターンでサーバがエラーを返すか（#35402、#35191）だけを数える。返答の中身は見ない。"""
    failed = 0
    with httpx.Client(base_url=opts.base_url, timeout=opts.timeout) as client:
        for index in range(opts.count):
            first, second, *_ = make_session(opts.seed, index, 40)
            history = history_items("chat", first, Reply(), "call_") + history_items("chat", second, None, "")
            body = build_body("chat", history, opts, opts.seed + index)
            del body["tools"], body["parallel_tool_calls"]
            try:
                ask(client, "chat", body, stream=index % 2 == 1)
            except ServerError as exc:
                failed += 1
                print(exc, file=sys.stderr)
    print(json.dumps({"requests": opts.count, "http_errors": failed}))


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """分類ごとに、それが1回以上出たリクエストの数を数える。"""
    kinds = collections.Counter(kind for r in records for kind in {f[0] for f in r["findings"]})
    n = len(records)
    broken = sum(any(f[0] in BROKEN_KINDS for f in r["findings"]) for r in records)
    seconds = sum(r["seconds"] for r in records)
    return {
        "requests": n,
        "broken": broken,
        "broken_rate_upper95": round(upper_bound(broken, n), 4),
        "any": sum(bool(r["findings"]) for r in records),
        # null が文字列になる既知の不具合は、下書きと関係なく同じ課題で出るので、除いた数も出す
        "any_but_null_string": sum(any(f[0] != "null_string" for f in r["findings"]) for r in records),
        "kinds": {k: kinds[k] for k in (*BROKEN_KINDS, *DIFFERS_KINDS) if kinds[k]},
        "seconds": round(seconds, 1),
        "output_tokens": sum(r.get("output_tokens") or 0 for r in records),
    }


def upper_bound(k: int, n: int, alpha: float = 0.05) -> float:
    """n 回中 k 回だったときの、真の割合の片側95%上限（Clopper–Pearson）を二分法で求める。"""
    if k >= n:
        return 1.0
    low, high = k / n, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        tail = sum(math.comb(n, i) * mid**i * (1 - mid) ** (n - i) for i in range(k + 1))
        low, high = (mid, high) if tail > alpha else (low, mid)
    return high


def fisher_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """2条件の割合の差を見る Fisher の正確検定（両側）の p 値。"""
    total = k1 + k2
    weights = {i: math.comb(n1, i) * math.comb(n2, total - i) for i in range(max(0, total - n2), min(n1, total) + 1)}
    extreme = sum(w for w in weights.values() if w <= weights[k1])
    return extreme / sum(weights.values())


def compare(opts: argparse.Namespace) -> None:
    """全ての記録で終わっている会話だけを使い、最初の記録を基準に差を検定する。"""
    loaded = {path.stem: load(path) for path in opts.files}
    common = set.intersection(*({r["session"] for r in records} for records in loaded.values()))
    base, *others = [(name, summarize([r for r in rs if r["session"] in common])) for name, rs in loaded.items()]
    print(json.dumps({"共通の会話": len(common), base[0]: base[1]}, ensure_ascii=False))
    for name, summary in others:
        p_values = {
            measure: round(fisher_p(base[1][measure], base[1]["requests"], summary[measure], summary["requests"]), 4)
            for measure in ("broken", "any", "any_but_null_string")
        }
        print(json.dumps({name: summary, "p_vs_" + base[0]: p_values}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    server = argparse.ArgumentParser(add_help=False)
    server.add_argument("--base-url", required=True)
    server.add_argument("--seed", type=int, default=20261224)
    # Issue #35393 の再現条件（temperature 1.0、reasoning_effort medium）に合わせる
    server.add_argument("--temperature", type=float, default=1.0)
    server.add_argument("--effort", default="medium")
    server.add_argument("--max-tokens", type=int, default=4096)
    server.add_argument("--timeout", type=float, default=600)
    run_parser = commands.add_parser("run", parents=[server], help="ツール呼び出しを繰り返して記録する")
    run_parser.add_argument("--api", choices=sorted(_PATHS), default="chat")
    run_parser.add_argument("--label", required=True)
    run_parser.add_argument("--out", type=Path, required=True)
    run_parser.add_argument("--first-session", type=int, default=0, help="何番目の会話から始めるか")
    run_parser.add_argument("--sessions", type=int, default=120, help="会話の数。1会話は5リクエスト")
    run_parser.add_argument("--context-lines", type=int, default=150, help="最初に読ませるファイルの行数")
    run_parser.set_defaults(func=run)
    probe_parser = commands.add_parser("probe-no-tools", parents=[server], help="ツールなしのターンのエラーを数える")
    probe_parser.add_argument("--count", type=int, default=20)
    probe_parser.set_defaults(func=probe_no_tools)
    compare_parser = commands.add_parser("compare", help="最初の記録を基準に比べる")
    compare_parser.add_argument("files", type=Path, nargs="+")
    compare_parser.set_defaults(func=compare)
    opts = parser.parse_args()
    opts.func(opts)


if __name__ == "__main__":
    main()
