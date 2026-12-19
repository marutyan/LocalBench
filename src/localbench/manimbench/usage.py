"""LLM の工程で使った量を集計する。llama-server の /metrics の前後差と、claude の stream-json 出力を読む。

入出力を持たない計算だけの処理で、テストでは文字列を渡して確かめる。
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

# 補助Agentを起動するツールの名前。Claude Code 2.1 系は Agent、それより前の版は Task と呼ぶ
SUBAGENT_TOOL_NAMES = frozenset({"Agent", "Task"})
# 記録に残す stream-json の result の項目（使用量、ターン数、終わり方）
_RESULT_KEYS = ("subtype", "is_error", "num_turns", "duration_ms", "duration_api_ms", "usage", "modelUsage")


def parse_prometheus_counters(text: str) -> dict[str, float]:
    """llama-server の /metrics（Prometheus の文字形式）から、ラベルの無い値を名前ごとに読む。

    名前の先頭の `llamacpp:` は外す。ラベル付きの値（`name{reason="lora"} 3`）とコメント行は読まない。
    """
    values: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, raw = line.partition(" ")
        if "{" in name or not raw:
            continue
        try:
            values[name.removeprefix("llamacpp:")] = float(raw.split()[0])
        except ValueError:
            continue
    return values


def counter_diff(before: Mapping[str, float], after: Mapping[str, float]) -> dict[str, float]:
    """名前が `_total` で終わる累積値の、後と前の差。前に無い名前は 0 から増えたものとして扱う。"""
    return {name: after[name] - before.get(name, 0.0) for name in sorted(after) if name.endswith("_total")}


def server_token_usage(before: Mapping[str, float], after: Mapping[str, float]) -> dict[str, Any]:
    """LLM の工程の間に llama-server が処理した入力トークン数と生成トークン数を返す。

    prompt_tokens は、プロンプトキャッシュから再利用した分を除いた、実際に計算した入力のトークン数
    （llama.cpp の prompt_tokens_total の説明による）。cached は再利用した分で、古い llama.cpp には無い。
    """
    diff = counter_diff(before, after)

    def _int(name: str) -> int | None:
        return int(diff[name]) if name in diff else None

    return {
        "prompt_tokens": _int("prompt_tokens_total"),
        "prompt_tokens_cached": _int("prompt_tokens_cached_total"),
        "tokens_predicted": _int("tokens_predicted_total"),
        "prompt_seconds": diff.get("prompt_seconds_total"),
        "tokens_predicted_seconds": diff.get("tokens_predicted_seconds_total"),
        "counters": diff,
    }


def summarize_stream_json(lines: Iterable[str]) -> dict[str, Any]:
    """claude -p --output-format stream-json の出力を集計する。

    ツール呼び出しは tool_use の id で重複を除いて数える（1つの応答の各部分が別の行で出るため）。
    補助Agentの中の呼び出しも、親の会話と同じ出力に出るので合わせて数える。
    result が無い（時間切れで止めたなど）場合は result と num_turns を None にする。
    """
    tool_names: dict[str, str] = {}
    result: dict[str, Any] | None = None
    n_events = 0
    n_invalid = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            n_invalid += 1
            continue
        n_events += 1
        if event.get("type") == "result":
            result = {key: event[key] for key in _RESULT_KEYS if key in event}
            continue
        if event.get("type") != "assistant":
            continue
        for block in (event.get("message") or {}).get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tool_names[str(block.get("id"))] = str(block.get("name"))
    by_name = Counter(tool_names.values())
    return {
        "result": result,
        "num_turns": result.get("num_turns") if result else None,
        "tool_calls": len(tool_names),
        "tool_calls_by_name": dict(sorted(by_name.items())),
        "subagent_launches": sum(by_name[name] for name in SUBAGENT_TOOL_NAMES),
        "events": n_events,
        "invalid_lines": n_invalid,
    }
