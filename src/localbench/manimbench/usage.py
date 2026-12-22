"""LLM の工程で使った量を集計する。llama-server の /metrics の前後差と、claude の stream-json 出力を読む。

入出力を持たない計算だけの処理で、テストでは文字列を渡して確かめる。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

# 補助Agentを起動するツールの名前。Claude Code 2.1 系は Agent、それより前の版は Task と呼ぶ
SUBAGENT_TOOL_NAMES = frozenset({"Agent", "Task"})
# Bash ツールから外部へ通信した疑いを数えるための目印（curl・wget は単語境界、URL はスキーム）
_NETWORK_COMMAND_RE = re.compile(r"\b(?:curl|wget)\b|https?://", re.IGNORECASE)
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


def _is_network_bash(block: Mapping[str, Any]) -> bool:
    """Bash ツールの command に curl・wget・http://・https:// のいずれかが含まれるか判定する。"""
    if block.get("name") != "Bash":
        return False
    tool_input = block.get("input")
    if not isinstance(tool_input, Mapping):
        return False
    command = tool_input.get("command")
    return isinstance(command, str) and bool(_NETWORK_COMMAND_RE.search(command))


def summarize_stream_json(lines: Iterable[str]) -> dict[str, Any]:
    """claude -p --output-format stream-json の出力を集計する。

    ツール呼び出しは tool_use の id で重複を除いて数える（1つの応答の各部分が別の行で出るため）。
    補助Agentの中の呼び出しも、親の会話と同じ出力に出るので合わせて数える。
    Bash 呼び出しのうち通信コマンド（curl・wget・http://・https://）を含む件数を network_commands に数える。
    result が無い（時間切れで止めたなど）場合は result と num_turns を None にする。
    """
    tool_names: dict[str, str] = {}
    network_tool_ids: set[str] = set()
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
                tool_id = str(block.get("id"))
                tool_names[tool_id] = str(block.get("name"))
                if _is_network_bash(block):
                    network_tool_ids.add(tool_id)
    by_name = Counter(tool_names.values())
    return {
        "result": result,
        "num_turns": result.get("num_turns") if result else None,
        "tool_calls": len(tool_names),
        "tool_calls_by_name": dict(sorted(by_name.items())),
        "subagent_launches": sum(by_name[name] for name in SUBAGENT_TOOL_NAMES),
        "network_commands": len(network_tool_ids),
        "events": n_events,
        "invalid_lines": n_invalid,
    }


def session_id(lines: Iterable[str]) -> str | None:
    """stream-json の最初の system/init から、続きを促すときに --resume へ渡す会話の ID を読む。無ければ None。

    補助Agentの行も同じ出力に出るので、親の会話が最初に出す init の値を使う。
    """
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "system" and event.get("subtype") == "init":
            value = event.get("session_id")
            return str(value) if value else None
    return None


def merge_stream_summaries(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """続きを促して複数回動かした claude の集計（summarize_stream_json の結果）を1つにまとめる。

    ツール呼び出し、補助Agent、通信コマンド、行の数、ターン数は足し、result は最後の回の値を使う
    （回ごとの result は記録の llm.attempts に残す）。
    """
    by_name: Counter[str] = Counter()
    for summary in summaries:
        by_name.update(summary.get("tool_calls_by_name") or {})
    last = summaries[-1] if summaries else {}
    return {
        "result": last.get("result"),
        # どれかの回のターン数が分からない（時間切れで result が無いなど）なら、合計も分からないので None にする
        "num_turns": (
            sum(int(s["num_turns"]) for s in summaries)
            if summaries and all(s.get("num_turns") is not None for s in summaries)
            else None
        ),
        "tool_calls": sum(int(s.get("tool_calls") or 0) for s in summaries),
        "tool_calls_by_name": dict(sorted(by_name.items())),
        "subagent_launches": sum(int(s.get("subagent_launches") or 0) for s in summaries),
        "network_commands": sum(int(s.get("network_commands") or 0) for s in summaries),
        "events": sum(int(s.get("events") or 0) for s in summaries),
        "invalid_lines": sum(int(s.get("invalid_lines") or 0) for s in summaries),
    }


def add_token_usage(first: Mapping[str, Any] | None, second: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """2つの区間の server_token_usage を足す。止まった実行の続きを別の llama-server で動かした場合に使う。

    片方が None（/metrics を読めなかった）なら、合計は分からないので None を返す。
    """
    if first is None or second is None:
        return None
    total: dict[str, Any] = {}
    keys = ("prompt_tokens", "prompt_tokens_cached", "tokens_predicted", "prompt_seconds", "tokens_predicted_seconds")
    for key in keys:
        a, b = first.get(key), second.get(key)
        total[key] = None if a is None or b is None else a + b
    counters = Counter(first.get("counters") or {})
    counters.update(second.get("counters") or {})
    total["counters"] = dict(sorted(counters.items()))
    return total
